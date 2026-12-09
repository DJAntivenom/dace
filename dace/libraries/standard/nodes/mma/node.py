# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``MMA`` library node: a block-collective matrix multiply-accumulate on a tile, with Hopper warpgroup MMA."""

from dataclasses import dataclass

from dace import SDFG, SDFGState, dtypes, library, nodes, properties
from dace.data import Array
from dace.libraries.standard.environments.warp_specialization import WarpSpecialization
from dace.libraries.standard.environments.wgmma import WarpgroupMMA
from dace.libraries.standard.nodes.copy.common import MemorySwizzle
from dace.libraries.standard.nodes.mma import common
from dace.libraries.standard.nodes.sync import warpgroup_range_barrier_code
from dace.sdfg import warp_specialization
from dace.transformation.transformation import ExpandTransformation


@dataclass
class MMAOperands:
    """The validated operands of an ``MMA`` node."""

    m: int
    n: int
    k: int
    dtype: dtypes.typeclass
    """Type of ``A`` and ``B``."""
    group_threads: int
    """Threads of the warpgroups the node acts on (the whole block unless ``warpgroups`` is set)."""
    a_in_registers: bool
    """Whether ``A`` is an A fragment (else a ``GPU_Shared`` tile)."""
    swizzle_a: MemorySwizzle | None
    """Layout of the ``A`` tile (None for an A fragment)."""
    swizzle_b: MemorySwizzle

    @property
    def itype(self) -> common.InputType:
        return common.INPUT_TYPES[self.dtype]

    @property
    def fragments(self) -> int:
        """Number of 64-row fragments per warpgroup."""
        return common.fragments_per_warpgroup(self.m, self.group_threads)

    @property
    def k_steps(self) -> int:
        return self.k // self.itype.k_step


def mma_operands(node: "MMA", state: SDFGState, wgmma: bool) -> tuple[MMAOperands | None, str | None]:
    """Validate ``node`` and resolve its operands.

    :param node: The MMA node.
    :param state: The state holding ``node``.
    :param wgmma: Also require what the warpgroup MMA instructions need (swizzled operands, ``sm_90a``).
    :return: ``(operands, None)`` if ``node`` can expand, ``(None, reason)`` otherwise.
    """
    sdfg = state.sdfg
    if len(node.shape) != 3:
        return None, f"shape must be [M, N, K] (got {node.shape})"
    m, n, k = (int(s) for s in node.shape)
    reason = common.block_level_reason(sdfg, state, node)
    if reason is not None:
        return None, reason
    reason = common.group_reason(node, common.block_threads(sdfg, state, node))
    if reason is not None:
        return None, reason
    threads = common.group_threads(node, common.block_threads(sdfg, state, node))
    # Inside a kernel with a loop marked for warp specialization, the count and the fragments are set by the lowering
    deferred = common.sizes_deferred(sdfg, state, node)
    rows = common.FRAGMENT_ROWS * common.warpgroups(threads)
    if m <= 0 or (m % rows and not deferred):
        return None, f"M ({m}) must be a positive multiple of 64 rows per warpgroup ({rows} for {threads} threads)"
    if n <= 0 or n % 8:
        return None, f"N ({n}) must be a positive multiple of 8"

    edges = {}
    for conn, out in (
        (common.A_CONNECTOR, False),
        (common.B_CONNECTOR, False),
        (common.C_INPUT_CONNECTOR, False),
        (common.C_OUTPUT_CONNECTOR, True),
    ):
        edge = common.edge_of(state, node, conn, out)
        if edge is None or edge.data.is_empty():
            return None, f"connector {conn} must be connected"
        edges[conn] = edge
    descs = {conn: sdfg.arrays[edge.data.data] for conn, edge in edges.items()}

    a_desc, b_desc = descs[common.A_CONNECTOR], descs[common.B_CONNECTOR]
    dtype = b_desc.dtype
    itype = common.input_type(dtype)
    if itype is None:
        return None, f"operand type {dtype.to_string()} is not supported (float16, or float32 computed as tf32)"
    if a_desc.dtype != dtype:
        return None, f"A and B must have the same type (got {a_desc.dtype.to_string()} and {dtype.to_string()})"
    if k <= 0 or k % itype.k_step:
        return None, f"K ({k}) must be a positive multiple of {itype.k_step} for {dtype.to_string()}"

    # Accumulator: one fragment, read and written in place
    acc_elements = common.accumulator_elements(m, n, threads)
    if edges[common.C_INPUT_CONNECTOR].data.data != edges[common.C_OUTPUT_CONNECTOR].data.data:
        return None, f"{common.C_INPUT_CONNECTOR} and {common.C_OUTPUT_CONNECTOR} must be the same fragment"
    for conn in (common.C_INPUT_CONNECTOR, common.C_OUTPUT_CONNECTOR):
        reason = _fragment_reason(descs[conn], edges[conn], common.ACCUMULATOR_TYPE, acc_elements, conn, deferred)
        if reason is not None:
            return None, reason

    # B: K-major tile in shared memory
    if b_desc.storage != dtypes.StorageType.GPU_Shared:
        return None, f"B must be in GPU_Shared memory (got {b_desc.storage})"
    reason = common.tile_reason(b_desc, edges[common.B_CONNECTOR].data.subset, n, k, "B ([N, K], K-major)")
    if reason is not None:
        return None, reason

    # A: K-major tile in shared memory or a fragment
    a_in_registers = a_desc.storage == dtypes.StorageType.Register
    if a_in_registers:
        elements = common.a_fragment_elements(m, k, dtype, threads)
        reason = _fragment_reason(a_desc, edges[common.A_CONNECTOR], dtype, elements, "A", deferred)
        if reason is not None:
            return None, reason
    elif a_desc.storage == dtypes.StorageType.GPU_Shared:
        reason = common.tile_reason(a_desc, edges[common.A_CONNECTOR].data.subset, m, k, "A ([M, K], K-major)")
        if reason is not None:
            return None, reason
    else:
        return None, f"A must be in GPU_Shared memory or a Register fragment (got {a_desc.storage})"

    swizzle_a = None if a_in_registers else resolved_swizzle(node.swizzle_a, k, dtype, wgmma)
    swizzle_b = resolved_swizzle(node.swizzle_b, k, dtype, wgmma)
    if wgmma:
        expected = common.wgmma_swizzle_for(k, dtype)
        if expected is None:
            return None, (
                f"a row of K ({k}) {dtype.to_string()} elements ({k * dtype.bytes} bytes) must be one swizzle span "
                "(32, 64 or 128 bytes) for warpgroup MMA"
            )
        for name, swizzle in (("A", swizzle_a), ("B", swizzle_b)):
            if swizzle is not None and swizzle != expected:
                return (
                    None,
                    f"the {name} tile must be swizzled with {expected.value} for warpgroup MMA (got {swizzle.value})",
                )
        if not common.cuda_archs_support_wgmma():
            return None, "warpgroup MMA requires compiler.cuda.cuda_arch to be 90a"
    return MMAOperands(m, n, k, dtype, threads, a_in_registers, swizzle_a, swizzle_b), None


def resolved_swizzle(swizzle: MemorySwizzle | None, k: int, dtype: dtypes.typeclass, wgmma: bool) -> MemorySwizzle:
    """The layout of a shared operand: ``swizzle`` if set, else the one warpgroup MMA needs (or none otherwise)."""
    if swizzle is not None:
        return MemorySwizzle(swizzle)
    if wgmma:
        return common.wgmma_swizzle_for(k, dtype) or MemorySwizzle.NONE
    return MemorySwizzle.NONE


def _fragment_reason(
    desc, edge, dtype: dtypes.typeclass, elements: int, name: str, deferred: bool = False
) -> str | None:
    """Why the connector of ``edge`` is not a whole register fragment of ``elements`` ``dtype`` values, or None.

    :param deferred: Skip the size check (the fragment is sized by ``LowerWarpSpecialization``).
    """
    if not isinstance(desc, Array) or desc.storage != dtypes.StorageType.Register:
        return f"{name} must be a Register array (a fragment)"
    if desc.dtype != dtype:
        return f"{name} must be of type {dtype.to_string()} (got {desc.dtype.to_string()})"
    if deferred:
        return None
    if edge.data.subset.num_elements_exact() != elements or desc.total_size != elements:
        return f"{name} must be a whole fragment of {elements} elements per thread (got {desc.shape})"
    return None


def _instruction(ops: MMAOperands, width: int, acc_base: int, a_operand: list[str], desc_b: str) -> str:
    """One ``wgmma.mma_async`` instruction as inline PTX.

    :param ops: The operands of the MMA.
    :param width: N of the instruction.
    :param acc_base: First accumulator register (index into ``_c``).
    :param a_operand: The A descriptor expression, or the four A register expressions.
    :param desc_b: The B descriptor expression.
    """
    itype = ops.itype
    acc = width // 2
    outputs = [f'"+f"({common.C_OUTPUT_CONNECTOR}[{acc_base + j}])' for j in range(acc)]
    if ops.a_in_registers:
        inputs = [f'"r"({expr})' for expr in a_operand]
        a_text = "{" + ", ".join(f"%{acc + i}" for i in range(4)) + "}"
        nxt = acc + 4
    else:
        inputs = [f'"l"({a_operand[0]})']
        a_text = f"%{acc}"
        nxt = acc + 1
    inputs += [f'"l"({desc_b})', '"r"(1)']
    b_text, scale = f"%{nxt}", f"%{nxt + 1}"
    # Immediate scales of A and B, then the transposes (f16 only; tf32 operands are always K-major)
    tail = "1, 1"
    if itype.ptx == "f16":
        tail += ", 0" if ops.a_in_registers else ", 0, 0"
    d_text = "{" + ", ".join(f"%{j}" for j in range(acc)) + "}"
    name = f"wgmma.mma_async.sync.aligned.m64n{width}k{itype.k_step}.f32.{itype.ptx}.{itype.ptx}"
    lines = [
        "asm volatile(",
        '    "{\\n"',
        '    ".reg .pred p;\\n"',
        f'    "setp.ne.b32 p, {scale}, 0;\\n"',
        f'    "{name} "',
        f'    "{d_text}, "',
        f'    "{a_text}, {b_text}, p, {tail};\\n"',
        '    "}\\n"',
        "    : " + ", ".join(outputs),
        "    : " + ", ".join(inputs) + ");",
    ]
    return "\n".join(lines)


A_REGISTERS = "__a_regs"
"""The 32-bit registers the A fragment is packed into before the MMA (four per instruction step)."""


def _a_register_packing(ops: MMAOperands) -> list[str]:
    """Pack the A fragment into 32-bit registers (two halves or one tf32 value each) and fence them: the packing must
    happen before ``wgmma.fence``."""
    count = ops.fragments * ops.k_steps * 4
    a = common.A_CONNECTOR
    if ops.itype.ptx == "f16":
        value = f"reinterpret_cast<const uint32_t *>({a})[__i]"
    else:
        value = f"__float_as_uint({a}[__i])"
    return [
        f"uint32_t {A_REGISTERS}[{count}];",
        "DACE_UNROLL",
        f"for (int __i = 0; __i < {count}; ++__i) {{",
        f"    {A_REGISTERS}[__i] = {value};",
        f"    dace::cuda::wgmma::fence_operand({A_REGISTERS}[__i]);",
        "}",
    ]


def wgmma_code(node: "MMA", ops: MMAOperands, wait: bool) -> str:
    """The device code of the ``wgmma`` expansion.

    :param node: The MMA node.
    :param ops: Its operands.
    :param wait: Wait for the MMA to complete before returning (otherwise an ``MMAWait`` does).
    """
    acc = common.accumulator_elements(ops.m, ops.n, ops.group_threads)
    c = common.C_OUTPUT_CONNECTOR
    fence = []
    if node.proxy_fence:
        # Threads wrote the shared operands: make their writes visible to the async proxy before any MMA reads them
        fence = ["dace::cuda::wgmma::fence_proxy_async_shared();", "__syncthreads();"]
    lines = ["#ifdef DACE_WGMMA_ENABLED"]
    if ops.a_in_registers:
        lines += _a_register_packing(ops)
    lines += [
        "DACE_UNROLL",
        f"for (int __i = 0; __i < {acc}; ++__i) dace::cuda::wgmma::fence_operand({c}[__i]);",
        "dace::cuda::wgmma::fence();",
    ]
    span_a = common.swizzle_span_template(ops.swizzle_a)
    span_b = common.swizzle_span_template(ops.swizzle_b)
    k_step = ops.itype.k_step  # Elements along K per instruction
    for s in range(ops.fragments):
        row0 = f"(__wg * {ops.fragments} + {s}) * {common.FRAGMENT_ROWS}"
        for n0, width in common.instruction_n_splits(ops.n):
            acc_base = s * (ops.n // 2) + n0 // 2
            for ks in range(ops.k_steps):
                if ops.a_in_registers:
                    base = (s * ops.k_steps + ks) * 4
                    a_operand = [f"{A_REGISTERS}[{base + r}]" for r in range(4)]
                else:
                    a_operand = [
                        f"dace::cuda::wgmma::make_smem_desc<{span_a}>({common.A_CONNECTOR} + {row0} * {ops.k} + "
                        f"{ks * k_step})"
                    ]
                desc_b = (
                    f"dace::cuda::wgmma::make_smem_desc<{span_b}>({common.B_CONNECTOR} + {n0 * ops.k + ks * k_step})"
                )
                lines.append(_instruction(ops, width, acc_base, a_operand, desc_b))
    lines.append("dace::cuda::wgmma::commit_group();")
    if wait:
        # Without an MMAWait, the accumulator is only ready after this one
        lines += [
            "dace::cuda::wgmma::wait_group<0>();",
            "DACE_UNROLL",
            f"for (int __i = 0; __i < {acc}; ++__i) dace::cuda::wgmma::fence_operand({c}[__i]);",
        ]
    lines += [
        "#else",
        "dace::cuda::wgmma::unsupported();",
        "#endif",
    ]
    # The block barrier of the fence stays outside the guard of the group, which not every thread enters
    return "\n".join(fence + common.group_guard(node, lines))


def pure_code(node: "MMA", ops: MMAOperands) -> str:
    """The device code of the ``pure`` expansion: every thread computes its own accumulator elements in the
    fragment layout of the warpgroup MMA instructions, reading A and B from shared memory (or gathering A from the
    A fragments of its quad with warp shuffles)."""
    n_acc = ops.n // 2
    ctype = ops.dtype.ctype
    span_b = common.swizzle_span_template(ops.swizzle_b)
    lines = [
        "const int __lane = dace::cuda::wgmma::warpgroup_thread() % dace::cuda::WARP_THREADS;",
        f"for (int __s = 0; __s < {ops.fragments}; ++__s) {{",
        f"    for (int __i = 0; __i < {n_acc}; ++__i) {{",
        "        const auto [__row, __col] = dace::cuda::wgmma::acc_coord(__i);",
        f"        const int __m = (__wg * {ops.fragments} + __s) * {common.FRAGMENT_ROWS} + __row;",
        f"        float __acc = {common.C_INPUT_CONNECTOR}[__s * {n_acc} + __i];",
        f"        for (int __k = 0; __k < {ops.k}; ++__k) {{",
    ]
    if ops.a_in_registers:
        e = ops.itype.a_elements
        step = ops.itype.k_step
        # The element of the A fragment holding (row half, k) of this thread's rows, and the lane of the quad
        # holding it; the row half of accumulator element __i is (__i % 4) / 2
        if e == 8:
            elem = "(__kk % 2) + 2 * __half + 4 * (__kk / 8)"
            quad_lane = "(__kk % 8) / 2"
        else:
            elem = "__half + 2 * (__kk / 4)"
            quad_lane = "__kk % 4"
        lines += [
            "            const int __half = (__i % 4) / 2;",
            f"            const int __ks = __k / {step}, __kk = __k % {step};",
            f"            const {ctype} __own = {common.A_CONNECTOR}[(__s * {ops.k_steps} + __ks) * {e} + {elem}];",
            f"            const float __a = float(__shfl_sync(0xffffffffu, __own, (__lane & ~3) | ({quad_lane})));",
        ]
    else:
        span_a = common.swizzle_span_template(ops.swizzle_a)
        lines.append(
            f"            const float __a = float({common.A_CONNECTOR}[dace::cuda::wgmma::swizzled_offset<{span_a}, {ctype}>"
            f"(__m, __k, {ops.k})]);"
        )
    lines += [
        f"            __acc += __a * float({common.B_CONNECTOR}[dace::cuda::wgmma::swizzled_offset<{span_b}, {ctype}>"
        f"(__col, __k, {ops.k})]);",
        "        }",
        f"        {common.C_OUTPUT_CONNECTOR}[__s * {n_acc} + __i] = __acc;",
        "    }",
        "}",
    ]
    return "\n".join(common.group_guard(node, lines))


def _tasklet(node: "MMA", ops: MMAOperands, code: str, environments: list | None = None) -> nodes.Tasklet:
    operand = dtypes.pointer(ops.dtype)
    acc = dtypes.pointer(common.ACCUMULATOR_TYPE)
    tasklet = nodes.Tasklet(
        node.label,
        inputs={common.A_CONNECTOR: operand, common.B_CONNECTOR: operand, common.C_INPUT_CONNECTOR: acc},
        outputs={common.C_OUTPUT_CONNECTOR: acc},
        code=code,
        language=dtypes.Language.CPP,
        side_effects=True,
    )
    if environments is not None:
        tasklet.environments = {env.full_class_path() for env in environments}
    return tasklet


@library.expansion
class ExpandMMAWarpgroup(ExpandTransformation):
    """Hopper warpgroup MMA: every warpgroup issues ``wgmma.mma_async`` instructions for its subtiles into its
    accumulator fragments and commits them as one group.

    If ``asynchronous`` is set and ``InsertAsyncWaits`` placed an ``MMAWait`` after the node (it wires the accumulator
    through the wait), the expansion only issues the MMA. Otherwise, it waits for it before returning.
    """

    environments = [WarpgroupMMA]

    @staticmethod
    def expansion(node: "MMA", parent_state: SDFGState, parent_sdfg: SDFG) -> nodes.Tasklet:
        ops, reason = mma_operands(node, parent_state, wgmma=True)
        if reason is not None:
            raise ValueError(f"Cannot expand {node.label} with warpgroup MMA: {reason}")
        wait = not (node.asynchronous and node.wait_placed)
        return _tasklet(node, ops, wgmma_code(node, ops, wait))


@library.expansion
class ExpandMMAPure(ExpandTransformation):
    """Reference implementation in plain CUDA, on any GPU: every thread computes its accumulator elements in the
    fragment layout of the warpgroup MMA, so fragments can be exchanged with the ``wgmma`` expansion."""

    environments = [WarpgroupMMA]

    @staticmethod
    def expansion(node: "MMA", parent_state: SDFGState, parent_sdfg: SDFG) -> nodes.Tasklet:
        ops, reason = mma_operands(node, parent_state, wgmma=False)
        if reason is not None:
            raise ValueError(f"Cannot expand {node.label}: {reason}")
        # Threads may still read the operands while others overwrite them afterwards: every thread finishes first. In a
        # branch of a warp-specialized region, only the warps of the branch reach the node, which synchronize the
        # warpgroups of the node through a named barrier instead.
        if warp_specialization.enclosing_warp_range(parent_state) is not None:
            if node.warpgroups is None:
                raise ValueError(f"Cannot expand {node.label}: in a warp-specialized region, warpgroups must be set")
            barrier = warpgroup_range_barrier_code(node.warpgroups)
            return _tasklet(node, ops, pure_code(node, ops) + "\n" + barrier, [WarpgroupMMA, WarpSpecialization])
        return _tasklet(node, ops, pure_code(node, ops) + "\n__syncthreads();")


@library.node
class MMA(nodes.LibraryNode):
    """``C[M, N] += A[M, K] @ B[K, N]`` on one tile, computed by every thread of the thread block together.

    ``C`` is an accumulator fragment (``_cin`` and ``_c`` connect to the same per-thread ``Register`` array), ``B`` a
    K-major ``[N, K]`` tile in ``GPU_Shared`` memory, and ``A`` a ``[M, K]`` tile in ``GPU_Shared`` memory or an A
    fragment. See :mod:`dace.libraries.standard.nodes.mma.common` for the layouts.

    Implementations:
    - ``wgmma`` (default): Hopper warpgroup MMA (``sm_90a``). The shared tiles must be swizzled with the span of a
      row.
    - ``pure``: plain CUDA on any GPU, for unswizzled or swizzled tiles.
    """

    implementations = {"wgmma": ExpandMMAWarpgroup, "pure": ExpandMMAPure}
    default_implementation = "wgmma"

    shape = properties.ListProperty(element_type=int, default=[64, 64, 16], desc="Tile shape [M, N, K].")
    swizzle_a = properties.EnumProperty(
        dtype=MemorySwizzle,
        default=None,
        allow_none=True,
        desc="Layout of the shared A tile.",
    )
    swizzle_b = properties.EnumProperty(
        dtype=MemorySwizzle, default=None, allow_none=True, desc="Layout of the shared B tile, like ``swizzle_a``."
    )
    asynchronous = properties.Property(
        dtype=bool,
        default=True,
        category="Scheduling",
        desc="Let the warpgroup MMA only issue its instructions. ``InsertAsyncWaits`` places the ``MMAWait`` before "
        "the fragment is read or the operands are overwritten. Without that wait, the MMA waits for itself.",
    )
    wait_placed = properties.Property(
        dtype=bool, default=False, desc="Set by ``InsertAsyncWaits`` once it placed the waits of this MMA."
    )
    proxy_fence = properties.Property(
        dtype=bool,
        default=True,
        desc="Fence and synchronize the block before the MMA, which makes shared operands written by threads visible "
        "to the warpgroup MMA.",
    )
    warpgroups = properties.Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Scheduling",
        desc="Number of warpgroups that compute the tile, from ``first_warpgroup`` on. None for every warpgroup of the "
        "block. Fragments are sized for this count. Set by ``LowerWarpSpecialization`` unless set by the user.",
    )
    first_warpgroup = properties.Property(
        dtype=int,
        default=0,
        category="Scheduling",
        desc="First warpgroup of the block that computes the tile (needs ``warpgroups``). Other threads skip the node.",
    )

    def __init__(
        self,
        name: str,
        shape: tuple[int, int, int] = (64, 64, 16),
        swizzle_a: MemorySwizzle | None = None,
        swizzle_b: MemorySwizzle | None = None,
        asynchronous: bool = True,
        **kwargs,
    ):
        super().__init__(
            name,
            inputs={common.A_CONNECTOR, common.B_CONNECTOR, common.C_INPUT_CONNECTOR},
            outputs={common.C_OUTPUT_CONNECTOR},
            **kwargs,
        )
        self.shape = list(shape)
        self.swizzle_a = swizzle_a
        self.swizzle_b = swizzle_b
        self.asynchronous = asynchronous

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        _, reason = mma_operands(self, state, wgmma=False)
        if reason is not None:
            raise ValueError(f"MMA {self.label}: {reason}")

    def has_side_effects(self, sdfg: SDFG) -> bool:
        return True
