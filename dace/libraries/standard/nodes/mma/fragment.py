# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``MMAFragmentCopy`` library node: move the fragments of warpgroup MMA between registers and tiles."""

from dace import SDFG, SDFGState, dtypes, library, nodes, properties
from dace.codegen.common import sym2cpp
from dace.libraries.standard.environments.wgmma import WarpgroupMMA
from dace.libraries.standard.nodes.copy.common import MemorySwizzle
from dace.libraries.standard.nodes.mma import common
from dace.libraries.standard.nodes.mma.common import FragmentRole
from dace.transformation.transformation import ExpandTransformation


def fragment_copy_info(node: "MMAFragmentCopy", state: SDFGState) -> tuple[dict | None, str | None]:
    """Validate ``node`` and describe its copy.

    :return: ``(info, None)`` with the keys ``load`` (tile to fragment), ``tile_edge``, ``tile_desc``,
        ``frag_desc``, ``rows``, ``cols``, ``threads``. Or ``(None, reason)``.
    """
    sdfg = state.sdfg
    role = FragmentRole(node.role)
    if len(node.shape) != 2:
        return None, f"shape must be [rows, cols] (got {node.shape})"
    rows, cols = (int(s) for s in node.shape)
    reason = common.block_level_reason(sdfg, state, node)
    if reason is not None:
        return None, reason
    reason = common.group_reason(node, common.block_threads(sdfg, state, node))
    if reason is not None:
        return None, reason
    threads = common.group_threads(node, common.block_threads(sdfg, state, node))
    # Inside a kernel with a loop marked for warp specialization, the count and the fragments are set by the lowering
    deferred = common.sizes_deferred(sdfg, state, node)
    per = common.FRAGMENT_ROWS * common.warpgroups(threads)
    if rows <= 0 or (rows % per and not deferred):
        return (
            None,
            f"rows ({rows}) must be a positive multiple of {common.FRAGMENT_ROWS} rows per warpgroup ({per} for {threads} threads)",
        )

    in_edge = common.edge_of(state, node, common.FRAGMENT_INPUT_CONNECTOR)
    out_edge = common.edge_of(state, node, common.FRAGMENT_OUTPUT_CONNECTOR, out=True)
    if in_edge is None or out_edge is None or in_edge.data.is_empty() or out_edge.data.is_empty():
        return None, "both _in and _out must be connected"
    in_desc, out_desc = sdfg.arrays[in_edge.data.data], sdfg.arrays[out_edge.data.data]
    in_reg = in_desc.storage == dtypes.StorageType.Register
    out_reg = out_desc.storage == dtypes.StorageType.Register
    if in_reg == out_reg:
        return None, "exactly one side must be a Register fragment"
    load = out_reg
    frag_edge, frag_desc = (out_edge, out_desc) if load else (in_edge, in_desc)
    tile_edge, tile_desc = (in_edge, in_desc) if load else (out_edge, out_desc)
    if tile_desc.storage not in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.GPU_Global):
        return None, f"the tile must be in GPU_Shared or GPU_Global memory (got {tile_desc.storage})"
    if len(tile_edge.data.subset) - sum(1 for s in tile_edge.data.subset.size_exact() if s == 1) > 2:
        return None, "the tile must be two-dimensional"

    if role == FragmentRole.ACCUMULATOR:
        if cols <= 0 or cols % 8:
            return None, f"cols (N = {cols}) must be a positive multiple of 8"
        elements = common.accumulator_elements(rows, cols, threads)
        dtype = common.ACCUMULATOR_TYPE
    else:
        if not load:
            return None, "an A fragment can only be loaded"
        itype = common.input_type(tile_desc.dtype)
        if itype is None:
            return None, f"A fragment type {tile_desc.dtype.to_string()} is not supported"
        if cols <= 0 or cols % itype.k_step:
            return (
                None,
                f"cols (K = {cols}) must be a positive multiple of {itype.k_step} for {tile_desc.dtype.to_string()}",
            )
        elements = common.a_fragment_elements(rows, cols, tile_desc.dtype, threads)
        dtype = tile_desc.dtype
    if frag_desc.dtype != dtype:
        return None, f"the fragment must be of type {dtype.to_string()} (got {frag_desc.dtype.to_string()})"
    if not deferred and (frag_edge.data.subset.num_elements_exact() != elements or frag_desc.total_size != elements):
        return None, f"the fragment must hold {elements} elements per thread (got {frag_desc.shape})"

    swizzle = MemorySwizzle(node.swizzle)
    if swizzle != MemorySwizzle.NONE:
        if role != FragmentRole.A or tile_desc.storage != dtypes.StorageType.GPU_Shared:
            return None, "only an A tile in shared memory can be swizzled"
        reason = common.tile_reason(tile_desc, tile_edge.data.subset, rows, cols, "the swizzled tile")
        if reason is not None:
            return None, reason
        if common.wgmma_swizzle_for(cols, tile_desc.dtype) != swizzle:
            return None, f"a swizzled tile needs rows of exactly one {swizzle.value} span"
    return {
        "load": load,
        "tile_edge": tile_edge,
        "tile_desc": tile_desc,
        "frag_desc": frag_desc,
        "rows": rows,
        "cols": cols,
        "threads": threads,
        "role": role,
        "swizzle": swizzle,
        "sync": node.sync and not load and tile_desc.storage == dtypes.StorageType.GPU_Shared,
    }, None


def _tile_offset(info: dict, row: str, col: str) -> str:
    """The element offset of (``row``, ``col``) of the tile, from the start of the region the connector sees."""
    if info["swizzle"] != MemorySwizzle.NONE:
        span = common.swizzle_span_template(info["swizzle"])
        return (
            f"dace::cuda::wgmma::swizzled_offset<{span}, {info['tile_desc'].dtype.ctype}>({row}, {col}, {info['cols']})"
        )
    subset = info["tile_edge"].data.subset
    dims = [d for d, size in enumerate(subset.size_exact()) if size != 1]
    strides = info["tile_desc"].strides
    return f"({row}) * ({sym2cpp(strides[dims[0]])}) + ({col}) * ({sym2cpp(strides[dims[1]])})"


def _tile_bounds(info: dict) -> tuple[str, str]:
    """The extents of the tile region, which a partial tile at the edge of an array clamps."""
    subset = info["tile_edge"].data.subset
    sizes = [size for size in subset.size_exact() if size != 1]
    return sym2cpp(sizes[0]), sym2cpp(sizes[1])


def fragment_copy_code(node: "MMAFragmentCopy", info: dict) -> str:
    """The device code of an ``MMAFragmentCopy``. Elements outside a partial tile read as zero and are not written."""
    rows, cols, threads = info["rows"], info["cols"], info["threads"]
    fragments = common.fragments_per_warpgroup(rows, threads)
    tile_ctype = info["tile_desc"].dtype.ctype
    frag_ctype = info["frag_desc"].dtype.ctype
    row_bound, col_bound = _tile_bounds(info)
    tile = common.FRAGMENT_INPUT_CONNECTOR if info["load"] else common.FRAGMENT_OUTPUT_CONNECTOR
    frag = common.FRAGMENT_OUTPUT_CONNECTOR if info["load"] else common.FRAGMENT_INPUT_CONNECTOR
    if info["role"] == FragmentRole.ACCUMULATOR:
        per_subtile = cols // 2
        coord = "dace::cuda::wgmma::acc_coord(__e);"
        index = f"__s * {per_subtile} + __e"
        loops = [f"for (int __e = 0; __e < {per_subtile}; ++__e) {{"]
        close = ["}"]
    else:
        itype = common.input_type(info["tile_desc"].dtype)
        k_steps = cols // itype.k_step
        e = itype.a_elements
        coord = f"dace::cuda::wgmma::a_coord<{e}>(__e);\n__col += __ks * {itype.k_step};"
        index = f"(__s * {k_steps} + __ks) * {e} + __e"
        loops = [
            f"for (int __ks = 0; __ks < {k_steps}; ++__ks) {{",
            "DACE_UNROLL",
            f"for (int __e = 0; __e < {e}; ++__e) {{",
        ]
        close = ["}", "}"]
    offset = _tile_offset(info, "__m", "__col")
    in_bounds = f"__m < ({row_bound}) && __col < ({col_bound})"
    if info["load"]:
        body = f"{frag}[{index}] = ({in_bounds}) ? {frag_ctype}({tile}[{offset}]) : {frag_ctype}(0);"
    else:
        body = f"if ({in_bounds}) {tile}[{offset}] = {tile_ctype}({frag}[{index}]);"
    lines = [
        "DACE_UNROLL",
        f"for (int __s = 0; __s < {fragments}; ++__s) {{",
        "DACE_UNROLL",
        *loops,
        f"auto [__row, __col] = {coord}",
        f"const int __m = (__wg * {fragments} + __s) * {common.FRAGMENT_ROWS} + __row;",
        body,
        *close,
        "}",
    ]
    lines = common.group_guard(node, lines)
    if info["sync"]:
        # Outside the guard of the group, which not every thread enters
        # Other threads read the elements this one stored
        lines.append("__syncthreads();")
    return "\n".join(lines)


@library.expansion
class ExpandMMAFragmentCopyNative(ExpandTransformation):
    """Every thread moves its own fragment elements (plain loads and stores, on any GPU)."""

    environments = [WarpgroupMMA]

    @staticmethod
    def expansion(node: "MMAFragmentCopy", parent_state: SDFGState, parent_sdfg: SDFG) -> nodes.Tasklet:
        info, reason = fragment_copy_info(node, parent_state)
        if reason is not None:
            raise ValueError(f"Cannot expand {node.label}: {reason}")
        tile_type = dtypes.pointer(info["tile_desc"].dtype)
        frag_type = dtypes.pointer(info["frag_desc"].dtype)
        in_type, out_type = (tile_type, frag_type) if info["load"] else (frag_type, tile_type)
        return nodes.Tasklet(
            node.label,
            inputs={common.FRAGMENT_INPUT_CONNECTOR: in_type},
            outputs={common.FRAGMENT_OUTPUT_CONNECTOR: out_type},
            code=fragment_copy_code(node, info),
            language=dtypes.Language.CPP,
        )


@library.node
class MMAFragmentCopy(nodes.LibraryNode):
    """Copy between a tile (``GPU_Shared`` or ``GPU_Global``) and the per-thread register fragments of the warpgroup
    MMA layout, collectively by every thread of the block (inside a ``GPU_Device`` map, outside thread-block maps).

    The ``Register`` side (``_in`` or ``_out``) is the fragment, which sets the direction:
    - ``role=ACCUMULATOR``: an ``[M, N]`` tile from or to an accumulator fragment of ``MMA``.
    - ``role=A``: an ``[M, K]`` tile into an A fragment, the register ``A`` operand of ``MMA``. The tile may be in
      the swizzled layout a memory engine copy wrote (``swizzle``).

    A partial tile (a region clamped at the edge of its array) loads zeros and stores only the elements inside.
    A store into shared memory ends with a block barrier unless ``sync`` is cleared.
    """

    implementations = {"native": ExpandMMAFragmentCopyNative}
    default_implementation = "native"

    role = properties.EnumProperty(dtype=FragmentRole, default=FragmentRole.ACCUMULATOR, desc="What is copied.")
    shape = properties.ListProperty(
        element_type=int, default=[64, 64], desc="Shape of the whole tile: [M, N] (accumulator) or [M, K] (A)."
    )
    swizzle = properties.EnumProperty(
        dtype=MemorySwizzle, default=MemorySwizzle.NONE, desc="Layout of a shared A tile written by a swizzled copy."
    )

    sync = properties.Property(
        dtype=bool,
        default=True,
        category="Scheduling",
        desc="End a store into shared memory with __syncthreads(), so every thread sees the whole tile.",
    )
    warpgroups = properties.Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Scheduling",
        desc="Number of warpgroups whose fragments are copied, from ``first_warpgroup`` on. None for every warpgroup "
        "of the block. Set by ``LowerWarpSpecialization`` unless set by the user.",
    )
    first_warpgroup = properties.Property(
        dtype=int,
        default=0,
        category="Scheduling",
        desc="First warpgroup of the block whose fragments are copied (needs ``warpgroups``). Other threads skip the "
        "copy, but take part in its block barrier.",
    )

    def __init__(
        self,
        name: str,
        role: FragmentRole = FragmentRole.ACCUMULATOR,
        shape: tuple[int, int] = (64, 64),
        swizzle: MemorySwizzle = MemorySwizzle.NONE,
        sync: bool = True,
        **kwargs,
    ):
        super().__init__(
            name, inputs={common.FRAGMENT_INPUT_CONNECTOR}, outputs={common.FRAGMENT_OUTPUT_CONNECTOR}, **kwargs
        )
        self.role = role
        self.shape = list(shape)
        self.swizzle = swizzle
        self.sync = sync

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        _, reason = fragment_copy_info(self, state)
        if reason is not None:
            raise ValueError(f"MMAFragmentCopy {self.label}: {reason}")
