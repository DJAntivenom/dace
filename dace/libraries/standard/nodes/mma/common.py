# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared pieces of the ``MMA``, ``MMAFragmentCopy`` and ``MMAWait`` library nodes and their expansions.

Imported by the nodes and their expansions, so it must not import any of them.

**Overview** An ``MMA`` node computes ``C[M, N] += A[M, K] @ B[K, N]`` on one tile, collectively by every thread of the
thread block (it sits inside a ``GPU_Device`` map, outside any thread-block map, like a memory engine copy). The block
consists of ``W`` warpgroups of 128 threads. Warpgroup ``g`` computes the ``R = M / (64 W)`` fragments of 64 rows
``(g R + s) * 64``, ``s < R``.

``C`` lives in registers as an *accumulator fragment*: a transient per-thread ``Register`` array of ``R * N / 2``
floats, in the layout of the wgmma instructions (see ``dace/cuda/wgmma.cuh``). ``A`` is either a ``GPU_Shared`` tile or
an *A fragment* of ``R * (K / k_step) * e`` elements, ``e`` per instruction step (8 halves for f16, 4 tf32 values).
``B`` is always a ``GPU_Shared`` tile. ``MMAFragmentCopy`` moves fragments from and to tiles.

Shared memory operands are K-major: ``A`` is ``[M, K]`` and ``B`` is stored transposed as ``[N, K]``, both with rows of
exactly ``K`` contiguous elements. For the wgmma instructions, a row is one swizzle span (``K * itemsize`` is 32, 64 or
128 bytes) and the tile is swizzled as the memory engine writes it (``MemorySwizzle``).
"""

import enum
from dataclasses import dataclass

import dace
from dace import data, dtypes, nodes, symbolic
from dace.codegen.common import get_gpu_backend
from dace.libraries.standard.nodes.copy.common import MemorySwizzle, swizzle_bytes
from dace.sdfg import warp_specialization
from dace.sdfg.scope import is_in_scope

A_CONNECTOR = "_a"
"""``A`` operand: a ``GPU_Shared`` ``[M, K]`` tile or an A fragment."""
B_CONNECTOR = "_b"
"""``B`` operand: a ``GPU_Shared`` ``[N, K]`` tile (``B`` transposed, i.e., K-major)."""
C_INPUT_CONNECTOR = "_cin"
"""The accumulator fragment before the MMA."""
C_OUTPUT_CONNECTOR = "_c"
"""The accumulator fragment after the MMA (wired to the same container as ``_cin``)."""

FRAGMENT_INPUT_CONNECTOR = "_in"
FRAGMENT_OUTPUT_CONNECTOR = "_out"

WARPGROUP_THREADS = 128
"""Threads that execute one warpgroup MMA instruction together."""
FRAGMENT_ROWS = 64
"""Rows (M) of the fragment one warpgroup MMA instruction computes."""
MAX_INSTRUCTION_N = 256
"""Largest N of one warpgroup MMA instruction."""
ACCUMULATOR_TYPE = dtypes.float32
"""Type of the accumulator fragment."""


@dataclass(frozen=True)
class InputType:
    """How the warpgroup MMA instructions treat one input data type."""

    ptx: str
    """Type in the instruction name."""
    k_step: int
    """K of one instruction."""
    a_elements: int
    """Elements of one instruction step of the A fragment per thread."""


INPUT_TYPES = {
    dtypes.float16: InputType(ptx="f16", k_step=16, a_elements=8),
    # fp32 operands are multiplied as tf32
    dtypes.float32: InputType(ptx="tf32", k_step=8, a_elements=4),
}
"""Supported operand types."""


class FragmentRole(enum.Enum):
    """What an ``MMAFragmentCopy`` moves."""

    ACCUMULATOR = "accumulator"
    """The ``[M, N]`` accumulator (``C``), in either direction"""
    A = "a"
    """The ``[M, K]`` ``A`` operand, from a tile into registers"""


def input_type(dtype: dtypes.typeclass) -> InputType | None:
    """The instruction properties of operand type ``dtype``, or None if it is not supported."""
    return INPUT_TYPES.get(dtype)


def warpgroups(block_threads: int) -> int:
    """The number of warpgroups of a block of ``block_threads`` threads."""
    return block_threads // WARPGROUP_THREADS


def fragments_per_warpgroup(m: int, block_threads: int) -> int:
    """How many 64-row fragments each warpgroup computes of an ``m``-row tile."""
    return m // (FRAGMENT_ROWS * warpgroups(block_threads))


def accumulator_elements(m: int, n: int, block_threads: int) -> int:
    """Elements per thread of the accumulator fragment of an ``[M, N]`` tile."""
    return fragments_per_warpgroup(m, block_threads) * n // 2


def a_fragment_elements(m: int, k: int, dtype: dtypes.typeclass, block_threads: int) -> int:
    """Elements per thread of the A fragment of an ``[M, K]`` tile of ``dtype``."""
    itype = INPUT_TYPES[dtype]
    return fragments_per_warpgroup(m, block_threads) * (k // itype.k_step) * itype.a_elements


def instruction_n_splits(n: int) -> list[tuple[int, int]]:
    """``(n0, width)`` of the instructions covering ``n`` columns, each at most ``MAX_INSTRUCTION_N`` wide."""
    splits, n0 = [], 0
    while n0 < n:
        width = min(MAX_INSTRUCTION_N, n - n0)
        splits.append((n0, width))
        n0 += width
    return splits


def wgmma_swizzle_for(k: int, dtype: dtypes.typeclass) -> MemorySwizzle | None:
    """The swizzle whose span is a row of ``K`` elements of ``dtype``, or None if there is none."""
    span = k * dtype.bytes
    return {32: MemorySwizzle.B32, 64: MemorySwizzle.B64, 128: MemorySwizzle.B128}.get(span)


def swizzle_span_template(swizzle: MemorySwizzle | None) -> int:
    """The template argument of ``dace::cuda::wgmma::swizzled_offset`` (0 for unswizzled tiles)."""
    return swizzle_bytes(swizzle) if swizzle is not None else 0


def cuda_archs_support_wgmma() -> bool:
    """True if every architecture in ``compiler.cuda.cuda_arch`` is ``90a``: warpgroup MMA only exists there (not on
    later architectures, and not without the architecture-specific ``a`` suffix). Native (empty) is not accepted,
    since it compiles without the suffix."""
    archs = dace.Config.get("compiler", "cuda", "cuda_arch").replace(";", ",").split(",")
    archs = [a.strip() for a in archs if a.strip()]
    return bool(archs) and all(a in ("90a", "sm_90a", "compute_90a") for a in archs)


def edge_of(state: dace.SDFGState, node: nodes.Node, conn: str, out: bool = False):
    """The edge of ``node`` at connector ``conn``, or None."""
    edges = state.out_edges(node) if out else state.in_edges(node)
    return next((e for e in edges if (e.src_conn if out else e.dst_conn) == conn), None)


def kernel_scope(
    sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node
) -> tuple[dace.SDFGState | None, nodes.MapEntry | None]:
    """The ``GPU_Device`` map entry enclosing ``node`` (through nested SDFGs) and the state holding it, or Nones."""
    while sdfg is not None:
        sdict = state.scope_dict()
        scope = sdict[node]
        while scope is not None:
            if scope.schedule == dtypes.ScheduleType.GPU_Device:
                return state, scope
            scope = sdict[scope]
        if sdfg.parent is None:
            break
        state, node = sdfg.parent, sdfg.parent_nsdfg_node
        sdfg = state.sdfg
    return None, None


def kernel_threadblock_maps(state: dace.SDFGState, entry: nodes.MapEntry) -> list[nodes.MapEntry]:
    """The ``GPU_ThreadBlock`` maps inside the kernel of ``entry`` (in ``state``), through nested SDFGs."""
    found = []

    def visit(nodes_iter):
        for n in nodes_iter:
            if isinstance(n, nodes.MapEntry) and n.schedule in (
                dtypes.ScheduleType.GPU_ThreadBlock,
                dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
            ):
                found.append(n)
            elif isinstance(n, nodes.NestedSDFG):
                for nstate in n.sdfg.states():
                    visit(nstate.nodes())

    visit(state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes())
    return found


def block_threads(sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node) -> int | None:
    """The number of threads per block of the kernel enclosing ``node``: its ``gpu_block_size``, else the size of its
    largest thread-block map. None outside a kernel or for a symbolic block size."""
    kstate, entry = kernel_scope(sdfg, state, node)
    if entry is None:
        return None
    if entry.map.gpu_block_size:
        sizes = [entry.map.gpu_block_size]
    else:
        sizes = [m.map.range.size() for m in kernel_threadblock_maps(kstate, entry)]
    totals = []
    for size in sizes:
        total = 1
        for s in size:
            if symbolic.issymbolic(s):
                return None
            total *= int(s)
        totals.append(total)
    return max(totals) if totals else None


def block_level_reason(sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.Node) -> str | None:
    """Why ``node`` cannot run as a block-collective warpgroup operation, or None if it can."""
    if not is_in_scope(sdfg, state, node, [dtypes.ScheduleType.GPU_Device]):
        return "Must be placed inside a GPU_Device map (kernel)"
    sub_block = [
        dtypes.ScheduleType.GPU_ThreadBlock,
        dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
        dtypes.ScheduleType.GPU_Warp,
    ]
    if is_in_scope(sdfg, state, node, sub_block):
        return "MMA is a thread-block-level operation and must not be nested inside a GPU_ThreadBlock or GPU_Warp map"
    if get_gpu_backend() != "cuda":
        return "Requires the CUDA backend"
    kstate, entry = kernel_scope(sdfg, state, node)
    if not kernel_threadblock_maps(kstate, entry):
        # Without one, every point of the kernel map is a thread, not a thread block
        return "Kernel must contain a GPU_ThreadBlock map, so that the kernel map iterates over thread blocks and not threads"
    threads = block_threads(sdfg, state, node)
    if threads is None:
        return "the block size of its kernel must be a constant (set gpu_block_size)"
    if threads % WARPGROUP_THREADS:
        return f"the block size of its kernel ({threads}) must be a multiple of {WARPGROUP_THREADS} (a warpgroup)"
    return None


def group_threads(node: nodes.LibraryNode, block: int | None) -> int | None:
    """The number of threads of the group that ``node`` acts on: its ``warpgroups`` if set, else the whole block of
    ``block`` threads (None if that is unknown)."""
    if node.warpgroups:
        return node.warpgroups * WARPGROUP_THREADS
    return block


def group_reason(node: nodes.LibraryNode, block: int) -> str | None:
    """Why the warpgroups ``node`` acts on (``first_warpgroup``, ``warpgroups``) do not fit in a block of ``block``
    threads, or None."""
    if node.warpgroups is None:
        if node.first_warpgroup:
            return "first_warpgroup needs warpgroups to be set"
        return None
    first, count = node.first_warpgroup, node.warpgroups
    if count <= 0 or first < 0 or first + count > warpgroups(block):
        return (
            f"the warpgroups {first}:{first + count} it acts on must lie in the {warpgroups(block)} warpgroups of the "
            "block"
        )
    return None


def sizes_deferred(sdfg: dace.SDFG, state: dace.SDFGState, node: nodes.LibraryNode) -> bool:
    """True if the warpgroup count of ``node`` is unset and its kernel contains a loop marked for warp
    specialization: ``LowerWarpSpecialization`` then sets the count and sizes the fragments, so their checks wait."""
    if node.warpgroups is not None:
        return False
    kstate, entry = kernel_scope(sdfg, state, node)
    return entry is not None and warp_specialization.kernel_has_marked_loop(kstate, entry)


def group_guard(node: nodes.LibraryNode, body: list[str]) -> list[str]:
    """Device code declaring ``__wg``, the index of the executing warpgroup within the group of ``node``, and running
    ``body`` only on threads of that group. Without a set ``warpgroups``, the group is the whole block (no guard)."""
    if node.warpgroups is None:
        return ["const int __wg = dace::cuda::wgmma::warpgroup_index();", *body]
    return [
        f"const int __wg = dace::cuda::wgmma::warpgroup_index() - {node.first_warpgroup};",
        f"if (__wg >= 0 && __wg < {node.warpgroups}) {{",
        *body,
        "}",
    ]


def tile_reason(desc: data.Data, subset, rows: int, cols: int, name: str) -> str | None:
    """Why the region ``subset`` of ``desc`` is not a dense ``[rows, cols]`` tile with contiguous rows, or None.

    Unit dimensions (e.g., the slot of a multiple-buffered array) are ignored.

    :param desc: The array.
    :param subset: The region of ``desc`` the connector sees.
    :param rows: The expected number of rows.
    :param cols: The expected number of contiguous elements per row.
    :param name: The connector, for the message.
    """
    if not isinstance(desc, data.Array):
        return f"{name} must be an array"
    sizes = subset.size_exact()
    dims = [d for d, size in enumerate(sizes) if not (not symbolic.issymbolic(size) and int(size) == 1)]
    if len(dims) != 2:
        return f"{name} must be a 2D tile (got a region of size {list(sizes)})"
    try:
        shape = [int(sizes[d]) for d in dims]
        strides = [int(desc.strides[d]) for d in dims]
    except TypeError:
        return f"{name} must have a constant shape and strides"
    if shape != [rows, cols] or strides != [cols, 1]:
        return (
            f"{name} must be a dense [{rows}, {cols}] tile with contiguous rows (got shape {shape}, strides {strides})"
        )
    return None


def outer_desc(state: dace.SDFGState, edge, out: bool = False) -> tuple[str, data.Data]:
    """Name and descriptor of the container at the outer end of ``edge`` (through scopes, in its SDFG)."""
    path = state.memlet_path(edge)
    an = path[-1].dst if out else path[0].src
    if not isinstance(an, nodes.AccessNode):
        raise ValueError(f"{edge} does not connect to an access node")
    return an.data, state.sdfg.arrays[an.data]
