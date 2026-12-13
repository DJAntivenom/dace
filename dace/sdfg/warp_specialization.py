# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Structural helpers for warp specialization.

A *warp-specialized region* starts as a ``LoopRegion`` marked with ``is_warp_specialization``. ``LowerWarpSpecialization``
lowers it into a ``ConditionalBlock`` whose branches each carry a warp range (``first_warp``, ``num_warps``) and a
register budget: a *warp-specialized conditional block*. Its branches run concurrently, on different warps of the
thread block.

This module holds the queries and the structural checks that SDFG validation runs on both forms. It is imported by
validation, so it must not import transformations or library nodes at module level.
"""

from collections.abc import Iterator

import dace
from dace import dtypes, nodes, symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState

WARP_THREADS = 32
"""Threads in a warp."""
WARPGROUP_WARPS = 4
"""Warps in a warpgroup, the unit of ``wgmma`` and ``setmaxnreg``."""
WARPGROUP_THREADS = WARP_THREADS * WARPGROUP_WARPS
"""Threads in a warpgroup."""
SM_REGISTERS = 65536
"""Registers an SM holds, shared by the blocks resident on it."""
MIN_REGISTERS, MAX_REGISTERS, REGISTER_STEP = 24, 256, 8
"""Bounds and step of a ``setmaxnreg`` budget."""

_THREAD_BLOCK_SCHEDULES = (
    dtypes.ScheduleType.GPU_ThreadBlock,
    dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
)


def warp_condition(symbol: str, first: int, count: int) -> str:
    """The branch condition selecting warps ``first`` to ``first + count - 1``, for a warp index held in ``symbol``."""
    return f"{first} <= {symbol} and {symbol} < {first + count}"


def is_warp_specialized(block: ControlFlowBlock) -> bool:
    """True if ``block`` is a conditional block of which some branch has a warp range."""
    return isinstance(block, ConditionalBlock) and any(b.warp_range is not None for _, b in block.branches)


def enclosing_warp_range(block: ControlFlowBlock) -> tuple[int, int] | None:
    """The warp range ``(first_warp, num_warps)`` of the nearest branch of a warp-specialized conditional block that
    contains ``block`` (through nested SDFGs), or None."""
    current = block
    while current is not None:
        if isinstance(current, ControlFlowRegion) and current.warp_range is not None:
            return current.warp_range
        if isinstance(current, dace.SDFG):
            current = current.parent  # The state holding the nested SDFG
        else:
            current = current.parent_graph
    return None


def enclosing_kernel(sdfg: dace.SDFG) -> tuple[SDFGState | None, nodes.MapEntry | None]:
    """The ``GPU_Device`` map entry around ``sdfg`` (through nested SDFGs) and the state holding it, or Nones."""
    while sdfg is not None and sdfg.parent is not None:
        state, node = sdfg.parent, sdfg.parent_nsdfg_node
        sdict = state.scope_dict()
        scope = sdict[node]
        while scope is not None:
            if scope.schedule == dtypes.ScheduleType.GPU_Device:
                return state, scope
            scope = sdict[scope]
        sdfg = state.sdfg
    return None, None


def in_thread_block_map(sdfg: dace.SDFG) -> bool:
    """True if ``sdfg`` is nested (at any depth) inside a thread-block or ``GPU_Warp`` map."""
    # Avoid import loop
    from dace.sdfg.scope import is_in_scope

    if sdfg.parent is None:
        return False
    return is_in_scope(
        sdfg.parent_sdfg,
        sdfg.parent,
        sdfg.parent_nsdfg_node,
        list(_THREAD_BLOCK_SCHEDULES) + [dtypes.ScheduleType.GPU_Warp],
    )


def kernel_block_threads(entry: nodes.MapEntry) -> int | None:
    """The number of threads per block given by the constant ``gpu_block_size`` of kernel ``entry``, or None."""
    size = entry.map.gpu_block_size
    if not size:
        return None
    total = 1
    for s in size:
        if symbolic.issymbolic(s):
            return None
        total *= int(s)
    return total


def kernel_nodes(state: SDFGState, entry: nodes.MapEntry) -> Iterator[tuple[nodes.Node, SDFGState]]:
    """Every node inside kernel ``entry`` (in ``state``) with its state, nested SDFGs included."""
    for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        yield node, state
        if isinstance(node, nodes.NestedSDFG):
            yield from node.sdfg.all_nodes_recursive()


def region_nodes(region: ControlFlowRegion) -> Iterator[tuple[nodes.Node, SDFGState]]:
    """Every node inside ``region`` with its state, nested SDFGs included."""
    for state in region.states():
        for node in state.nodes():
            yield node, state
            if isinstance(node, nodes.NestedSDFG):
                yield from node.sdfg.all_nodes_recursive()


def kernel_has_marked_loop(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """True if kernel ``entry`` (in ``state``) contains a loop marked for warp specialization."""
    for node, _ in kernel_nodes(state, entry):
        if isinstance(node, nodes.NestedSDFG):
            if any(
                isinstance(r, LoopRegion) and r.is_warp_specialization for r in node.sdfg.all_control_flow_regions()
            ):
                return True
    return False


def _is_tile_node(node: nodes.Node) -> bool:
    """True for a warp or block tile node (``TileOp`` of a group other than THREAD)."""
    # Avoid import loop (library nodes import the SDFG modules)
    from dace.libraries.tileops.dispatch import TileGroup
    from dace.libraries.tileops.nodes.tile_op import TileOp

    return isinstance(node, TileOp) and node.group is not TileGroup.THREAD


def _kernel_reason(state: SDFGState, entry: nodes.MapEntry) -> str | None:
    """Why kernel ``entry`` cannot hold warp specialization: a ``GPU_Warp`` map or a warp or block tile node."""
    for node, _ in kernel_nodes(state, entry):
        if isinstance(node, nodes.MapEntry) and node.schedule == dtypes.ScheduleType.GPU_Warp:
            return f"its kernel must not contain a GPU_Warp map ({node.label})"
        if _is_tile_node(node):
            return f"its kernel must not contain warp or block tile nodes ({node.label})"
    return None


def _block_threads_reason(entry: nodes.MapEntry) -> tuple[int | None, str | None]:
    """The constant block size of kernel ``entry`` if it holds at least two whole warpgroups, else a reason."""
    threads = kernel_block_threads(entry)
    if threads is None:
        return None, f"its kernel ({entry.label}) needs a constant gpu_block_size"
    if threads % WARPGROUP_THREADS or threads < 2 * WARPGROUP_THREADS:
        return None, (
            f"the block size of its kernel ({threads}) must be a multiple of {WARPGROUP_THREADS} threads and hold at "
            "least two warpgroups (a producer and a consumer)"
        )
    return threads, None


def marked_loop_reason(loop: LoopRegion) -> str | None:
    """Why the loop ``loop``, marked for warp specialization, is structurally invalid, or None.

    Only checks what needs no analysis; ``LowerWarpSpecialization`` checks the rest.
    """
    if loop.pipeline_depth < 2:
        return f"pipeline_depth must be at least 2 (got {loop.pipeline_depth})"
    for region in loop.all_control_flow_regions(recursive=True):
        if region is not loop and isinstance(region, LoopRegion) and region.is_warp_specialization:
            return f"it must not contain another loop marked for warp specialization ({region.label})"
    sdfg = loop.sdfg
    kstate, entry = enclosing_kernel(sdfg)
    if entry is None:
        return "it must be inside a GPU_Device map (kernel)"
    if in_thread_block_map(sdfg):
        return "it must not be inside a GPU_ThreadBlock or GPU_Warp map"
    _, reason = _block_threads_reason(entry)
    return reason or _kernel_reason(kstate, entry)


def library_node_reason(node: nodes.LibraryNode, state: SDFGState) -> str | None:
    """Why library node ``node`` (in ``state``) may not run inside a warp-specialized region, or None.

    Inside a branch, a thread-block map spreads its iterations over the threads of the branch only, not over the
    whole block, and a block barrier deadlocks. An expansion that creates thread-block maps or reads ``threadIdx``
    could therefore change its meaning silently. A library node joins this allow list only once its expansions have
    been checked for such block-wide assumptions:

    - ``MMA``, ``MMAWait`` and loads of ``A`` fragments (``MMAFragmentCopy``) act on the warpgroups of their own
      properties and synchronize them through named barriers.
    - ``Sync`` of a warp or of warpgroups (named barriers).
    - Memory engine (TMA) loads and ``MemoryEngineWait``: only the leader thread issues, and waits are per thread.
    - Copies that every thread runs on its own: single elements, or inside a thread-block map.
    - A fill of ``Register`` data: every thread fills its own registers in a sequential map.
    """
    # Avoid import loop (library nodes import the SDFG modules)
    from dace.libraries.standard.nodes.copy.common import memory_engine_geometry
    from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
    from dace.libraries.standard.nodes.fill.node import FillLibraryNode
    from dace.libraries.standard.nodes.memory_engine_wait import MemoryEngineWait
    from dace.libraries.standard.nodes.mma.common import FragmentRole
    from dace.libraries.standard.nodes.mma.fragment import MMAFragmentCopy
    from dace.libraries.standard.nodes.mma.node import MMA
    from dace.libraries.standard.nodes.mma.wait import MMAWait
    from dace.libraries.standard.nodes.sync import Sync, SyncScope

    if isinstance(node, (MMA, MMAWait, MemoryEngineWait)):
        return None
    if isinstance(node, MMAFragmentCopy):
        if FragmentRole(node.role) == FragmentRole.A:
            return None
        return f"{node.label} must load an A fragment: other fragment copies synchronize the whole block"
    if isinstance(node, Sync):
        if node.scope in (SyncScope.WARP, SyncScope.WARPGROUP, SyncScope.WARPGROUP_RANGE):
            return None
        return f"{node.label} is a {node.scope.value} barrier, which only the warps of the branch would reach"
    if isinstance(node, CopyLibraryNode):
        if node.implementation == "MemoryEngineBulk":
            geometry, _ = memory_engine_geometry(node, state)
            if geometry is not None and geometry.is_load:
                return None
        elif node.implementation in (None, "Auto", "Tasklet", "MappedTasklet") and _is_thread_level_copy(node, state):
            return None
        return (
            f"{node.label} must be a memory engine (TMA) load, a single element or inside a thread-block map: other "
            "copies spread their elements over the threads of the whole block"
        )
    if isinstance(node, FillLibraryNode):
        edges = [e for e in state.out_edges(node) if not e.data.is_empty()]
        if edges and all(state.sdfg.arrays[e.data.data].storage == dtypes.StorageType.Register for e in edges):
            return None
        return f"{node.label} may only fill Register data, which every thread fills on its own"
    return (
        f"{node.label} ({type(node).__name__}) is not supported in a warp-specialized region, whose library nodes "
        "are limited to MMA, MMAWait, loads of A fragments, warp and warpgroup Sync, memory engine loads and waits, "
        "and fills of Register data"
    )


def _is_thread_level_copy(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """True if every thread runs copy ``node`` on its own: it is nested in a thread-level map or moves one element,
    which ``select_copy_implementation`` then expands into per-thread code."""
    if _in_thread_level_scope(state, node):
        return True
    edges = [e for e in state.all_edges(node) if not e.data.is_empty()]
    return bool(edges) and all(e.data.subset is not None and e.data.subset.num_elements_exact() == 1 for e in edges)


def _in_thread_level_scope(state: SDFGState, node: nodes.Node) -> bool:
    """True if ``node`` is nested in a thread-block or ``GPU_Warp`` map, in its state or around its SDFG."""
    sdict = state.scope_dict()
    scope = sdict[node]
    while scope is not None:
        if scope.schedule in _THREAD_BLOCK_SCHEDULES or scope.schedule == dtypes.ScheduleType.GPU_Warp:
            return True
        scope = sdict[scope]
    return in_thread_block_map(state.sdfg)


def map_reason(entry: nodes.MapEntry, state: SDFGState, before_inference: bool = False) -> str | None:
    """Why map ``entry`` (in ``state``) may not run inside a warp-specialized region, or None.

    Sequential maps run on every thread of the branch. A ``GPU_ThreadBlock`` map spreads its iterations over the
    threads of the branch (counted from the first thread of its warp range), so it must not be nested in another
    thread-level map.

    :param before_inference: Also accept ``Default`` maps, which schedule inference turns into one of the above.
    """
    schedule = entry.map.schedule
    allowed = [dtypes.ScheduleType.Sequential, dtypes.ScheduleType.GPU_ThreadBlock]
    if before_inference:
        allowed.append(dtypes.ScheduleType.Default)
    if schedule not in allowed:
        return f"maps in a warp-specialized region must be Sequential or GPU_ThreadBlock ({entry.label} is {schedule.name})"
    if schedule != dtypes.ScheduleType.Sequential and _in_thread_level_scope(state, entry):
        return f"{entry.label} must not be nested in another thread-block map inside a warp-specialized region"
    return None


def branch_thread_block_maps(sdfg: dace.SDFG) -> set[nodes.MapEntry]:
    """Every ``GPU_ThreadBlock`` map inside a branch of a warp-specialized conditional block of ``sdfg``."""
    found = set()
    for region in sdfg.all_control_flow_regions(recursive=True):
        if not is_warp_specialized(region):
            continue
        for _, branch in region.branches:
            for node, _ in region_nodes(branch):
                if isinstance(node, nodes.MapEntry) and node.map.schedule in _THREAD_BLOCK_SCHEDULES:
                    found.add(node)
    return found


def _condition_matches(condition, symbol_candidates: set[str], first: int, count: int) -> bool:
    """True if the branch condition ``condition`` selects exactly the warp range ``first``, ``count``."""
    if condition is None:
        return False
    text = condition.as_string.strip()
    for symbol in symbol_candidates:
        expected = warp_condition(symbol, first, count)
        if text == expected:
            return True
        try:
            if symbolic.pystr_to_symbolic(text) == symbolic.pystr_to_symbolic(expected):
                return True
        except (TypeError, SyntaxError, ValueError):
            continue
    return False


def specialized_region_reason(block: ConditionalBlock) -> str | None:
    """Why the warp-specialized conditional block ``block`` is structurally invalid, or None."""
    # Avoid import loop (library nodes import the SDFG modules)
    from dace.libraries.standard.nodes.mma.fragment import MMAFragmentCopy
    from dace.libraries.standard.nodes.mma.node import MMA
    from dace.libraries.standard.nodes.sync import Sync, SyncScope

    sdfg = block.sdfg
    kstate, entry = enclosing_kernel(sdfg)
    if entry is None:
        return "it must be inside a GPU_Device map (kernel)"
    if in_thread_block_map(sdfg):
        return "it must not be inside a GPU_ThreadBlock or GPU_Warp map"
    threads, reason = _block_threads_reason(entry)
    if reason is not None:
        return reason
    block_warps = threads // WARP_THREADS

    taken: list[tuple[int, int, str]] = []
    total_registers, budgeted = 0, False
    for condition, branch in block.branches:
        if branch.warp_range is None:
            return f"every branch must have a warp range ({branch.label} has none)"
        first, count = branch.warp_range
        if count <= 0 or first < 0 or first % WARPGROUP_WARPS or count % WARPGROUP_WARPS:
            return f"the warp range of {branch.label} ({first}, {count}) must be whole, non-empty warpgroups"
        if first + count > block_warps:
            return f"the warp range of {branch.label} ({first}:{first + count}) exceeds the {block_warps} warps of the block"
        for ofirst, ocount, olabel in taken:
            if first < ofirst + ocount and ofirst < first + count:
                return f"the warp ranges of {branch.label} and {olabel} overlap"
        taken.append((first, count, branch.label))
        symbols = {str(s) for s in symbolic.free_symbols_and_functions(condition.as_string)} if condition else set()
        if not _condition_matches(condition, symbols, first, count):
            return f"the condition of {branch.label} must select warps {first}:{first + count} (got {condition and condition.as_string})"

        budget = branch.register_budget
        if budget:
            budgeted = True
            if budget < MIN_REGISTERS or budget > MAX_REGISTERS or budget % REGISTER_STEP:
                return f"the register budget of {branch.label} ({budget}) must be a multiple of {REGISTER_STEP} from {MIN_REGISTERS} to {MAX_REGISTERS}"
            total_registers += budget * count * WARP_THREADS

        first_wg, wgs = first // WARPGROUP_WARPS, count // WARPGROUP_WARPS
        for node, nstate in region_nodes(branch):
            if isinstance(node, (MMA, MMAFragmentCopy)) and (
                node.warpgroups != wgs or node.first_warpgroup != first_wg
            ):
                return (
                    f"{node.label} must act on the warpgroups of its branch {branch.label} (warpgroups={wgs}, "
                    f"first_warpgroup={first_wg}; got {node.warpgroups}, {node.first_warpgroup})"
                )
            if isinstance(node, Sync) and node.scope == SyncScope.BLOCK:
                return f"{branch.label} must not contain a block barrier ({node.label}): only its warps reach it"
            if isinstance(node, nodes.LibraryNode):
                reason = library_node_reason(node, nstate)
                if reason is not None:
                    return f"in {branch.label}: {reason}"
            elif isinstance(node, nodes.MapEntry):
                reason = map_reason(node, nstate)
                if reason is not None:
                    return f"in {branch.label}: {reason}"
            elif isinstance(node, nodes.NestedSDFG):
                for region in node.sdfg.all_control_flow_regions(recursive=True):
                    if is_warp_specialized(region):
                        return f"{branch.label} must not contain another warp-specialized region ({region.label})"
        for region in branch.all_control_flow_regions():
            if region is not branch and is_warp_specialized(region):
                return f"{branch.label} must not contain another warp-specialized region ({region.label})"

    if budgeted:
        launch = entry.map.gpu_maxnreg
        if not launch:
            return f"branches with register budgets need a pinned register count (gpu_maxnreg of {entry.label})"
        unbudgeted = sum(b.num_warps * WARP_THREADS for _, b in block.branches if not b.register_budget)
        total_registers += unbudgeted * launch
        if total_registers > launch * threads:
            return (
                f"the branches use {total_registers} registers, more than the {launch} x {threads} = "
                f"{launch * threads} the block launches with"
            )
    return _kernel_reason(kstate, entry)


def warp_range_misuse_reason(region: ControlFlowRegion) -> str | None:
    """Why ``region`` carries warp properties it must not have, or None.

    Only branches of a conditional block may have a warp range, and only regions with a warp range a register budget.
    """
    if isinstance(region, (LoopRegion, dace.SDFG)) or not isinstance(region.parent_graph, ConditionalBlock):
        if region.first_warp is not None or region.num_warps is not None or region.register_budget:
            return "only branches of a conditional block may have a warp range or register budget"
    elif (region.first_warp is None) != (region.num_warps is None):
        return "first_warp and num_warps must be set together"
    elif region.register_budget and region.warp_range is None:
        return "a register budget needs a warp range"
    return None
