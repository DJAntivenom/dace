# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lower loops marked for warp specialization into warp-specialized conditional blocks.

A ``LoopRegion`` with ``is_warp_specialization`` and a ``pipeline_depth D >= 2``, whose body fills staged buffers with
asynchronous memory engine loads and computes on them, becomes::

    ConditionalBlock
      if warps 0:4      (producer, register budget P)   loop { PRODUCE tile n into slot n % D }
      if warps 4:T/32   (consumers, register budget C)  loop { CONSUME tile n from slot n % D }

for a block of ``T`` threads. Both loops have the range of the marked loop. The first warpgroup issues the staged
copies and the others compute, concurrently. ``InsertAsyncWaits`` (in the same pipeline, after this pass) hands the
slots over between them through ``full`` and ``empty`` mbarriers. This pass inserts no barriers or waits.

The consumer loop runs the rest of the body: ``MMA`` nodes or general code (see ``body_reason``). Thread-block maps
in it spread their iterations over the consumer threads only, and its block barriers become barriers over the
consumer warpgroups.

The branch conditions read the warp index of the thread from a symbol, which a new start state of the SDFG sets. Each
branch switches to its register budget when it starts and back to the launch count when it ends.
"""

import copy
import re
import warnings

from dace import SDFG, config, dtypes, nodes, properties, symbolic
from dace.codegen.targets.cpp import sym2cpp
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.mma import common as mma_common
from dace.libraries.standard.nodes.mma.node import MMA
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import warp_specialization as ws
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import insert_async_waits
from dace.transformation.passes.analysis.loop_analysis import get_init_assignment, get_loop_stride
from dace.transformation.passes.multiple_buffering import (
    add_slot_dimension,
    check_loop,
    find_staged_buffers,
    normalized_index,
    split_body,
)
from dace.transformation.passes.warp_specialization import budgets
from dace.transformation.passes.warp_specialization.fragments import WarpSpecializationError, plan_groups
from dace.transformation.passes.warp_specialization.report import SpecializedLoop

#: The warps of the producer: the first warpgroup of the block.
PRODUCER_WARPS = ws.WARPGROUP_WARPS
#: The name the warp index symbol gets, made unique per SDFG.
WARP_SYMBOL = "__dace_warp"


@properties.make_properties
@transformation.explicit_cf_compatible
class LowerWarpSpecialization(ppl.Pass):
    """Split every loop marked for warp specialization into a producer and a consumer branch.

    Run it on explicit memory engine copies (``InsertMemoryEngineBulkCopies``) after ``ConfigureMMAOperands`` and
    before ``InsertAsyncWaits``, in one pipeline with the latter, and before library nodes are expanded. Experimental
    CUDA backend only. A marked loop that cannot be split is an error: it does not fall back to multiple buffering.
    """

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.CFG
            | ppl.Modifies.Descriptors
            | ppl.Modifies.AccessNodes
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Memlets
            | ppl.Modifies.Symbols
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _) -> list[SpecializedLoop] | None:
        """
        :return: Every split loop, or None if no loop is marked.
        :raises WarpSpecializationError: If a marked loop cannot be split.
        """
        loops = [
            region
            for region in sdfg.all_control_flow_regions(recursive=True, parent_first=False)
            if isinstance(region, LoopRegion) and region.is_warp_specialization
        ]
        if not loops:
            return None
        reason = backend_reason()
        if reason is not None:
            raise WarpSpecializationError(f"Cannot lower warp-specialized loop {loops[0].label}: {reason}")
        warp_symbols: dict[int, str] = {}
        results = [lower_loop(loop, warp_symbols) for loop in loops]
        sdfg.reset_cfg_list()
        return results


def backend_reason() -> str | None:
    """Why the configured code generator cannot run warp-specialized regions, or None."""
    if config.Config.get("compiler", "cuda", "implementation") != "experimental":
        return "only the experimental CUDA backend supports warp specialization (compiler.cuda.implementation)"
    if not mma_common.cuda_archs_support_wgmma():
        return "warp specialization requires compiler.cuda.cuda_arch to be 90a (Hopper)"
    return None


#: Device code that assumes the whole thread block runs it. Tasklets with it are only warned about: they cannot be
#: analyzed, and inside the consumer branch only the consumer warps run them.
_BLOCK_WIDE_CODE = re.compile(r"\b(threadIdx|blockDim|__syncthreads|__syncthreads_\w+)\b|\bbar(rier)?\.sync\b")


def body_reason(loop: LoopRegion) -> str | None:
    """Why the body of ``loop`` holds something a warp-specialized loop cannot run, or None.

    The staged copies, memory engine (TMA) loads, go to the producer. Everything else runs in the consumer branch,
    on the consumer warps only, so it is limited to what does not assume the whole thread block: any control flow
    (``check_loop`` rules out ``break``, ``continue`` and ``return``), access nodes, tasklets, nested SDFGs, Sequential
    and thread-block maps (spread over the consumer threads) and the library nodes of
    ``warp_specialization.library_node_reason``. Warns about tasklets whose code reads ``threadIdx`` or synchronizes
    the block.
    """
    for node, state in ws.region_nodes(loop):
        if isinstance(node, (nodes.AccessNode, nodes.MapExit, nodes.NestedSDFG)):
            continue
        if isinstance(node, nodes.Tasklet):
            if _BLOCK_WIDE_CODE.search(node.code.as_string or ""):
                warnings.warn(
                    f"Tasklet {node.label} in warp-specialized loop {loop.label} uses block-wide thread indices or "
                    "barriers, but only the consumer warps run it",
                    UserWarning,
                )
            continue
        if isinstance(node, nodes.MapEntry):
            reason = ws.map_reason(node, state, before_inference=True)
        elif isinstance(node, Sync) and node.scope == SyncScope.BLOCK:
            reason = None  # Becomes a barrier over the consumer warpgroups (_rewrite_block_barriers)
        elif isinstance(node, nodes.LibraryNode):
            reason = ws.library_node_reason(node, state)
            if reason is None and isinstance(node, MMA) and node.proxy_fence:
                reason = (
                    f"threads write the operands of {node.label} (it needs a proxy fence and block barrier): only "
                    "memory engine loads may fill them"
                )
        else:
            reason = f"{node.label} ({type(node).__name__}) is not supported in a warp-specialized loop"
        if reason is not None:
            return reason
    return None


def _rewrite_block_barriers(consume: ControlFlowRegion, first_warpgroup: int, warpgroups: int) -> None:
    """Turn the block barriers of the consumer body into barriers over the consumer warpgroups, which are the only
    threads that reach them."""
    for node, _ in ws.region_nodes(consume):
        if isinstance(node, Sync) and node.scope == SyncScope.BLOCK:
            node.scope = SyncScope.WARPGROUP_RANGE
            node.first_warpgroup, node.warpgroups = first_warpgroup, warpgroups


def _is_memory_engine_copy(node: nodes.Node | None) -> bool:
    return isinstance(node, CopyLibraryNode) and node.implementation == "MemoryEngineBulk"


def _raise(loop: LoopRegion, reason: str | None) -> None:
    if reason is not None:
        raise WarpSpecializationError(f"Cannot lower warp-specialized loop {loop.label}: {reason}")


def _states_outside(sdfg: SDFG, loop: LoopRegion) -> list[SDFGState]:
    inside = set(loop.all_control_flow_blocks(recursive=True))
    return [s for s in sdfg.states() if s not in inside]


def _crossing_registers(loop: LoopRegion, size_of) -> int:
    """The registers per thread of the ``Register`` containers accessed both in ``loop`` and outside it."""
    sdfg = loop.sdfg
    inside = {n.data for s in loop.states() for n in s.data_nodes()}
    outside = {n.data for s in _states_outside(sdfg, loop) for n in s.data_nodes()}
    total = 0
    for name in sorted(inside & outside):
        desc = sdfg.arrays[name]
        if desc.storage == dtypes.StorageType.Register:
            total += budgets.registers(desc, size_of(sdfg, name))
    return total


def _warp_symbol(sdfg: SDFG, entry: nodes.MapEntry, warp_symbols: dict[int, str]) -> str:
    """The symbol holding the warp index of the thread in ``sdfg``, added by a new start state the first time."""
    if id(sdfg) not in warp_symbols:
        dims = list(entry.map.gpu_block_size) + [1] * (3 - len(entry.map.gpu_block_size))
        index = f"dace::cuda::linear_thread_index<{', '.join(sym2cpp(d) for d in dims)}>() / {ws.WARP_THREADS}"
        _, names = helpers.add_symbol_state(sdfg, "warp_index", {WARP_SYMBOL: index})
        warp_symbols[id(sdfg)] = names[WARP_SYMBOL]
    return warp_symbols[id(sdfg)]


def _new_loop(loop: LoopRegion, label: str, body: ControlFlowRegion) -> LoopRegion:
    """A loop with the range of ``loop``, running ``body``. It is not marked and has no pipeline depth."""
    new = LoopRegion(
        label,
        condition_expr=copy.deepcopy(loop.loop_condition),
        loop_var=loop.loop_variable,
        initialize_expr=copy.deepcopy(loop.init_statement),
        update_expr=copy.deepcopy(loop.update_statement),
        sdfg=loop.sdfg,
        unroll=loop.unroll,
        unroll_factor=loop.unroll_factor,
    )
    new.add_node(body, is_start_block=True)
    return new


def _replace(loop: LoopRegion, block: ConditionalBlock) -> None:
    """Put ``block`` in place of ``loop`` in its parent region."""
    parent = loop.parent_graph
    was_start = parent.start_block is loop
    parent.add_node(block, ensure_unique_name=True)
    for edge in list(parent.in_edges(loop)):
        parent.add_edge(edge.src, block, edge.data)
    for edge in list(parent.out_edges(loop)):
        parent.add_edge(block, edge.dst, edge.data)
    parent.remove_node(loop)
    if was_start:
        parent.start_block = parent.node_id(block)


def lower_loop(loop: LoopRegion, warp_symbols: dict[int, str] | None = None) -> SpecializedLoop:
    """Split the marked ``loop`` into a producer and a consumer branch.

    Every check runs before anything changes.

    :param loop: A loop with ``is_warp_specialization`` set.
    :param warp_symbols: The warp index symbol per SDFG (by ``id``), shared between the loops of one SDFG.
    :raises WarpSpecializationError: If ``loop`` cannot be split.
    """
    warp_symbols = {} if warp_symbols is None else warp_symbols
    sdfg = loop.sdfg
    depth = loop.pipeline_depth

    # Structure, as validation checks it
    _raise(loop, ws.marked_loop_reason(loop))
    kstate, entry = ws.enclosing_kernel(sdfg)
    threads = ws.kernel_block_threads(entry)
    warpgroups = threads // ws.WARPGROUP_THREADS
    consumers, first_consumer = warpgroups - 1, 1

    # Candidate loop: loop control, allow list, staging and asynchrony
    _raise(loop, check_loop(loop))
    _raise(loop, body_reason(loop))
    # Only memory engine loads are staged: other copies run per thread in the consumers (body_reason)
    staged, rejected = find_staged_buffers(loop, sdfg)
    staged = [b for b in staged if all(_is_memory_engine_copy(c.copy_node) for c in b.copies)]
    staged_nodes = {c.copy_node for buffer in staged for c in buffer.copies}
    copies = [(s, n) for s in loop.states() for n in s.nodes() if _is_memory_engine_copy(n)]
    if not copies:
        _raise(loop, "its body has no memory engine load to stage")
    for state, node in copies:
        if node not in staged_nodes:
            out = next(e for e in state.out_edges(node) if not e.data.is_empty())
            name = state.memlet_path(out)[-1].dst.data
            _raise(loop, f"{node.label} cannot fill a staged buffer: {rejected.get(name, 'not a staged buffer')}")
    names = {buffer.name for buffer in staged}
    writers = [(c.state, c.copy_node) for buffer in staged for c in buffer.copies]
    _raise(loop, insert_async_waits.staged_slots_reason(sdfg, names, writers, slotted=False))

    # MMA groups and register budgets
    plan = plan_groups(loop, kstate, entry, consumers, first_consumer)
    consumer_estimate = budgets.estimate(list(loop.states()), plan.size)
    resolved = budgets.resolve(
        entry, threads, ws.WARPGROUP_THREADS, 0, consumer_estimate, _crossing_registers(loop, plan.size)
    )

    # Everything checked: lower
    plan.apply()
    entry.map.gpu_maxnreg = resolved.launch
    symbol = _warp_symbol(sdfg, entry, warp_symbols)

    var = loop.loop_variable
    index = normalized_index(
        symbolic.pystr_to_symbolic(var), get_init_assignment(loop), symbolic.simplify(get_loop_stride(loop))
    )
    slot = symbolic.symbol(sdfg.find_new_symbol(f"__ws_slot_{var}"))
    produce, consume = split_body(loop, staged)
    for buffer in staged:
        add_slot_dimension(sdfg, loop, buffer.name, depth, slot)
    # Tile n lives in slot n % D in both loops; the barriers let the producer run ahead
    slot_expr = symbolic.symstr(symbolic.CMod(index, depth))
    produce.replace_dict({slot.name: slot_expr})
    consume.replace_dict({slot.name: slot_expr})
    for region in (produce, consume):
        loop.remove_node(region)

    label = loop.label
    producer = _new_loop(loop, f"{label}_producer", produce)
    consumer = _new_loop(loop, f"{label}_consumer", consume)

    conditional = ConditionalBlock(f"{label}_warp_specialized", sdfg=sdfg)
    _replace(loop, conditional)
    branches = []
    for role, first, count, budget, body in (
        ("producer", 0, PRODUCER_WARPS, resolved.producer, producer),
        ("consumer", PRODUCER_WARPS, consumers * ws.WARPGROUP_WARPS, resolved.consumer, consumer),
    ):
        branch = ControlFlowRegion(f"{label}_{role}_warps", sdfg)
        branch.first_warp, branch.num_warps, branch.register_budget = first, count, budget
        branch.add_node(body, is_start_block=True)
        conditional.add_branch(ws.warp_condition(symbol, first, count), branch)
        budgets.add_switches(branch, budget, resolved.launch)
        branches.append(branch)
    plan.move_fills(branches[1], consumer)
    _rewrite_block_barriers(consume, first_consumer, consumers)
    sdfg.reset_cfg_list()

    return SpecializedLoop(
        label=label,
        depth=depth,
        conditional=conditional,
        producer_branch=branches[0],
        consumer_branch=branches[1],
        producer=producer,
        consumer=consumer,
        produce=produce,
        consume=consume,
        index=index,
        staged=staged,
        first_consumer_warpgroup=first_consumer,
        consumer_warpgroups=consumers,
    )
