# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Make memory engine (TMA) loads asynchronous by placing their waits as late as possible.

A ``MemoryEngineBulk`` load with ``asynchronous`` set (the default) only issues the copy once this pass ran. The copy
completes on an mbarrier, and a :class:`~dace.libraries.standard.nodes.memory_engine_wait.MemoryEngineWait` placed
by this pass waits for it. There are two modes:

**Token mode**, for every asynchronous load outside a multiple-buffered loop. Every thread arrives on the copy's
barrier and keeps the arrival token; the wait in the same state waits on that token right before the readers of the
shared buffer. Copies of the same state issue before any of their waits, so they are in flight together.

**Parity mode**, for the staged copies of loops lowered by ``LowerMultipleBuffering`` (its results must be in the
pipeline results, i.e. the two passes run in one :class:`~dace.transformation.pass_pipeline.Pipeline`). Every slot
of the ring of staged buffers gets an mbarrier ``full[slot]``, initialized before the prologue for one arrival per
copy of a stage and invalidated after the epilogue:

    init:      mbarrier_init(full[0..D-1], copies per stage); __syncthreads()
    prologue:  issue tile p -> slot p                          (leader thread arrives on full[p])
    main:      __syncthreads()                                 (slot reuse barrier of LowerMultipleBuffering)
               issue tile n+D-1 -> slot (n+D-1) % D
               wait full[n % D] for parity (n / D) & 1
               consume tile n
    epilogue:  wait full[n % D] for parity (n / D) & 1; consume tile n
    teardown:  __syncthreads(); mbarrier_inval(full[0..D-1])

Tile ``n`` is the ``n / D``-th use of slot ``n % D``, hence the parity. Re-initializing the barriers every time the
loop starts keeps the parities right when the loop runs more than once in a kernel.

**Warpgroup MMA.** An asynchronous ``MMA`` (``wgmma`` implementation) only issues its instructions, while an ``MMAWait``
completes it. In the consume regions of a lowered loop, an MMA reading staged buffers is waited for right before the
slot-reuse barrier of the next main loop iteration (which refills the slot it read) and after the epilogue, so it
overlaps with the rest of its iteration. This needs its accumulator to be used only by MMAs inside the loop. Any other
MMA passes its accumulator through a wait right after it, in its own state: MMAs of a state issue before any of their
waits, and nothing in a later state sees the MMA unfinished.

**Warp-specialized mode**, for the loops ``LowerWarpSpecialization`` split into a producer and consumers (its results
must be in the pipeline results). Every slot gets two mbarriers: ``full[slot]``, which the memory engine loads complete,
and ``empty[slot]``, on which each consumer warpgroup arrives once it is done with the slot. For tile ``n``:

    init:      mbarrier_init(full, copies per stage); mbarrier_init(empty, consumer warpgroups)  (all threads)
    producer:  wait empty[n % D] for parity (n / D + 1) & 1; issue tile n -> slot n % D
    consumers: wait full[n % D] for parity (n / D) & 1; consume tile n;
               wait for the MMAs (if any); warpgroup barrier; one thread per warpgroup arrives on empty[n % D]
    teardown:  __syncthreads(); mbarrier_inval(full, empty)                                    (all threads)

On the first use of a slot, the producer waits for the phase before the initial one, which a fresh barrier passes.
The MMAs of the consumers are waited for before their slot is released, and their accumulators after the loop.

A loop with an asynchronous memory engine load that does not qualify for parity mode (another staged copy is not async,
or a slot is not 128-byte aligned) warns and leaves its copies to token mode, which is correct but waits right after
the copy, since its readers are in another region. A loop without any such load (plain copies, or
``asynchronous=False``) stays synchronous without a warning.
"""

import copy
import warnings
from typing import Any

from dace import SDFG, InterstateEdge, Memlet, SDFGState, dtypes, properties, subsets, symbolic
from dace.codegen.targets.cpp import sym2cpp
from dace.libraries.standard.environments.memory_engine import MemoryEngine
from dace.libraries.standard.environments.warp_specialization import WarpSpecialization
from dace.libraries.standard.nodes.copy.common import (
    MEMORY_ENGINE_BARRIER_INPUT_NAME,
    MEMORY_ENGINE_BARRIER_OUTPUT_NAME,
    MEMORY_ENGINE_SHARED_ALIGNMENT,
    MEMORY_ENGINE_TOKEN_OUTPUT_NAME,
    OUTPUT_CONNECTOR_NAME,
    build_mbarrier_array_init_code,
    build_mbarrier_array_inval_code,
    memory_engine_bulk_reason,
    memory_engine_geometry,
    required_shared_alignment,
)
from dace.libraries.standard.nodes.copy.expansions.memory_engine_bulk import add_memory_engine_barrier
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.memory_engine_wait import BARRIER_INPUT_NAME, TOKEN_INPUT_NAME, MemoryEngineWait
from dace.libraries.standard.nodes.mma.common import (
    A_CONNECTOR,
    B_CONNECTOR,
    C_OUTPUT_CONNECTOR,
    FRAGMENT_INPUT_CONNECTOR,
    FRAGMENT_OUTPUT_CONNECTOR,
)
from dace.libraries.standard.nodes.mma.node import MMA
from dace.libraries.standard.nodes.mma.wait import MMAWait
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg import warp_specialization as ws
from dace.sdfg.state import ControlFlowRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.multiple_buffering.lower_multiple_buffering import LoweredLoop, LowerMultipleBuffering
from dace.transformation.passes.warp_specialization.report import SpecializedLoop


@properties.make_properties
@transformation.explicit_cf_compatible
class InsertAsyncWaits(ppl.Pass):
    """Place the waits of asynchronous ``MemoryEngineBulk`` loads, which makes them asynchronous.

    Run it on explicit copies (``InsertExplicitCopies``) whose implementation is already chosen
    (``InsertMemoryEngineBulkCopies``), before library nodes are expanded. To pipeline the staged copies of loops
    lowered by ``LowerMultipleBuffering``, run both in one pipeline, lowering first.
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
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, int] | None:
        """
        :param sdfg: The SDFG to transform, nested SDFGs included.
        :param pipeline_results: Results of earlier passes: ``LowerMultipleBuffering`` enables parity mode.
        :return: The number of copies made asynchronous per mode (``"parity"``, ``"token"``), or None if none.
        """
        lowered: list[LoweredLoop] = (pipeline_results or {}).get(LowerMultipleBuffering.__name__, [])
        specialized: list[SpecializedLoop] = (pipeline_results or {}).get("LowerWarpSpecialization", [])
        # Before token mode, which skips the copies whose barrier is wired here
        warp_specialized = sum(_insert_warp_specialized_waits(loop) for loop in specialized)
        parity = 0
        for loop in lowered:
            if not _has_async_candidate(loop):
                continue  # Nothing to make asynchronous: the copies stay synchronous, as requested or as they must
            reason = parity_mode_reason(loop)
            if reason is not None:
                warnings.warn(f"Copies of loop {loop.label} are not pipelined asynchronously: {reason}")
                continue
            parity += _insert_parity_waits(loop)

        token = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                candidates = [
                    n for n in state.nodes() if isinstance(n, CopyLibraryNode) and is_async_candidate(n, state)
                ]
                waits = [_insert_token_wait(nsdfg, state, node) for node in candidates]
                if waits:
                    _issue_before_waits(state, waits)
                token += len(waits)

        # Warpgroup MMAs: deferred to the slot reuse of a pipelined loop, or waited for in their own state
        mma_pipelined = sum(_insert_pipelined_mma_waits(loop) for loop in lowered)
        mma = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                candidates = [n for n in state.nodes() if isinstance(n, MMA) and is_async_mma_candidate(n, state)]
                waits = [_insert_local_mma_wait(state, node) for node in candidates]
                for wait, issuer in waits:
                    for other in candidates:
                        if other is not issuer and not _reaches(state, wait, other):
                            state.add_nedge(other, wait, Memlet())
                mma += len(waits)

        counts = (
            ("warp_specialized", warp_specialized),
            ("parity", parity),
            ("token", token),
            ("mma_pipelined", mma_pipelined),
            ("mma", mma),
        )
        result = {name: count for name, count in counts if count}
        return result or None


def is_async_candidate(node: CopyLibraryNode, state: SDFGState) -> bool:
    """Whether ``node`` is a ``MemoryEngineBulk`` load that should complete asynchronously and has no wait yet.

    :param node: The copy node.
    :param state: The state holding ``node``.
    """
    if node.implementation != "MemoryEngineBulk" or not node.asynchronous:
        return False
    if any(e.dst_conn == MEMORY_ENGINE_BARRIER_INPUT_NAME for e in state.in_edges(node)):
        return False  # Its wait is already placed
    geometry, reason = memory_engine_geometry(node, state)
    if reason is not None or not geometry.is_load:
        return False
    return memory_engine_bulk_reason(node, state) is None


def is_async_mma_candidate(node: MMA, state: SDFGState) -> bool:
    """Whether ``node`` is an asynchronous warpgroup MMA whose waits are not placed yet.

    :param node: The MMA node.
    :param state: The state holding ``node``.
    """
    if node.implementation not in (None, "wgmma") or not node.asynchronous or node.wait_placed:
        return False
    out = next((e for e in state.out_edges(node) if e.src_conn == C_OUTPUT_CONNECTOR), None)
    return out is not None and isinstance(out.dst, nodes.AccessNode)


def _insert_local_mma_wait(state: SDFGState, node: MMA) -> tuple[MMAWait, MMA]:
    """Pass the accumulator fragment of ``node`` through an ``MMAWait`` right after it, which orders every reader of
    the fragment after the wait. Being in the same state, the wait also completes before anything in a later state
    overwrites the shared operands.

    :return: The wait and ``node``.
    """
    out = next(e for e in state.out_edges(node) if e.src_conn == C_OUTPUT_CONNECTOR)
    issued = state.add_access(out.dst.data)
    wait = MMAWait(f"{node.label}_wait", fragment=True)
    state.add_node(wait)
    state.remove_edge(out)
    state.add_edge(node, C_OUTPUT_CONNECTOR, issued, None, copy.deepcopy(out.data))
    state.add_edge(issued, None, wait, FRAGMENT_INPUT_CONNECTOR, copy.deepcopy(out.data))
    state.add_edge(wait, FRAGMENT_OUTPUT_CONNECTOR, out.dst, out.dst_conn, copy.deepcopy(out.data))
    node.wait_placed = True
    return wait, node


def _states(region: ControlFlowRegion) -> list[SDFGState]:
    """The states of ``region``, also inside its nested control flow regions (not inside nested SDFGs)."""
    return [b for b in region.all_control_flow_blocks(recursive=True) if isinstance(b, SDFGState)]


def _pipelined_mmas(loop: LoweredLoop) -> list[MMA] | None:
    """The asynchronous MMAs of the consume regions of ``loop`` that read its staged buffers, if their waits can be
    deferred to the slot reuse of the next iteration: their accumulators are only used by MMAs inside the loop.
    None if any such MMA has other users in the loop."""
    staged = {buffer.name for buffer in loop.staged}
    mmas, accumulators = [], set()
    for region, _ in loop.consume_regions:
        for state in _states(region):
            for node in state.nodes():
                if not isinstance(node, MMA) or not is_async_mma_candidate(node, state):
                    continue
                operands = {e.data.data for e in state.in_edges(node) if e.dst_conn in (A_CONNECTOR, B_CONNECTOR)}
                if operands & staged:
                    mmas.append(node)
                    accumulators.add(
                        next(e for e in state.out_edges(node) if e.src_conn == C_OUTPUT_CONNECTOR).data.data
                    )
    if not mmas:
        return []
    for block in (loop.main, loop.epilogue):
        for state in _states(block):
            for an in state.data_nodes():
                if an.data not in accumulators:
                    continue
                users = [e.dst for e in state.out_edges(an)] + [e.src for e in state.in_edges(an)]
                if any(not isinstance(user, MMA) for user in users):
                    return None
    return mmas


def _insert_pipelined_mma_waits(loop: LoweredLoop) -> int:
    """Defer the waits of the MMAs consuming the staged buffers of ``loop`` to where their slot is reused: before the
    slot-reuse barrier at the start of the next main loop iteration (which refills the slot the previous iteration's
    MMA read), and after the epilogue, where the accumulators are read.

    :return: The number of MMAs pipelined.
    """
    mmas = _pipelined_mmas(loop)
    if not mmas or loop.war_barrier is None:
        return 0
    state = loop.war_barrier
    wait = MMAWait(f"{loop.label}_mma_slot_wait")
    state.add_node(wait)
    for barrier in [n for n in state.nodes() if isinstance(n, Sync)]:
        state.add_nedge(wait, barrier, Memlet())

    sdfg = loop.main.sdfg
    parent = loop.epilogue.parent_graph
    after = parent.add_state_after(loop.epilogue, f"{loop.label}_mma_wait")
    accumulators = sorted(
        {
            next(e for e in st.out_edges(n) if e.src_conn == C_OUTPUT_CONNECTOR).data.data
            for region, _ in loop.consume_regions
            for st in _states(region)
            for n in st.nodes()
            if n in mmas
        }
    )
    for name in accumulators:
        memlet = Memlet.from_array(name, sdfg.arrays[name])
        wait = MMAWait(f"{loop.label}_{name}_wait", fragment=True)
        after.add_node(wait)
        after.add_edge(after.add_access(name), None, wait, FRAGMENT_INPUT_CONNECTOR, memlet)
        after.add_edge(wait, FRAGMENT_OUTPUT_CONNECTOR, after.add_access(name), None, copy.deepcopy(memlet))
    for node in mmas:
        node.wait_placed = True
    return len(mmas)


def _staged_writers(region: ControlFlowRegion, staged: set[str]) -> list[tuple[SDFGState, nodes.Node]]:
    """The node writing each staged buffer in ``region``, with its state."""
    writers = []
    for state in region.all_control_flow_blocks():
        if not isinstance(state, SDFGState):
            continue
        for node in state.data_nodes():
            if node.data in staged:
                writers.extend((state, edge.src) for edge in state.in_edges(node) if not edge.data.is_empty())
    return writers


def _has_async_candidate(loop: LoweredLoop) -> bool:
    """Whether any staged copy of ``loop`` is an asynchronous memory engine load."""
    staged = {buffer.name for buffer in loop.staged}
    return any(
        isinstance(writer, CopyLibraryNode) and is_async_candidate(writer, state)
        for region, _ in loop.produce_regions
        for state, writer in _staged_writers(region, staged)
    )


def parity_mode_reason(loop: LoweredLoop) -> str | None:
    """Why the staged copies of ``loop`` cannot be pipelined in parity mode, or None if they can.

    :param loop: A loop lowered by ``LowerMultipleBuffering``.
    """
    staged = {buffer.name for buffer in loop.staged}
    writers = [w for region, _ in loop.produce_regions for w in _staged_writers(region, staged)]
    return staged_slots_reason(loop.main.sdfg, staged, writers)


def staged_slots_reason(
    sdfg: SDFG, staged: set[str], writers: list[tuple[SDFGState, nodes.Node]], slotted: bool = True
) -> str | None:
    """Why the staged buffers ``staged`` cannot be filled by asynchronous memory engine loads completing on per-slot
    barriers, or None: every writer must be such a load, and every slot aligned for the swizzle it is written with.

    :param sdfg: The SDFG holding the buffers.
    :param staged: The names of the staged buffers.
    :param writers: The nodes writing the buffers, with their states.
    :param slotted: Whether the buffers already have their leading slot dimension. If not, a slot is the whole buffer.
    """
    for name in sorted(staged):
        desc = sdfg.arrays[name]
        slot_elements = desc.strides[0] if slotted else desc.total_size
        slot_bytes = slot_elements * desc.dtype.bytes
        alignment = _slot_alignment(writers, name)
        if symbolic.issymbolic(slot_bytes, sdfg.constants) or int(slot_bytes) % alignment:
            return f"a slot of {name} is {slot_bytes} bytes, not a multiple of {alignment}"
    for state, writer in writers:
        if not isinstance(writer, CopyLibraryNode) or not is_async_candidate(writer, state):
            return f"{writer} in {state} is not an asynchronous memory engine load"
    return None


def _slot_alignment(writers: list[tuple[SDFGState, nodes.Node]], name: str) -> int:
    """The byte alignment every slot of the staged buffer ``name`` needs: that of the most demanding swizzle any
    memory engine copy among ``writers`` writes it with."""
    alignment = MEMORY_ENGINE_SHARED_ALIGNMENT
    for state, writer in writers:
        if isinstance(writer, CopyLibraryNode) and any(
            e.data.data == name for e in state.out_edges(writer) if not e.data.is_empty()
        ):
            alignment = max(alignment, required_shared_alignment(writer.swizzle))
    return alignment


def _subset(index) -> subsets.Range:
    return subsets.Range([(index, index, 1)])


def _insert_parity_waits(loop: LoweredLoop) -> int:
    """Pipeline the staged copies of ``loop`` on a ring of mbarriers, one per slot.

    :return: The number of copies made asynchronous.
    """
    sdfg = loop.main.sdfg
    depth = loop.depth
    staged = {buffer.name for buffer in loop.staged}
    bar, bar_desc = sdfg.add_array(
        f"{loop.label}_full_bar",
        [depth],
        dtypes.uint64,
        storage=dtypes.StorageType.GPU_Shared(dynamic=False),
        transient=True,
        find_new_name=True,
    )

    count = 0
    per_stage = None
    for region, slot in loop.produce_regions:
        copies = _staged_writers(region, staged)
        per_stage = len(copies)
        for state, copy_node in copies:
            copy_node.sync = False
            copy_node.add_in_connector(MEMORY_ENGINE_BARRIER_INPUT_NAME, dtypes.pointer(dtypes.uint64))
            state.add_edge(
                state.add_access(bar),
                None,
                copy_node,
                MEMORY_ENGINE_BARRIER_INPUT_NAME,
                Memlet(data=bar, subset=_subset(slot)),
            )
            count += 1

    for region, index in loop.consume_regions:
        # Wait in the first state of the region, ordered before its reads of the staged buffers: a read that follows a
        # write in the same state needs no further block barrier (the legacy CUDA code generator would add one before a
        # state that reads shared memory it does not write)
        state = region.start_block
        if not isinstance(state, SDFGState):
            state = region.add_state_before(state, f"{region.label}_wait", is_start_block=True)
        reads = [node for node in state.data_nodes() if node.data in staged and state.in_degree(node) == 0]
        wait = MemoryEngineWait(f"{region.label}_wait", parity=symbolic.CMod(symbolic.int_floor(index, depth), 2))
        state.add_node(wait)
        state.add_edge(
            state.add_access(bar),
            None,
            wait,
            BARRIER_INPUT_NAME,
            Memlet(data=bar, subset=_subset(symbolic.CMod(index, depth))),
        )
        for node in reads:
            state.add_nedge(wait, node, Memlet())

    parent = loop.prologue.parent_graph
    init = parent.add_state_before(
        loop.prologue, f"{loop.label}_barrier_init", is_start_block=parent.start_block is loop.prologue
    )
    tasklet = init.add_tasklet(
        f"{loop.label}_barrier_init",
        {},
        {MEMORY_ENGINE_BARRIER_OUTPUT_NAME: dtypes.pointer(dtypes.uint64)},
        build_mbarrier_array_init_code(depth, per_stage),
        language=dtypes.Language.CPP,
        side_effects=True,
    )
    tasklet.environments = {MemoryEngine.full_class_path()}
    init.add_edge(
        tasklet, MEMORY_ENGINE_BARRIER_OUTPUT_NAME, init.add_access(bar), None, Memlet.from_array(bar, bar_desc)
    )

    teardown = parent.add_state_after(loop.epilogue, f"{loop.label}_barrier_teardown")
    barrier = Sync(f"{loop.label}_barrier_teardown", scope=SyncScope.BLOCK)
    teardown.add_node(barrier)
    tasklet = teardown.add_tasklet(
        f"{loop.label}_barrier_inval",
        {},
        {MEMORY_ENGINE_BARRIER_OUTPUT_NAME: dtypes.pointer(dtypes.uint64)},
        build_mbarrier_array_inval_code(depth),
        language=dtypes.Language.CPP,
        side_effects=True,
    )
    tasklet.environments = {MemoryEngine.full_class_path()}
    teardown.add_nedge(barrier, tasklet, Memlet())
    teardown.add_edge(
        tasklet, MEMORY_ENGINE_BARRIER_OUTPUT_NAME, teardown.add_access(bar), None, Memlet.from_array(bar, bar_desc)
    )
    return count


def _barrier_tasklet(state: SDFGState, label: str, code: str, bar: str, environments: list) -> nodes.Tasklet:
    """A tasklet running ``code`` on the whole mbarrier array ``bar``, through the connector memory engine writes use
    (so that ``DefaultSharedMemorySync`` places no barrier for it)."""
    sdfg = state.sdfg
    tasklet = state.add_tasklet(
        label,
        {},
        {MEMORY_ENGINE_BARRIER_OUTPUT_NAME: dtypes.pointer(dtypes.uint64)},
        code,
        language=dtypes.Language.CPP,
        side_effects=True,
    )
    tasklet.environments = {env.full_class_path() for env in environments}
    state.add_edge(
        tasklet,
        MEMORY_ENGINE_BARRIER_OUTPUT_NAME,
        state.add_access(bar),
        None,
        Memlet.from_array(bar, sdfg.arrays[bar]),
    )
    return tasklet


def _mma_accumulators(region: ControlFlowRegion) -> list[str]:
    """The accumulators of the MMAs in ``region``."""
    found = set()
    for state in _states(region):
        for node in state.nodes():
            if isinstance(node, MMA):
                found.add(next(e for e in state.out_edges(node) if e.src_conn == C_OUTPUT_CONNECTOR).data.data)
    return sorted(found)


def _insert_warp_specialized_waits(loop: SpecializedLoop) -> int:
    """Hand the slots of the staged buffers of ``loop`` over between its producer and consumers through ``full`` and
    ``empty`` mbarriers.

    :return: The number of copies made asynchronous.
    """
    sdfg = loop.conditional.sdfg
    depth, index = loop.depth, loop.index
    staged = {buffer.name for buffer in loop.staged}
    slot = symbolic.CMod(index, depth)
    bars = {}
    for kind in ("full", "empty"):
        bars[kind], _ = sdfg.add_array(
            f"{loop.label}_{kind}_bar",
            [depth],
            dtypes.uint64,
            storage=dtypes.StorageType.GPU_Shared(dynamic=False),
            transient=True,
            find_new_name=True,
        )

    # Producer: wait until the consumers released the slot, then fill it
    copies = _staged_writers(loop.produce, staged)
    state = loop.produce.start_block
    if not isinstance(state, SDFGState) or any(s is not state for s, _ in copies):
        raise ValueError(f"The staged copies of {loop.label} must be in the first state of its producer")
    release_wait = MemoryEngineWait(
        f"{loop.label}_empty_wait", parity=symbolic.CMod(symbolic.int_floor(index, depth) + 1, 2)
    )
    state.add_node(release_wait)
    state.add_edge(
        state.add_access(bars["empty"]),
        None,
        release_wait,
        BARRIER_INPUT_NAME,
        Memlet(data=bars["empty"], subset=_subset(slot)),
    )
    for _, copy_node in copies:
        copy_node.sync = False
        copy_node.add_in_connector(MEMORY_ENGINE_BARRIER_INPUT_NAME, dtypes.pointer(dtypes.uint64))
        state.add_edge(
            state.add_access(bars["full"]),
            None,
            copy_node,
            MEMORY_ENGINE_BARRIER_INPUT_NAME,
            Memlet(data=bars["full"], subset=_subset(slot)),
        )
        state.add_nedge(release_wait, copy_node, Memlet())

    # Consumers: wait until the slot is full before anything of the body runs (it may read the slot anywhere, also
    # in later states, maps or nested SDFGs), and release it once they are done with it
    state = loop.consume.add_state_before(loop.consume.start_block, f"{loop.consume.label}_wait", is_start_block=True)
    full_wait = MemoryEngineWait(f"{loop.label}_full_wait", parity=symbolic.CMod(symbolic.int_floor(index, depth), 2))
    state.add_node(full_wait)
    state.add_edge(
        state.add_access(bars["full"]),
        None,
        full_wait,
        BARRIER_INPUT_NAME,
        Memlet(data=bars["full"], subset=_subset(slot)),
    )

    sinks = [b for b in loop.consume.nodes() if loop.consume.out_degree(b) == 0]
    release = loop.consume.add_state(f"{loop.label}_release")
    for sink in sinks:
        loop.consume.add_edge(sink, release, InterstateEdge())
    barrier = Sync(
        f"{loop.label}_release_barrier",
        scope=SyncScope.WARPGROUP,
        first_warpgroup=loop.first_consumer_warpgroup,
        warpgroups=loop.consumer_warpgroups,
    )
    release.add_node(barrier)
    mmas = [node for node, _ in ws.region_nodes(loop.consume) if isinstance(node, MMA)]
    if mmas:
        # Asynchronous MMAs may still read the slot
        mma_wait = MMAWait(f"{loop.label}_mma_slot_wait")
        release.add_node(mma_wait)
        release.add_nedge(mma_wait, barrier, Memlet())
    arrive = _barrier_tasklet(
        release,
        f"{loop.label}_release",
        "if (dace::cuda::warp_specialization::warpgroup_thread() == 0) "
        f"dace::cuda::mbarrier_arrive({MEMORY_ENGINE_BARRIER_OUTPUT_NAME} + ({sym2cpp(slot)}));",
        bars["empty"],
        [MemoryEngine, WarpSpecialization],
    )
    release.add_nedge(barrier, arrive, Memlet())
    for node in mmas:
        node.wait_placed = True

    # The accumulators are read after the loop: complete the MMAs into them (in the consumer branch)
    accumulators = _mma_accumulators(loop.consume)
    if accumulators:
        after = loop.consumer_branch.add_state_after(loop.consumer, f"{loop.label}_mma_wait")
        for name in accumulators:
            memlet = Memlet.from_array(name, sdfg.arrays[name])
            wait = MMAWait(f"{loop.label}_{name}_wait", fragment=True)
            after.add_node(wait)
            after.add_edge(after.add_access(name), None, wait, FRAGMENT_INPUT_CONNECTOR, memlet)
            after.add_edge(wait, FRAGMENT_OUTPUT_CONNECTOR, after.add_access(name), None, copy.deepcopy(memlet))

    # All threads initialize the barriers before the region and invalidate them after it
    parent = loop.conditional.parent_graph
    init = parent.add_state_before(
        loop.conditional, f"{loop.label}_barrier_init", is_start_block=parent.start_block is loop.conditional
    )
    full_init = _barrier_tasklet(
        init,
        f"{loop.label}_full_init",
        build_mbarrier_array_init_code(depth, len(copies)),
        bars["full"],
        [MemoryEngine],
    )
    empty_init = _barrier_tasklet(
        init,
        f"{loop.label}_empty_init",
        build_mbarrier_array_init_code(depth, loop.consumer_warpgroups),
        bars["empty"],
        [MemoryEngine],
    )
    init.add_nedge(full_init, empty_init, Memlet())

    teardown = parent.add_state_after(loop.conditional, f"{loop.label}_barrier_teardown")
    barrier = Sync(f"{loop.label}_barrier_teardown", scope=SyncScope.BLOCK)
    teardown.add_node(barrier)
    for kind in ("full", "empty"):
        inval = _barrier_tasklet(
            teardown, f"{loop.label}_{kind}_inval", build_mbarrier_array_inval_code(depth), bars[kind], [MemoryEngine]
        )
        teardown.add_nedge(barrier, inval, Memlet())
    return len(copies)


def _insert_token_wait(sdfg: SDFG, state: SDFGState, copy_node: CopyLibraryNode) -> MemoryEngineWait:
    """Give ``copy_node`` a barrier and a token, and wait on them right before the readers of its shared buffer.

    The leading block barrier of the copy (``sync``) stays: it keeps the copy from overwriting the buffer while other
    threads still read its previous contents.

    :return: The new wait.
    """
    add_memory_engine_barrier(sdfg, state, copy_node)
    token, _ = sdfg.add_scalar(
        "tma_token", dtypes.uint64, storage=dtypes.StorageType.Register, transient=True, find_new_name=True
    )
    copy_node.add_out_connector(MEMORY_ENGINE_TOKEN_OUTPUT_NAME, dtypes.uint64)
    token_node = state.add_access(token)
    state.add_edge(copy_node, MEMORY_ENGINE_TOKEN_OUTPUT_NAME, token_node, None, Memlet(f"{token}[0]"))

    wait = MemoryEngineWait(f"{copy_node.label}_wait")
    state.add_node(wait)
    state.add_edge(token_node, None, wait, TOKEN_INPUT_NAME, Memlet(f"{token}[0]"))
    (bar_edge,) = [e for e in state.in_edges(copy_node) if e.dst_conn == MEMORY_ENGINE_BARRIER_INPUT_NAME]
    state.add_edge(bar_edge.src, bar_edge.src_conn, wait, BARRIER_INPUT_NAME, Memlet.from_memlet(bar_edge.data))

    (out_edge,) = [e for e in state.out_edges(copy_node) if e.src_conn == OUTPUT_CONNECTOR_NAME]
    shared = state.memlet_path(out_edge)[-1].dst
    for reader in {e.dst for e in state.out_edges(shared)}:
        state.add_nedge(wait, reader, Memlet())
    return wait


def _issue_before_waits(state: SDFGState, waits: list[MemoryEngineWait]) -> None:
    """Order every asynchronous copy of ``state`` before the waits it does not depend on, so that the copies of a
    state are in flight together instead of each one being waited for before the next one issues."""
    copies = {wait: _copy_of(state, wait) for wait in waits}
    for wait in waits:
        for copy_node in copies.values():
            if copy_node is copies[wait] or state.edges_between(copy_node, wait):
                continue
            if _reaches(state, wait, copy_node):
                continue  # The copy depends on what the wait guards, so it must come after
            state.add_nedge(copy_node, wait, Memlet())


def _copy_of(state: SDFGState, wait: MemoryEngineWait) -> CopyLibraryNode:
    """The copy whose token ``wait`` waits on."""
    (token_edge,) = [e for e in state.in_edges(wait) if e.dst_conn == TOKEN_INPUT_NAME]
    (copy_edge,) = state.in_edges(token_edge.src)
    return copy_edge.src


def _reaches(state: SDFGState, src: nodes.Node, dst: nodes.Node) -> bool:
    """Whether a path leads from ``src`` to ``dst`` in ``state``."""
    seen, stack = {src}, [src]
    while stack:
        node = stack.pop()
        if node is dst:
            return True
        for succ in state.successors(node):
            if succ not in seen:
                seen.add(succ)
                stack.append(succ)
    return False
