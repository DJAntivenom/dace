# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``LowerWarpSpecialization``: splitting marked loops, MMA groups and fragments, register budgets, the
warp-specialized mode of ``InsertAsyncWaits`` and the validation of lowered regions. No GPU is needed."""

import warnings

import pytest

import dace
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.libraries.standard.nodes.memory_engine_wait import MemoryEngineWait
from dace.libraries.standard.nodes.mma import MMA, MMAFragmentCopy, MMAWait
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import warp_specialization as ws
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.configure_mma_operands import ConfigureMMAOperands
from dace.transformation.passes.insert_async_waits import InsertAsyncWaits
from dace.transformation.passes.warp_specialization import (
    LowerWarpSpecialization,
    SpecializedLoop,
    WarpSpecializationError,
    budgets,
)
from tests.library.mma.mma_node_test import hopper, mma_gemm_sdfg


def _gemm(**kwargs) -> dace.SDFG:
    """The marked GEMM of 128 x 256 tiles with one producer and two consumer warpgroups (384 threads)."""
    args = dict(depth=2, bm=128, bn=256, warpgroups=3, warp_specialize=True)
    args.update(kwargs)
    return mma_gemm_sdfg(**args)


def _inner(sdfg: dace.SDFG) -> dace.SDFG:
    (nsdfg,) = [n for n in sdfg.start_state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    return nsdfg.sdfg


def _kernel(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    (entry,) = [n for n in sdfg.start_state.nodes() if isinstance(n, dace.nodes.MapEntry)]
    return entry


def _loop(sdfg: dace.SDFG) -> LoopRegion:
    (loop,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    return loop


def _lower(sdfg: dace.SDFG, waits: bool = False) -> tuple[SpecializedLoop, dict]:
    passes = [ConfigureMMAOperands(), LowerWarpSpecialization()] + ([InsertAsyncWaits()] if waits else [])
    results = ppl.Pipeline(passes).apply_pass(sdfg, {})
    (loop,) = results["LowerWarpSpecialization"]
    return loop, results


def _nodes(region, kind) -> list:
    return [n for s in region.states() for n in s.nodes() if isinstance(n, kind)]


def test_split_structure():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        sdfg.validate()
    inner = _inner(sdfg)
    assert inner.start_block.label == "warp_index"
    assert isinstance(loop.conditional, ConditionalBlock) and ws.is_warp_specialized(loop.conditional)
    (producer_cond, producer), (consumer_cond, consumer) = loop.conditional.branches
    assert producer.warp_range == (0, 4) and consumer.warp_range == (4, 8)
    assert producer_cond.as_string == "((0 <= __dace_warp) and (__dace_warp < 4))"
    assert consumer_cond.as_string == "((4 <= __dace_warp) and (__dace_warp < 12))"

    # Each branch loops over the whole range; the labels differ, and the loops are no longer marked
    assert loop.producer.label == "ktiles_producer" and loop.consumer.label == "ktiles_consumer"
    for new in (loop.producer, loop.consumer):
        assert not new.is_warp_specialization and new.pipeline_depth == 0
        assert new.loop_condition.as_string == "(kk < K)"
    assert not any(isinstance(r, LoopRegion) and r.is_warp_specialization for r in inner.all_control_flow_regions())

    # The producer holds the copies, the consumers the MMA, and both use slot n % D
    assert len(_nodes(loop.produce, dace.libraries.standard.nodes.copy.node.CopyLibraryNode)) == 2
    assert not _nodes(loop.produce, MMA)
    assert len(_nodes(loop.consume, MMA)) == 1
    assert inner.arrays["a_tile"].shape == (2, 128, 64)
    slots = {
        str(e.data.subset[0][0])
        for region in (loop.produce, loop.consume)
        for s in region.states()
        for e in s.edges()
        if e.data.data in ("a_tile", "b_tile")
    }
    assert slots == {"CMod(int_floor(kk, 64), 2)"}


def test_register_budgets():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
    assert _kernel(sdfg).map.gpu_maxnreg == 168
    assert loop.producer_branch.register_budget == 40
    assert loop.consumer_branch.register_budget == 232
    code = {
        b.label: [t.code.as_string for t in _nodes(b, dace.nodes.Tasklet)]
        for b in (loop.producer_branch, loop.consumer_branch)
    }
    assert code["ktiles_producer_warps"] == [
        "dace::cuda::warp_specialization::setmaxnreg_dec<40>();",
        "dace::cuda::warp_specialization::setmaxnreg_inc<168>();",
    ]
    assert code["ktiles_consumer_warps"] == [
        "dace::cuda::warp_specialization::setmaxnreg_inc<232>();",
        "dace::cuda::warp_specialization::setmaxnreg_dec<168>();",
    ]


@pytest.mark.parametrize("threads,launch,consumer", [(256, 256, 256), (384, 168, 232), (512, 128, 152)])
def test_budget_allocation(threads: int, launch: int, consumer: int):
    entry = dace.nodes.MapEntry(dace.nodes.Map("k", ["i"], dace.subsets.Range([(0, 0, 1)])))
    resolved = budgets.resolve(entry, threads, 128, 0, 0, 0)
    assert (resolved.launch, resolved.producer, resolved.consumer) == (launch, 40, consumer)


def test_budget_errors():
    entry = dace.nodes.MapEntry(dace.nodes.Map("k", ["i"], dace.subsets.Range([(0, 0, 1)])))
    with pytest.raises(WarpSpecializationError, match="crossing the region"):
        budgets.resolve(entry, 384, 128, 0, 0, 192)
    with pytest.raises(WarpSpecializationError, match="consumers need at least 240"):
        budgets.resolve(entry, 384, 128, 0, 240, 0)
    entry.map.gpu_maxnreg = 172
    with pytest.raises(WarpSpecializationError, match="multiple of 8"):
        budgets.resolve(entry, 384, 128, 0, 0, 0)
    entry.map.gpu_maxnreg = 176
    with pytest.raises(WarpSpecializationError, match="exceeds the 65536 registers"):
        budgets.resolve(entry, 384, 128, 0, 0, 0)


def test_accumulator_must_fit_launch_count():
    """A 256 x 256 tile takes 256 accumulator registers per consumer thread, more than the 168 of the launch."""
    sdfg = _gemm(bm=256, bn=256)
    with hopper(), pytest.raises(WarpSpecializationError, match="256 registers per thread"):
        _lower(sdfg)


def test_mma_group_gets_the_consumer_warpgroups():
    sdfg = _gemm()
    with hopper():
        _lower(sdfg)
    group = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (MMA, MMAFragmentCopy))]
    assert len(group) == 2  # The MMA in the loop and the store after it
    assert all(n.warpgroups == 2 and n.first_warpgroup == 1 for n in group)
    assert _inner(sdfg).arrays["acc"].shape == (128,)


def test_constant_fill_moves_into_the_consumers():
    """Zeroed by all threads before the region, the accumulator would cross the producer's budget and spill."""
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        sdfg.validate()
    assert not [n for n in _inner(sdfg).start_state.nodes() if isinstance(n, FillLibraryNode)]
    (init,) = [s for s in loop.consumer_branch.states() if s.label == "ktiles_consumer_warps_fragment_init"]
    assert [n for n in init.nodes() if isinstance(n, FillLibraryNode)]
    labels = [b.label for b in loop.consumer_branch.bfs_nodes(loop.consumer_branch.start_block)]
    assert labels.index("ktiles_consumer_warps_registers") < labels.index(init.label) < labels.index("ktiles_consumer")


def test_fill_read_by_other_code_stays_and_warns():
    """A tasklet reading the accumulator after the region runs on every thread, so the fill must stay."""
    sdfg = _gemm()
    inner = _inner(sdfg)
    store = next(s for s in inner.states() if s.label == "store")
    inner.add_array("probe", [1], dace.float32, dace.StorageType.Register, transient=True)
    tasklet = store.add_tasklet("peek", {"a"}, {"p"}, "p = a")
    store.add_edge(store.add_read("acc"), None, tasklet, "a", dace.Memlet("acc[0]"))
    store.add_edge(tasklet, "p", store.add_write("probe"), None, dace.Memlet("probe[0]"))
    with hopper(), pytest.warns(UserWarning, match="writes fragment acc outside the warp-specialized loop"):
        _lower(sdfg)
    init = next(s for s in inner.states() if s.label == "init")
    assert any(isinstance(n, FillLibraryNode) for n in init.nodes())


def _resize_acc(sdfg: dace.SDFG, elements: int) -> None:
    """Size the accumulator of ``sdfg`` (and every memlet covering it) for ``elements``."""
    inner = _inner(sdfg)
    inner.arrays["acc"].set_shape((elements,), strides=(1,), total_size=elements, offset=(0,))
    for state in inner.states():
        for edge in state.edges():
            if edge.data.data == "acc":
                edge.data.subset = dace.subsets.Range([(0, elements - 1, 1)])


def test_fragments_are_resized_with_their_fill():
    """Sized for another count (64 elements), the accumulator of a 128 x 256 tile needs 128 for 2 consumers."""
    sdfg = _gemm()
    _resize_acc(sdfg, 64)
    with hopper(), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="Using sets for connectors")
        _lower(sdfg)
    inner = _inner(sdfg)
    assert inner.arrays["acc"].shape == (128,)
    sizes = {e.data.subset.num_elements_exact() for s in inner.states() for e in s.edges() if e.data.data == "acc"}
    assert sizes == {128}


def _replace_fill(sdfg: dace.SDFG, code: str, memlet: str) -> None:
    """Replace the fill of the accumulator with a C++ tasklet writing ``memlet``."""
    init = _inner(sdfg).start_state
    (fill,) = [n for n in init.nodes() if isinstance(n, FillLibraryNode)]
    (edge,) = init.out_edges(fill)
    init.remove_node(fill)
    tasklet = init.add_tasklet("zero", {}, {"z": dace.pointer(dace.float32)}, code, language=dace.Language.CPP)
    init.add_edge(tasklet, "z", edge.dst, None, dace.Memlet(memlet))


def test_resizing_code_that_receives_a_fragment_warns():
    sdfg = _gemm()
    _resize_acc(sdfg, 64)
    _replace_fill(sdfg, "for (int i = 0; i < 64; ++i) z[i] = 0.0f;", "acc[0:64]")
    with hopper(), pytest.warns(UserWarning, match="resizes from 64 to 128 elements"):
        _lower(sdfg)


def test_a_partial_access_cannot_be_resized():
    sdfg = _gemm()
    _resize_acc(sdfg, 64)
    _replace_fill(sdfg, "z[0] = 0.0f;", "acc[0]")
    with hopper(), pytest.raises(WarpSpecializationError, match="not the whole fragment"):
        _lower(sdfg)


def test_user_count_must_cover_the_group():
    sdfg = _gemm()
    (mma,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, MMA)]
    mma.warpgroups = 2
    with hopper(), pytest.raises(WarpSpecializationError, match="not on store_acc"):
        _lower(sdfg)


def test_user_count_must_match_the_consumers():
    sdfg = _gemm()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, (MMA, MMAFragmentCopy)):
            node.warpgroups = 1
    with hopper(), pytest.raises(WarpSpecializationError, match="number of consumer warpgroups \\(2\\)"):
        _lower(sdfg)


def test_user_count_is_kept():
    sdfg = _gemm()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, (MMA, MMAFragmentCopy)):
            node.warpgroups = 2
    with hopper():
        _lower(sdfg)
        sdfg.validate()


def test_tasklets_run_in_the_consumers():
    sdfg = _gemm()
    (body,) = _loop(sdfg).nodes()
    body.add_tasklet("extra", {}, {}, "", language=dace.Language.CPP)
    with hopper(), warnings.catch_warnings():
        warnings.simplefilter("error")
        loop, _ = _lower(sdfg)
    assert [n.label for n in _nodes(loop.consume, dace.nodes.Tasklet)] == ["extra"]
    assert not _nodes(loop.produce, dace.nodes.Tasklet)


def test_block_wide_tasklet_code_warns():
    sdfg = _gemm()
    (body,) = _loop(sdfg).nodes()
    body.add_tasklet("extra", {}, {}, "if (threadIdx.x == 0) {}", language=dace.Language.CPP)
    with hopper(), pytest.warns(UserWarning, match="extra in warp-specialized loop .* block-wide"):
        _lower(sdfg)


def test_library_nodes_outside_the_allow_list_are_rejected():
    sdfg = _gemm()
    (body,) = _loop(sdfg).nodes()
    body.add_node(dace.libraries.standard.Reduce("extra_reduce", "lambda a, b: a + b"))
    with hopper(), pytest.raises(WarpSpecializationError, match="extra_reduce \\(Reduce\\) is not supported"):
        _lower(sdfg)


def test_block_barriers_become_consumer_barriers():
    sdfg = _gemm()
    (body,) = _loop(sdfg).nodes()
    body.add_node(Sync("user_barrier", scope=SyncScope.BLOCK))
    with hopper():
        loop, _ = _lower(sdfg)
        sdfg.validate()
    (barrier,) = [n for n in _nodes(loop.consume, Sync) if n.label == "user_barrier"]
    assert barrier.scope == SyncScope.WARPGROUP_RANGE
    assert (barrier.first_warpgroup, barrier.warpgroups) == (1, 2)


def test_synchronous_copies_are_rejected():
    sdfg = _gemm()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.libraries.standard.nodes.copy.node.CopyLibraryNode):
            node.asynchronous = False
    with hopper(), pytest.raises(WarpSpecializationError, match="not an asynchronous memory engine load"):
        _lower(sdfg)


def test_legacy_backend_is_rejected():
    sdfg = _gemm()
    with hopper("legacy"), pytest.raises(WarpSpecializationError, match="only the experimental CUDA backend"):
        _lower(sdfg)


def test_architecture_is_checked():
    sdfg = _gemm()
    with hopper(), dace.config.set_temporary("compiler", "cuda", "cuda_arch", value="90"):
        with pytest.raises(WarpSpecializationError, match="cuda_arch to be 90a"):
            ppl.Pipeline([LowerWarpSpecialization()]).apply_pass(sdfg, {})


def test_handover_barriers():
    sdfg = _gemm()
    with hopper():
        loop, results = _lower(sdfg, waits=True)
        sdfg.validate()
    # The MMAs are waited for in the consumers, and the loads need no token mode
    assert results["InsertAsyncWaits"] == {"warp_specialized": 2}
    inner = _inner(sdfg)
    assert inner.arrays["ktiles_full_bar"].shape == (2,) and inner.arrays["ktiles_empty_bar"].shape == (2,)

    (empty_wait,) = _nodes(loop.produce, MemoryEngineWait)
    assert str(empty_wait.parity) == "CMod(int_floor(int_floor(kk, 64), 2) + 1, 2)"
    (full_wait,) = _nodes(loop.consume, MemoryEngineWait)
    assert str(full_wait.parity) == "CMod(int_floor(int_floor(kk, 64), 2), 2)"
    copies = _nodes(loop.produce, dace.libraries.standard.nodes.copy.node.CopyLibraryNode)
    assert all(not c.sync for c in copies)

    (release,) = [s for s in loop.consume.states() if s.label == "ktiles_release"]
    (barrier,) = [n for n in release.nodes() if isinstance(n, Sync)]
    assert barrier.scope == SyncScope.WARPGROUP and (barrier.first_warpgroup, barrier.warpgroups) == (1, 2)
    assert any(isinstance(n, MMAWait) for n in release.nodes())
    assert all(m.wait_placed for m in _nodes(loop.consume, MMA))
    # The accumulator is completed in the consumer branch, after its loop
    assert any(isinstance(n, MMAWait) and n.label == "ktiles_acc_wait" for n in _nodes(loop.consumer_branch, MMAWait))

    # Barriers are set up and torn down by all threads, outside the branches
    labels = [b.label for b in inner.nodes()]
    assert "ktiles_barrier_init" in labels and "ktiles_barrier_teardown" in labels
    assert not any(
        isinstance(n, Sync) and n.scope == SyncScope.BLOCK
        for _, b in loop.conditional.branches
        for n in _nodes(b, Sync)
    )


def test_lowered_region_validation():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        consumer = loop.consumer_branch
        consumer.register_budget = 240
        with pytest.raises(InvalidSDFGError, match="more than the 168 x 384"):
            sdfg.validate()
        consumer.register_budget = 232
        consumer.first_warp = 2
        with pytest.raises(InvalidSDFGError, match="whole, non-empty warpgroups"):
            sdfg.validate()
        consumer.first_warp, consumer.num_warps = 0, 4
        with pytest.raises(InvalidSDFGError, match="overlap"):
            sdfg.validate()
        consumer.first_warp, consumer.num_warps = 4, 8
        loop.conditional.branches[1][0] = dace.properties.CodeBlock("4 <= __dace_warp")
        with pytest.raises(InvalidSDFGError, match="must select warps 4:12"):
            sdfg.validate()


def test_block_barrier_in_branch_is_rejected():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        (state,) = [s for s in loop.consume.states() if s.label == "body"]
        state.add_node(Sync("bad", scope=SyncScope.BLOCK))
        with pytest.raises(InvalidSDFGError, match="must not contain a block barrier"):
            sdfg.validate()


def _consumer_state(loop: SpecializedLoop) -> dace.SDFGState:
    (state,) = [s for s in loop.consume.states() if s.label == "body"]
    return state


def _add_map(state: dace.SDFGState, name: str, schedule: dace.ScheduleType, inner: bool = False) -> None:
    """A map writing a new register array, nested in a thread-block map if ``inner``."""
    state.sdfg.add_array(f"{name}_out", [32], dace.float32, storage=dace.StorageType.Register, transient=True)
    if not inner:
        state.add_mapped_tasklet(
            name,
            {"t": "0:32"},
            {},
            "o = 0",
            {"o": dace.Memlet(f"{name}_out[t]")},
            schedule=schedule,
            external_edges=True,
        )
        return
    outer_entry, outer_exit = state.add_map(f"{name}_outer", {"u": "0:1"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    tasklet, _, inner_exit = state.add_mapped_tasklet(
        name,
        {"t": "0:32"},
        {},
        "o = 0",
        {"o": dace.Memlet(f"{name}_out[t]")},
        schedule=schedule,
        input_nodes={},
        output_nodes={},
        external_edges=False,
    )
    (inner_entry,) = [n for n in state.predecessors(tasklet) if isinstance(n, dace.nodes.MapEntry)]
    state.add_nedge(outer_entry, inner_entry, dace.Memlet())
    state.add_memlet_path(
        inner_exit,
        outer_exit,
        state.add_access(f"{name}_out"),
        src_conn="OUT_o",
        memlet=dace.Memlet(f"{name}_out[0:32]"),
    )
    inner_exit.add_out_connector("OUT_o")


def test_thread_block_maps_are_allowed_in_branches():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        _add_map(_consumer_state(loop), "spread", dace.ScheduleType.GPU_ThreadBlock)
        sdfg.validate()
        assert {e.label for e in ws.branch_thread_block_maps(sdfg)} == {"spread_map"}


@pytest.mark.parametrize(
    "schedule,inner,match",
    [
        (dace.ScheduleType.GPU_ThreadBlock, True, "must not be nested in another thread-block map"),
        (dace.ScheduleType.GPU_ThreadBlock_Dynamic, False, "must be Sequential or GPU_ThreadBlock"),
    ],
)
def test_other_maps_are_rejected_in_branches(schedule, inner, match):
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        _add_map(_consumer_state(loop), "bad", schedule, inner)
        with pytest.raises(InvalidSDFGError, match=match):
            sdfg.validate()


def test_library_nodes_outside_the_allow_list_are_rejected_in_branches():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
        _consumer_state(loop).add_node(dace.libraries.standard.Reduce("bad_reduce", "lambda a, b: a + b"))
        with pytest.raises(InvalidSDFGError, match="bad_reduce \\(Reduce\\) is not supported"):
            sdfg.validate()


def test_shared_memory_barriers_in_branches_cover_the_branch():
    """Only the warps of a branch reach a barrier inside it, so the barrier after a shared memory write there
    synchronizes the warpgroups of the branch."""
    # Avoid importing the GPU code generator at module level
    from dace.transformation.passes.shared_memory_synchronization import DefaultSharedMemorySync

    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg)
    state = _consumer_state(loop)
    node = next(n for n in state.nodes() if isinstance(n, MMA))
    DefaultSharedMemorySync().insert_synchronization_after_nodes({node: state})
    (barrier,) = [n for n in state.nodes() if isinstance(n, Sync)]
    assert barrier.scope == SyncScope.WARPGROUP_RANGE
    assert (barrier.first_warpgroup, barrier.warpgroups) == (1, 2)


def test_consumer_waits_for_the_slot_before_its_body():
    sdfg = _gemm()
    with hopper():
        loop, _ = _lower(sdfg, waits=True)
    start = loop.consume.start_block
    assert isinstance(start, dace.SDFGState)
    assert [type(n) for n in start.nodes() if not isinstance(n, dace.nodes.AccessNode)] == [MemoryEngineWait]


if __name__ == "__main__":
    test_split_structure()
    test_register_budgets()
    for case in [(256, 256, 256), (384, 168, 232), (512, 128, 152)]:
        test_budget_allocation(*case)
    test_budget_errors()
    test_accumulator_must_fit_launch_count()
    test_mma_group_gets_the_consumer_warpgroups()
    test_constant_fill_moves_into_the_consumers()
    test_fill_read_by_other_code_stays_and_warns()
    test_fragments_are_resized_with_their_fill()
    test_resizing_code_that_receives_a_fragment_warns()
    test_a_partial_access_cannot_be_resized()
    test_user_count_must_cover_the_group()
    test_user_count_must_match_the_consumers()
    test_user_count_is_kept()
    test_tasklets_run_in_the_consumers()
    test_block_wide_tasklet_code_warns()
    test_library_nodes_outside_the_allow_list_are_rejected()
    test_block_barriers_become_consumer_barriers()
    test_synchronous_copies_are_rejected()
    test_legacy_backend_is_rejected()
    test_architecture_is_checked()
    test_handover_barriers()
    test_lowered_region_validation()
    test_block_barrier_in_branch_is_rejected()
    test_thread_block_maps_are_allowed_in_branches()
    test_other_maps_are_rejected_in_branches(
        dace.ScheduleType.GPU_ThreadBlock, True, "must not be nested in another thread-block map"
    )
    test_other_maps_are_rejected_in_branches(
        dace.ScheduleType.GPU_ThreadBlock_Dynamic, False, "must be Sequential or GPU_ThreadBlock"
    )
    test_library_nodes_outside_the_allow_list_are_rejected_in_branches()
    test_shared_memory_barriers_in_branches_cover_the_branch()
    test_consumer_waits_for_the_slot_before_its_body()
