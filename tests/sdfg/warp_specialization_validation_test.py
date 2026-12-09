# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Structural validation of warp-specialized regions: loops marked for warp specialization (before lowering) and
the warp properties of control flow regions. The checks of lowered regions are in
``tests/passes/warp_specialization/lower_warp_specialization_test.py``, which produces them."""

import pytest

import dace
from dace.sdfg import warp_specialization as ws
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.validation import InvalidSDFGError
from tests.library.mma.mma_node_test import hopper, mma_gemm_sdfg


def _marked_gemm(**kwargs) -> dace.SDFG:
    """The GEMM of 128 x 256 tiles with one producer and two consumer warpgroups (384 threads)."""
    args = dict(depth=2, bm=128, bn=256, warpgroups=3, warp_specialize=True)
    args.update(kwargs)
    return mma_gemm_sdfg(**args)


def _loop(sdfg: dace.SDFG) -> LoopRegion:
    (loop,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    return loop


def _kernel(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    (entry,) = [n for n in sdfg.start_state.nodes() if isinstance(n, dace.nodes.MapEntry)]
    return entry


def test_marked_loop_is_valid():
    with hopper():
        _marked_gemm().validate()


def test_mark_round_trips():
    sdfg = _marked_gemm()
    copy = dace.SDFG.from_json(sdfg.to_json())
    assert _loop(copy).is_warp_specialization
    assert _loop(copy).pipeline_depth == 2


def test_branch_properties_round_trip():
    region = ControlFlowRegion("branch")
    region.first_warp, region.num_warps, region.register_budget = 4, 8, 232
    copy = ControlFlowRegion.from_json(region.to_json(), {"sdfg": None})
    assert copy.warp_range == (4, 8)
    assert copy.register_budget == 232


def test_unset_branch_properties_are_not_serialized():
    attributes = dace.SDFG("plain").to_json()["attributes"]
    assert "first_warp" not in attributes and "num_warps" not in attributes and "register_budget" not in attributes


def test_depth_below_two():
    sdfg = _marked_gemm()
    _loop(sdfg).pipeline_depth = 1
    with hopper(), pytest.raises(InvalidSDFGError, match="pipeline_depth must be at least 2"):
        sdfg.validate()


def test_nested_marked_loops():
    sdfg = _marked_gemm()
    outer_loop = _loop(sdfg)
    inner = LoopRegion("inner", "j < 2", "j", "j = 0", "j = j + 1", pipeline_depth=2, is_warp_specialization=True)
    inner.add_state("inner_body", is_start_block=True)
    outer_loop.add_node(inner)
    outer_loop.add_edge(outer_loop.start_block, inner, dace.InterstateEdge())
    with hopper(), pytest.raises(InvalidSDFGError, match="another loop marked"):
        sdfg.validate()


def test_outside_kernel():
    sdfg = dace.SDFG("outside")
    loop = LoopRegion("l", "i < 4", "i", "i = 0", "i = i + 1", pipeline_depth=2, is_warp_specialization=True)
    loop.add_state("body", is_start_block=True)
    sdfg.add_node(loop, is_start_block=True)
    with pytest.raises(InvalidSDFGError, match="inside a GPU_Device map"):
        sdfg.validate()


def test_symbolic_block_size():
    sdfg = _marked_gemm()
    _kernel(sdfg).map.gpu_block_size = None
    with hopper(), pytest.raises(InvalidSDFGError, match="constant gpu_block_size"):
        sdfg.validate()


def test_one_warpgroup():
    sdfg = _marked_gemm(bm=64, warpgroups=2)
    _kernel(sdfg).map.gpu_block_size = [128, 1, 1]
    with hopper(), pytest.raises(InvalidSDFGError, match="at least two warpgroups"):
        sdfg.validate()


def test_gpu_warp_map_in_kernel():
    sdfg = _marked_gemm()
    inner = _loop(sdfg).sdfg
    store = next(s for s in inner.states() if s.label == "store")
    entry, exit_ = store.add_map("warps", {"w": "0:12"}, schedule=dace.ScheduleType.GPU_Warp)
    store.add_nedge(entry, exit_, dace.Memlet())
    with hopper(), pytest.raises(InvalidSDFGError, match="GPU_Warp map"):
        sdfg.validate()


def test_warp_range_on_loop():
    sdfg = _marked_gemm()
    _loop(sdfg).first_warp, _loop(sdfg).num_warps = 0, 4
    with hopper(), pytest.raises(InvalidSDFGError, match="only branches of a conditional block"):
        sdfg.validate()


def test_branch_with_half_a_range():
    sdfg = dace.SDFG("half_range")
    cond = ConditionalBlock("cond")
    branch = ControlFlowRegion("branch")
    branch.add_state("s", is_start_block=True)
    branch.first_warp = 0
    cond.add_branch("i < 2", branch)
    sdfg.add_symbol("i", dace.int32)
    sdfg.add_node(cond, is_start_block=True)
    with pytest.raises(InvalidSDFGError, match="set together"):
        sdfg.validate()


def test_warp_condition():
    assert ws.warp_condition("w", 4, 8) == "4 <= w and w < 12"


def test_unmarked_mma_sizes_are_checked():
    """Without the mark, a 128-row tile cannot be split over the 3 warpgroups of 384 threads."""
    sdfg = _marked_gemm()
    _loop(sdfg).is_warp_specialization = False
    with hopper(), pytest.raises(InvalidSDFGError, match="M \\(128\\) must be a positive multiple"):
        sdfg.validate()


if __name__ == "__main__":
    test_marked_loop_is_valid()
    test_mark_round_trips()
    test_branch_properties_round_trip()
    test_unset_branch_properties_are_not_serialized()
    test_depth_below_two()
    test_nested_marked_loops()
    test_outside_kernel()
    test_symbolic_block_size()
    test_one_warpgroup()
    test_gpu_warp_map_in_kernel()
    test_warp_range_on_loop()
    test_branch_with_half_a_range()
    test_warp_condition()
    test_unmarked_mma_sizes_are_checked()
