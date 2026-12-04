# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``ConfigureMMAOperands``: the memory engine copies filling warpgroup MMA operands write them swizzled. No GPU."""

import pytest

import dace
from dace.libraries.standard import MMA
from dace.libraries.standard.nodes.copy.common import MemorySwizzle
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.configure_mma_operands import ConfigureMMAOperands
from dace.transformation.passes.multiple_buffering import LowerMultipleBuffering
from tests.library.mma.mma_node_test import hopper, mma_gemm_sdfg, mma_tile_sdfg


def _nodes(sdfg: dace.SDFG, cls) -> list:
    return [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, cls)]


@pytest.mark.parametrize(
    "k, dtype, swizzle",
    [
        (16, dace.float16, MemorySwizzle.B32),
        (32, dace.float16, MemorySwizzle.B64),
        (64, dace.float16, MemorySwizzle.B128),
        (8, dace.float32, MemorySwizzle.B32),
        (32, dace.float32, MemorySwizzle.B128),
    ],
)
def test_wgmma_swizzle(k, dtype, swizzle):
    """Every copy filling an operand writes rows of one swizzle span. The operands get aligned to a swizzle group and
    need no proxy fence."""
    sdfg = mma_tile_sdfg(64, 64, k, dtype=dtype)
    assert ConfigureMMAOperands().apply_pass(sdfg, {}) == 1
    ((mma, _),) = _nodes(sdfg, MMA)
    assert mma.swizzle_a == mma.swizzle_b == swizzle
    assert mma.proxy_fence is False
    assert {c.swizzle for c, _ in _nodes(sdfg, CopyLibraryNode)} == {swizzle}
    span = k * dtype.bytes
    assert sdfg.arrays["a_tile"].alignment == sdfg.arrays["b_tile"].alignment == 8 * span
    assert sdfg.arrays["c_tile"].alignment == 0


def test_idempotent():
    sdfg = mma_tile_sdfg(64, 64, 64)
    ConfigureMMAOperands().apply_pass(sdfg, {})
    before = sdfg.to_json()
    ConfigureMMAOperands().apply_pass(sdfg, {})
    assert sdfg.to_json() == before


def test_pure_keeps_plain_layout():
    """The reference implementation reads any layout, so by default the copies stay unswizzled."""
    sdfg = mma_tile_sdfg(64, 64, 64, implementation="pure")
    ConfigureMMAOperands().apply_pass(sdfg, {})
    ((mma, _),) = _nodes(sdfg, MMA)
    assert mma.swizzle_a == mma.swizzle_b == MemorySwizzle.NONE
    assert {c.swizzle for c, _ in _nodes(sdfg, CopyLibraryNode)} == {MemorySwizzle.NONE}
    assert sdfg.arrays["a_tile"].alignment == 0


def test_a_fragment_operand():
    """An A fragment is no shared operand: only the copy filling B is configured."""
    sdfg = mma_tile_sdfg(64, 64, 64, a_in_registers=True)
    ConfigureMMAOperands().apply_pass(sdfg, {})
    ((mma, _),) = _nodes(sdfg, MMA)
    assert mma.swizzle_a is None and mma.swizzle_b == MemorySwizzle.B128
    swizzles = {c.label: c.swizzle for c, _ in _nodes(sdfg, CopyLibraryNode)}
    assert swizzles == {"tma_a_tile": MemorySwizzle.NONE, "tma_b_tile": MemorySwizzle.B128}


def test_nested_and_pipelined():
    """The operands live in the kernel's nested SDFG and, after multiple buffering, are written by the copies of the
    prologue and the main loop: all of them get the swizzle."""
    sdfg = mma_gemm_sdfg(3)
    with hopper():
        ppl.Pipeline([LowerMultipleBuffering(), ConfigureMMAOperands()]).apply_pass(sdfg, {})
    copies = _nodes(sdfg, CopyLibraryNode)
    assert len(copies) == 4
    assert {c.swizzle for c, _ in copies} == {MemorySwizzle.B128}
    inner = next(s for s in sdfg.all_sdfgs_recursive() if "a_tile" in s.arrays)
    assert inner.arrays["a_tile"].alignment == 1024


def test_thread_written_operand_needs_explicit_swizzle():
    """A tasklet cannot be made to write the swizzled layout: unless the MMA states the layout explicitly (the writer
    produces it), this is an error. With it, the MMA fences the writes of the threads."""
    sdfg = mma_tile_sdfg(64, 64, 64)
    ((copy, state),) = [(c, s) for c, s in _nodes(sdfg, CopyLibraryNode) if c.label == "tma_b_tile"]
    copy.implementation = "SharedMemoryCollective"
    with pytest.raises(ValueError, match="is not a memory engine copy"):
        ConfigureMMAOperands().apply_pass(sdfg, {})

    ((mma, _),) = _nodes(sdfg, MMA)
    mma.swizzle_b = MemorySwizzle.B128
    ConfigureMMAOperands().apply_pass(sdfg, {})
    assert mma.proxy_fence is True


def test_rejects_conflicting_swizzle():
    sdfg = mma_tile_sdfg(64, 64, 64)
    ((copy, _),) = [(c, s) for c, s in _nodes(sdfg, CopyLibraryNode) if c.label == "tma_a_tile"]
    copy.swizzle = MemorySwizzle.B64
    with pytest.raises(ValueError, match="already writes its tile with a 64B swizzle"):
        ConfigureMMAOperands().apply_pass(sdfg, {})


def test_rejects_box_wider_than_swizzle():
    """An explicit 32 B swizzle cannot hold rows of 64 halves."""
    sdfg = mma_tile_sdfg(64, 64, 64)
    ((mma, _),) = _nodes(sdfg, MMA)
    mma.swizzle_a = MemorySwizzle.B32
    with pytest.raises(ValueError, match="at most the 32 byte span"):
        ConfigureMMAOperands().apply_pass(sdfg, {})


if __name__ == "__main__":
    test_wgmma_swizzle(64, dace.float16, MemorySwizzle.B128)
    test_idempotent()
    test_pure_keeps_plain_layout()
    test_a_fragment_operand()
    test_nested_and_pipelined()
    test_thread_written_operand_needs_explicit_swizzle()
    test_rejects_conflicting_swizzle()
    test_rejects_box_wider_than_swizzle()
