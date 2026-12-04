# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``MMAFragmentCopy``: moving warpgroup MMA fragments between registers and tiles.

The fragment copies are plain loads and stores, so their ``gpu`` tests run on any GPU.
"""

import numpy as np
import pytest

import dace
from dace.libraries.standard import FragmentRole, MMAFragmentCopy
from dace.libraries.standard.nodes.copy.common import MemorySwizzle
from dace.libraries.standard.nodes.mma import common
from tests.library.mma.mma_node_test import add_epilogue, cuda_code


def round_trip_sdfg(m: int, n: int, warpgroups: int = 1, sync: bool = True) -> dace.SDFG:
    """``C = A`` for ``A, C: [M, N]`` floats, tile by tile through a register accumulator fragment: the block loads
    its (possibly partial) tile of ``A`` from global memory into the fragment and stores it into a shared tile that
    the epilogue writes to ``C``."""
    threads = common.WARPGROUP_THREADS * warpgroups
    sdfg = dace.SDFG(f"fragment_round_trip_{m}x{n}_w{warpgroups}{'' if sync else '_nosync'}")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["M", "N"], dace.float32, dace.StorageType.GPU_Global)
    sdfg.add_array("C", ["M", "N"], dace.float32, dace.StorageType.GPU_Global)
    sdfg.add_array("c_tile", [m, n], dace.float32, dace.StorageType.GPU_Shared, transient=True)
    elements = common.accumulator_elements(m, n, threads)
    sdfg.add_array("acc", [elements], dace.float32, dace.StorageType.Register(force=True), transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("tiles", {"bi": f"0:M:{m}", "bj": f"0:N:{n}"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.gpu_block_size = [threads, 1, 1]
    load = MMAFragmentCopy("load", role=FragmentRole.ACCUMULATOR, shape=(m, n))
    store = MMAFragmentCopy("store", role=FragmentRole.ACCUMULATOR, shape=(m, n), sync=sync)
    acc, c_tile = state.add_access("acc"), state.add_access("c_tile")
    state.add_memlet_path(
        state.add_access("A"),
        entry,
        load,
        dst_conn="_in",
        memlet=dace.Memlet(f"A[bi:Min(M, bi + {m}), bj:Min(N, bj + {n})]"),
    )
    state.add_edge(load, "_out", acc, None, dace.Memlet(f"acc[0:{elements}]"))
    state.add_edge(acc, None, store, "_in", dace.Memlet(f"acc[0:{elements}]"))
    state.add_edge(store, "_out", c_tile, None, dace.Memlet(f"c_tile[0:{m}, 0:{n}]"))
    add_epilogue(state, c_tile, state.add_access("C"), threads, m, n, "bi", "bj", [exit_])
    return sdfg


def fragment_nodes(sdfg: dace.SDFG) -> dict[str, tuple[MMAFragmentCopy, dace.SDFGState]]:
    return {n.label: (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, MMAFragmentCopy)}


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda sdfg, nodes: setattr(nodes["load"][0], "shape", [64]), "shape must be"),
        (lambda sdfg, nodes: setattr(nodes["load"][0], "shape", [96, 64]), "multiple of 64 rows"),
        (lambda sdfg, nodes: setattr(nodes["load"][0], "shape", [64, 12]), "multiple of 8"),
        (lambda sdfg, nodes: sdfg.arrays["acc"].set_shape([64]), "must hold 32 elements"),
        (lambda sdfg, nodes: setattr(sdfg.arrays["acc"], "storage", dace.StorageType.GPU_Shared), "exactly one side"),
        (lambda sdfg, nodes: setattr(nodes["store"][0], "role", FragmentRole.A), "only be loaded"),
        (lambda sdfg, nodes: setattr(nodes["load"][0], "swizzle", MemorySwizzle.B128), "only an A tile in shared"),
    ],
)
def test_validation_rejects(change, message):
    sdfg = round_trip_sdfg(64, 64)
    change(sdfg, fragment_nodes(sdfg))
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError, match=message):
        sdfg.validate()


def test_codegen_accumulator():
    """Loads zero-fill and stores skip the elements outside a partial tile. A store into shared memory ends with a
    block barrier."""
    cuda, _ = cuda_code(round_trip_sdfg(64, 64), "legacy")
    load = cuda[cuda.index("// load") :]
    assert "dace::cuda::wgmma::acc_coord(__e, __row, __col);" in load
    assert ": float(0);" in load  # Zero outside the tile
    store = cuda[cuda.index("// store") :]
    assert "if (__m < (64) && __col < (64)) c_tile[" in store
    assert store.index("__syncthreads();") < store.index("// write_c")


def test_codegen_store_without_sync():
    cuda, _ = cuda_code(round_trip_sdfg(64, 64, sync=False), "legacy")
    store = cuda[cuda.index("// store") : cuda.index("// write_c")]
    assert "__syncthreads();" not in store


@pytest.mark.parametrize("dtype, elements", [(dace.float16, 8), (dace.float32, 4)])
def test_codegen_a_fragment(dtype, elements):
    """An A tile written swizzled by the memory engine is read through the swizzle."""
    from tests.library.mma.mma_node_test import mma_tile_sdfg

    k = 64 // dtype.bytes
    sdfg = mma_tile_sdfg(64, 64, k, dtype=dtype, a_in_registers=True)
    fragment_nodes(sdfg)["load_a"][0].swizzle = common.wgmma_swizzle_for(k, dtype)
    cuda, _ = cuda_code(sdfg)
    assert f"dace::cuda::wgmma::a_coord<{elements}>(__e, __row, __col);" in cuda
    assert f"dace::cuda::wgmma::swizzled_offset<64, {dtype.ctype}>(__m, __col, {k})" in cuda


def test_serialization_round_trip():
    sdfg = round_trip_sdfg(128, 64, warpgroups=2, sync=False)
    copy = dace.SDFG.from_json(sdfg.to_json())
    store = fragment_nodes(copy)["store"][0]
    assert store.shape == [128, 64] and store.role == FragmentRole.ACCUMULATOR and store.sync is False


@pytest.mark.gpu
@pytest.mark.parametrize("m, n, warpgroups", [(64, 64, 1), (64, 8, 1), (128, 64, 1), (128, 128, 2), (64, 256, 1)])
@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_accumulator_round_trip(m, n, warpgroups, implementation):
    """Loading a tile into accumulator fragments and storing it back reproduces it, partial tiles included: every
    element of a tile belongs to exactly one fragment element of one thread."""
    cp = pytest.importorskip("cupy")
    sdfg = round_trip_sdfg(m, n, warpgroups)
    sdfg.name += f"_{implementation}"
    M, N = 2 * m + 24, 2 * n + 8
    a = cp.arange(M * N, dtype=cp.float32).reshape(M, N)
    c = cp.full((M, N), -1, dtype=cp.float32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        sdfg(A=a, C=c, M=M, N=N)
    np.testing.assert_array_equal(cp.asnumpy(c), cp.asnumpy(a))


if __name__ == "__main__":
    test_codegen_accumulator()
    test_codegen_store_without_sync()
    test_codegen_a_fragment(dace.float16, 8)
    test_codegen_a_fragment(dace.float32, 4)
    test_serialization_round_trip()
    test_accumulator_round_trip(128, 128, 2, "experimental")
