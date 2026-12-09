# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The ``MMA`` library node: validation, warpgroup MMA (wgmma) code generation and, on Hopper, correctness.

Code generation tests need no GPU: ``compiler.cuda.cuda_arch`` is pinned to ``90a``. The ``gpu`` tests of the
``wgmma`` implementation need a GPU of compute capability 9.0 (warpgroup MMA does not exist on later architectures);
those of the ``pure`` implementation run on any GPU with a memory engine (TMA fills the tiles).
"""

import contextlib
import re

import numpy as np
import pytest

import dace
from dace.libraries.standard import MMA, FragmentRole, MMAFragmentCopy
from dace.libraries.standard.nodes.copy.common import MemorySwizzle
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.libraries.standard.nodes.mma import common
from dace.sdfg.state import LoopRegion

IMPLEMENTATIONS = ["legacy", "experimental"]


@contextlib.contextmanager
def hopper(implementation: str = "experimental"):
    """Generate code for ``sm_90a`` with the given CUDA code generator."""
    with (
        dace.config.set_temporary("compiler", "cuda", "cuda_arch", value="90a"),
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
    ):
        yield


def require_wgmma():
    """Return cupy, or skip unless the GPU supports warpgroup MMA (compute capability 9.0 exactly)."""
    cp = pytest.importorskip("cupy")
    if int(cp.cuda.Device().compute_capability) != 90:
        pytest.skip("Warpgroup MMA requires a GPU of compute capability 9.0")
    return cp


def require_memory_engine():
    """Return cupy, or skip unless the GPU has a memory engine (compute capability 9.0 or newer)."""
    cp = pytest.importorskip("cupy")
    if int(cp.cuda.Device().compute_capability) < 90:
        pytest.skip("The memory engine (TMA) requires compute capability 9.0 or newer")
    return cp


def add_tma_load(state: dace.SDFGState, src, dst, src_subset: str, dst_subset: str, path=(), name: str = None):
    """Wire ``src -> *path -> CopyLibraryNode(MemoryEngineBulk) -> dst``."""
    copy = CopyLibraryNode(name or f"tma_{dst.data}")
    copy.implementation = "MemoryEngineBulk"
    state.add_memlet_path(src, *path, copy, dst_conn="_cpy_in", memlet=dace.Memlet(f"{src.data}[{src_subset}]"))
    state.add_edge(copy, "_cpy_out", dst, None, dace.Memlet(f"{dst.data}[{dst_subset}]"))
    return copy


def add_zero_fill(state: dace.SDFGState, name: str, elements: int, path=()):
    """Zero the per-thread fragment ``name`` (in every thread, at kernel scope) with a fill node."""
    zero = FillLibraryNode(f"zero_{name}", value=0)
    if path:
        state.add_nedge(path[0], zero, dace.Memlet())
    access = state.add_access(name)
    state.add_edge(zero, "_fill_out", access, None, dace.Memlet(f"{name}[0:{elements}]"))
    return access


def add_epilogue(state: dace.SDFGState, tile, out, threads: int, rows: int, cols: int, row0: str, col0: str, path=()):
    """A thread-block map writing the shared ``[rows, cols]`` float tile to ``out`` at (``row0``, ``col0``), guarded
    by the bounds of ``out`` (the shapes are symbols ``M`` and ``N``). It also makes the kernel map iterate over
    thread blocks."""
    entry, exit_ = state.add_map("epilogue", {"t": f"0:{threads}"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet(
        "write_c",
        {"cs"},
        {"c"},
        f"for (int e = t; e < {rows * cols}; e += {threads}) {{\n"
        f"    const int r = e / {cols}, q = e % {cols};\n"
        f"    if ({row0} + r < M && {col0} + q < N) c[({row0} + r) * N + {col0} + q] = cs[e];\n"
        "}",
        language=dace.Language.CPP,
    )
    state.add_memlet_path(tile, entry, tasklet, dst_conn="cs", memlet=dace.Memlet(f"{tile.data}[0:{rows}, 0:{cols}]"))
    state.add_memlet_path(
        tasklet, exit_, *path, out, src_conn="c", memlet=dace.Memlet(f"{out.data}[0:M, 0:N]", dynamic=True)
    )


def mma_tile_sdfg(
    m: int,
    n: int,
    k: int,
    dtype=dace.float16,
    warpgroups: int = 1,
    implementation: str = "wgmma",
    a_in_registers: bool = False,
    asynchronous: bool = True,
) -> dace.SDFG:
    """``C = A @ Bt^T`` for ``A: [M, K]``, ``Bt: [N, K]`` with a thread block per ``m x n`` tile of ``C`` and a single
    ``K = k`` step: TMA loads both tiles into shared memory, one ``MMA`` accumulates into a zeroed fragment, which is
    stored to a shared tile that the epilogue writes to ``C``. ``a_in_registers`` loads ``A`` into an A fragment
    first."""
    threads = common.WARPGROUP_THREADS * warpgroups
    name = f"mma_tile_{implementation}_{dtype.to_string()}_{m}x{n}x{k}_w{warpgroups}"
    name += ("_areg" if a_in_registers else "") + ("" if asynchronous else "_sync")
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A", ["M", k], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("Bt", ["N", k], dtype, dace.StorageType.GPU_Global)
    sdfg.add_array("C", ["M", "N"], dace.float32, dace.StorageType.GPU_Global)
    sdfg.add_array("a_tile", [m, k], dtype, dace.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("b_tile", [n, k], dtype, dace.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("c_tile", [m, n], dace.float32, dace.StorageType.GPU_Shared, transient=True)
    acc_elements = common.accumulator_elements(m, n, threads)
    sdfg.add_array("acc", [acc_elements], dace.float32, dace.StorageType.Register(force=True), transient=True)

    state = sdfg.add_state("main")
    entry, exit_ = state.add_map("tiles", {"bi": f"0:M:{m}", "bj": f"0:N:{n}"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.gpu_block_size = [threads, 1, 1]
    a_tile, b_tile, c_tile = state.add_access("a_tile"), state.add_access("b_tile"), state.add_access("c_tile")
    add_tma_load(state, state.add_access("A"), a_tile, f"bi:bi+{m}, 0:{k}", f"0:{m}, 0:{k}", [entry])
    add_tma_load(state, state.add_access("Bt"), b_tile, f"bj:bj+{n}, 0:{k}", f"0:{n}, 0:{k}", [entry])
    acc = add_zero_fill(state, "acc", acc_elements, [entry])

    mma = MMA("mma", shape=(m, n, k), asynchronous=asynchronous)
    mma.implementation = implementation
    if a_in_registers:
        a_elements = common.a_fragment_elements(m, k, dtype, threads)
        sdfg.add_array("a_frag", [a_elements], dtype, dace.StorageType.Register(force=True), transient=True)
        load = MMAFragmentCopy("load_a", role=FragmentRole.A, shape=(m, k))
        a_frag = state.add_access("a_frag")
        state.add_edge(a_tile, None, load, "_in", dace.Memlet(f"a_tile[0:{m}, 0:{k}]"))
        state.add_edge(load, "_out", a_frag, None, dace.Memlet(f"a_frag[0:{a_elements}]"))
        state.add_edge(a_frag, None, mma, "_a", dace.Memlet(f"a_frag[0:{a_elements}]"))
    else:
        state.add_edge(a_tile, None, mma, "_a", dace.Memlet(f"a_tile[0:{m}, 0:{k}]"))
    state.add_edge(b_tile, None, mma, "_b", dace.Memlet(f"b_tile[0:{n}, 0:{k}]"))
    state.add_edge(acc, None, mma, "_cin", dace.Memlet(f"acc[0:{acc_elements}]"))
    acc_out = state.add_access("acc")
    state.add_edge(mma, "_c", acc_out, None, dace.Memlet(f"acc[0:{acc_elements}]"))

    store = MMAFragmentCopy("store_acc", role=FragmentRole.ACCUMULATOR, shape=(m, n))
    state.add_edge(acc_out, None, store, "_in", dace.Memlet(f"acc[0:{acc_elements}]"))
    state.add_edge(store, "_out", c_tile, None, dace.Memlet(f"c_tile[0:{m}, 0:{n}]"))
    add_epilogue(state, c_tile, state.add_access("C"), threads, m, n, "bi", "bj", [exit_])
    return sdfg


def mma_gemm_sdfg(
    depth: int,
    bm: int = 64,
    bn: int = 64,
    bk: int = 64,
    dtype=dace.float16,
    warpgroups: int = 1,
    implementation: str = "wgmma",
    name: str = None,
    warp_specialize: bool = False,
) -> dace.SDFG:
    """``C = A @ Bt^T`` for ``A: [M, K]``, ``Bt: [N, K]`` with a thread block per ``bm x bn`` tile of ``C``. A loop over
    the K tiles (``pipeline_depth=depth``) loads a tile of ``A`` and one of ``Bt`` with TMA and accumulates their
    product with an ``MMA`` into a register fragment, which the block stores after the loop.

    ``warp_specialize`` marks the loop for warp specialization: the first of the ``warpgroups`` warpgroups then loads
    and the others compute, so the accumulator is sized for ``warpgroups - 1`` warpgroups."""
    threads = common.WARPGROUP_THREADS * warpgroups
    sdfg = dace.SDFG(
        name
        or f"mma_gemm_{implementation}_{dtype.to_string()}_{bm}x{bn}x{bk}_w{warpgroups}_d{depth}"
        + ("_ws" if warp_specialize else "")
    )
    inner = dace.SDFG(sdfg.name + "_kernel")
    for g in (sdfg, inner):
        g.add_array("A", ["M", "K"], dtype, dace.StorageType.GPU_Global)
        g.add_array("Bt", ["N", "K"], dtype, dace.StorageType.GPU_Global)
        g.add_array("C", ["M", "N"], dace.float32, dace.StorageType.GPU_Global)
    inner.add_array("a_tile", [bm, bk], dtype, dace.StorageType.GPU_Shared, transient=True)
    inner.add_array("b_tile", [bn, bk], dtype, dace.StorageType.GPU_Shared, transient=True)
    inner.add_array("c_tile", [bm, bn], dace.float32, dace.StorageType.GPU_Shared, transient=True)
    consumers = warpgroups - 1 if warp_specialize else warpgroups
    acc_elements = common.accumulator_elements(bm, bn, common.WARPGROUP_THREADS * consumers)
    inner.add_array("acc", [acc_elements], dace.float32, dace.StorageType.Register(force=True), transient=True)

    init = inner.add_state("init", is_start_block=True)
    add_zero_fill(init, "acc", acc_elements)
    loop = LoopRegion("ktiles", "kk < K", "kk", "kk = 0", f"kk = kk + {bk}")
    loop.pipeline_depth = depth
    loop.is_warp_specialization = warp_specialize
    inner.add_node(loop)
    inner.add_edge(init, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    a_tile, b_tile = body.add_access("a_tile"), body.add_access("b_tile")
    add_tma_load(body, body.add_access("A"), a_tile, f"bi:bi+{bm}, kk:kk+{bk}", f"0:{bm}, 0:{bk}")
    add_tma_load(body, body.add_access("Bt"), b_tile, f"bj:bj+{bn}, kk:kk+{bk}", f"0:{bn}, 0:{bk}")
    mma = MMA("mma", shape=(bm, bn, bk))
    mma.implementation = implementation
    body.add_edge(a_tile, None, mma, "_a", dace.Memlet(f"a_tile[0:{bm}, 0:{bk}]"))
    body.add_edge(b_tile, None, mma, "_b", dace.Memlet(f"b_tile[0:{bn}, 0:{bk}]"))
    body.add_edge(body.add_access("acc"), None, mma, "_cin", dace.Memlet(f"acc[0:{acc_elements}]"))
    body.add_edge(mma, "_c", body.add_access("acc"), None, dace.Memlet(f"acc[0:{acc_elements}]"))

    store_state = inner.add_state("store")
    inner.add_edge(loop, store_state, dace.InterstateEdge())
    store = MMAFragmentCopy("store_acc", role=FragmentRole.ACCUMULATOR, shape=(bm, bn))
    c_tile = store_state.add_access("c_tile")
    store_state.add_edge(store_state.add_access("acc"), None, store, "_in", dace.Memlet(f"acc[0:{acc_elements}]"))
    store_state.add_edge(store, "_out", c_tile, None, dace.Memlet(f"c_tile[0:{bm}, 0:{bn}]"))
    add_epilogue(store_state, c_tile, store_state.add_access("C"), threads, bm, bn, "bi", "bj")

    state = sdfg.add_state("main")
    entry, exit_ = state.add_map("tiles", {"bi": f"0:M:{bm}", "bj": f"0:N:{bn}"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.gpu_block_size = [threads, 1, 1]
    nested = state.add_nested_sdfg(
        inner, {"A", "Bt"}, {"C"}, symbol_mapping={"bi": "bi", "bj": "bj", "M": "M", "N": "N", "K": "K"}
    )
    state.add_memlet_path(state.add_access("A"), entry, nested, dst_conn="A", memlet=dace.Memlet("A[0:M, 0:K]"))
    state.add_memlet_path(state.add_access("Bt"), entry, nested, dst_conn="Bt", memlet=dace.Memlet("Bt[0:N, 0:K]"))
    state.add_memlet_path(nested, exit_, state.add_access("C"), src_conn="C", memlet=dace.Memlet("C[0:M, 0:N]"))
    return sdfg


def cuda_code(sdfg: dace.SDFG, implementation: str = "experimental") -> tuple[str, str]:
    """The generated ``(device, host)`` code of ``sdfg`` for ``sm_90a``."""
    with hopper(implementation):
        code = {obj.title: obj.clean_code for obj in sdfg.generate_code()}
    return code["CUDA"], code["Frame"]


def operands(cp, m: int, n: int, k: int, dtype):
    """Small integer operands, whose products and sums are exact in fp16, tf32 and fp32."""
    rng = np.random.default_rng(42)
    a = rng.integers(-3, 4, size=(m, k)).astype(dtype.as_numpy_dtype())
    bt = rng.integers(-3, 4, size=(n, k)).astype(dtype.as_numpy_dtype())
    expected = a.astype(np.float32) @ bt.astype(np.float32).T
    return cp.asarray(a), cp.asarray(bt), expected


def mma_nodes(sdfg: dace.SDFG) -> list[tuple[MMA, dace.SDFGState]]:
    return [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, MMA)]


# Validation (no GPU)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda sdfg, node: setattr(node, "shape", [64, 64]), "shape must be"),
        (lambda sdfg, node: setattr(node, "shape", [32, 64, 64]), "M \\(32\\) must be a positive multiple of 64"),
        (lambda sdfg, node: setattr(node, "shape", [64, 60, 64]), "N \\(60\\) must be a positive multiple of 8"),
        (lambda sdfg, node: sdfg.arrays["acc"].set_shape([16]), "whole fragment of 32 elements"),
        (lambda sdfg, node: setattr(sdfg.arrays["acc"], "dtype", dace.float64), "must be of type float32"),
        (lambda sdfg, node: setattr(sdfg.arrays["b_tile"], "storage", dace.StorageType.GPU_Global), "B must be in"),
        (lambda sdfg, node: sdfg.arrays["b_tile"].set_shape([64, 72]), "dense \\[64, 64\\] tile"),
        (lambda sdfg, node: sdfg.arrays["a_tile"].set_shape([64, 72]), "dense \\[64, 64\\] tile"),
        (lambda sdfg, node: _kernel_entry(sdfg).map.__setattr__("gpu_block_size", [96, 1, 1]), "multiple of 128"),
    ],
)
def test_validation_rejects(change, message):
    """Malformed MMAs are rejected by validation, naming the problem."""
    sdfg = mma_tile_sdfg(64, 64, 64)
    ((node, _),) = mma_nodes(sdfg)
    change(sdfg, node)
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError, match=message):
        sdfg.validate()


def _kernel_entry(sdfg: dace.SDFG) -> dace.nodes.MapEntry:
    return next(
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.schedule == dace.ScheduleType.GPU_Device
    )


def test_validation_rejects_unsupported_type():
    sdfg = mma_tile_sdfg(64, 64, 64, dtype=dace.float64)
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError, match="operand type float64 is not supported"):
        sdfg.validate()


def test_validation_requires_threadblock_map():
    """Without a thread-block map, every point of the kernel map is a thread: the MMA cannot be block-collective."""
    sdfg = mma_tile_sdfg(64, 64, 64)
    state = next(iter(sdfg.states()))
    for node in state.nodes():
        if isinstance(node, dace.nodes.MapEntry) and node.schedule == dace.ScheduleType.GPU_ThreadBlock:
            node.schedule = dace.ScheduleType.Sequential
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError, match="must contain a GPU_ThreadBlock map"):
        sdfg.validate()


def test_wgmma_requires_sm90a():
    """The wgmma expansion needs every configured architecture to be exactly 90a."""
    sdfg = mma_tile_sdfg(64, 64, 64)
    for arch in ("90", "", "90a,100a"):
        with dace.config.set_temporary("compiler", "cuda", "cuda_arch", value=arch):
            with pytest.raises(ValueError, match="cuda_arch to be 90a"):
                sdfg.expand_library_nodes()


def test_wgmma_rejects_k_not_one_swizzle_span():
    """A K-tile row of 16 halves (32 B) works, one of 128 halves (256 B) is not one swizzle span."""
    sdfg = mma_tile_sdfg(64, 64, 128)
    with hopper(), pytest.raises(ValueError, match="must be one swizzle span"):
        sdfg.expand_library_nodes()


def test_serialization_round_trip():
    sdfg = mma_tile_sdfg(64, 128, 32, dtype=dace.float32, a_in_registers=True, asynchronous=False)
    ((node, _),) = mma_nodes(sdfg)
    node.swizzle_b = MemorySwizzle.B128
    copy = dace.SDFG.from_json(sdfg.to_json())
    ((node2, _),) = mma_nodes(copy)
    assert node2.shape == [64, 128, 32]
    assert node2.swizzle_a is None and node2.swizzle_b == MemorySwizzle.B128
    assert node2.asynchronous is False
    frags = [n for n, _ in copy.all_nodes_recursive() if isinstance(n, MMAFragmentCopy)]
    assert {f.role for f in frags} == {FragmentRole.A, FragmentRole.ACCUMULATOR}


# Code generation (no GPU)


def wgmma_instructions(code: str) -> list[str]:
    return re.findall(r"wgmma\.mma_async\.sync\.aligned\.m64n(\d+)k(\d+)\.f32\.(\w+)\.(\w+)", code)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_codegen_single_tile(implementation):
    """One instruction per K step of the 64x128x64 f16 tile, 128 B swizzled operands, an asynchronous MMA waited for
    right after it, and no proxy fence (only TMA writes the operands)."""
    sdfg = mma_tile_sdfg(64, 128, 64)
    cuda, frame = cuda_code(sdfg, implementation)
    assert wgmma_instructions(cuda) == [("128", "16", "f16", "f16")] * 4
    assert cuda.count("dace::cuda::wgmma::make_smem_desc<128>(_a") == 4
    assert cuda.count("dace::cuda::wgmma::make_smem_desc<128>(_b") == 4
    assert "__shared__ __align__(1024) dace::float16 a_tile[4096];" in cuda
    assert "__shared__ __align__(1024) dace::float16 b_tile[8192];" in cuda
    assert cuda.count("__align__(1024)") == 2  # Only the operand tiles (c_tile is naturally aligned)
    assert frame.count("CU_TENSOR_MAP_SWIZZLE_128B") == 2
    assert "fence_proxy_async_shared" not in cuda
    # Fence, issue, commit, then the separate wait (MMAWait) fencing the accumulator before its store
    order = [
        cuda.index("dace::cuda::wgmma::fence();"),
        cuda.index("wgmma.mma_async"),
        cuda.index("dace::cuda::wgmma::commit_group();"),
        cuda.index("dace::cuda::wgmma::wait_group<0>();"),
        cuda.index("dace::cuda::wgmma::acc_coord"),
    ]
    assert order == sorted(order)
    assert cuda.count("dace::cuda::wgmma::wait_group<0>();") == 1


@pytest.mark.parametrize(
    "m, n, k, dtype, warpgroups, expected",
    [
        (64, 8, 16, dace.float16, 1, [("8", "16", "f16", "f16")]),
        (64, 256, 32, dace.float16, 1, [("256", "16", "f16", "f16")] * 2),
        (128, 64, 16, dace.float16, 1, [("64", "16", "f16", "f16")] * 2),
        (128, 64, 16, dace.float16, 2, [("64", "16", "f16", "f16")]),
        (64, 64, 8, dace.float32, 1, [("64", "8", "tf32", "tf32")]),
        (64, 64, 32, dace.float32, 1, [("64", "8", "tf32", "tf32")] * 4),
    ],
)
def test_codegen_instructions(m, n, k, dtype, warpgroups, expected):
    """The instructions cover every subtile, N split (at most 256 wide) and K step of a tile."""
    sdfg = mma_tile_sdfg(m, n, k, dtype=dtype, warpgroups=warpgroups)
    cuda, frame = cuda_code(sdfg)
    assert wgmma_instructions(cuda) == expected
    span = k * dtype.bytes
    assert frame.count(f"CU_TENSOR_MAP_SWIZZLE_{span}B") == 2
    assert f"__align__({8 * span})" in cuda


def test_instruction_n_splits():
    """A tile wider than one instruction (N > 256) is covered by several."""
    assert common.instruction_n_splits(64) == [(0, 64)]
    assert common.instruction_n_splits(384) == [(0, 256), (256, 128)]
    assert common.instruction_n_splits(512) == [(0, 256), (256, 256)]


def test_codegen_a_in_registers():
    """With A in registers, the instruction takes four A registers instead of a descriptor."""
    sdfg = mma_tile_sdfg(64, 64, 32, a_in_registers=True)
    cuda, frame = cuda_code(sdfg)
    assert len(wgmma_instructions(cuda)) == 2
    assert "make_smem_desc<64>(_a" not in cuda and cuda.count("make_smem_desc<64>(_b") == 2
    assert cuda.count("reinterpret_cast<const uint32_t *>(_a)[__i]") == 1
    assert cuda.count("__a_regs[") >= 8
    assert "dace::cuda::wgmma::a_coord<8>" in cuda


def test_codegen_synchronous():
    """A synchronous MMA waits inside its own expansion; no MMAWait is placed."""
    sdfg = mma_tile_sdfg(64, 64, 64, asynchronous=False)
    cuda, _ = cuda_code(sdfg)
    assert cuda.count("dace::cuda::wgmma::wait_group<0>();") == 1
    assert cuda.index("dace::cuda::wgmma::commit_group();") < cuda.index("dace::cuda::wgmma::wait_group<0>();")
    assert "mma_wait" not in cuda


def test_codegen_pure():
    """The reference implementation reads the swizzled tiles element-wise and needs no sm_90a instruction."""
    sdfg = mma_tile_sdfg(64, 64, 64, implementation="pure")
    for node, _ in mma_nodes(sdfg):
        node.swizzle_a = node.swizzle_b = MemorySwizzle.B128  # Same tiles as the wgmma implementation reads
    cuda, frame = cuda_code(sdfg)
    assert not wgmma_instructions(cuda)
    assert "dace::cuda::wgmma::swizzled_offset<128, dace::float16>" in cuda
    assert frame.count("CU_TENSOR_MAP_SWIZZLE_128B") == 2


# Correctness (GPU)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "m, n, k, dtype, warpgroups",
    [
        (64, 64, 16, dace.float16, 1),
        (64, 8, 64, dace.float16, 1),
        (64, 128, 64, dace.float16, 1),
        (64, 256, 32, dace.float16, 1),
        (128, 64, 64, dace.float16, 1),
        (128, 128, 64, dace.float16, 2),
        (64, 64, 8, dace.float32, 1),
        (64, 128, 32, dace.float32, 1),
        (128, 64, 16, dace.float32, 2),
    ],
)
@pytest.mark.parametrize("a_in_registers", [False, True])
def test_wgmma_tile(m, n, k, dtype, warpgroups, a_in_registers):
    """Warpgroup MMA on single K-step tiles matches numpy, over a grid with partial tiles at the edges."""
    cp = require_wgmma()
    sdfg = mma_tile_sdfg(m, n, k, dtype=dtype, warpgroups=warpgroups, a_in_registers=a_in_registers)
    M, N = 2 * m + 24, 2 * n + 8
    a, bt, expected = operands(cp, M, N, k, dtype)
    c = cp.zeros((M, N), dtype=cp.float32)
    with hopper():
        sdfg(A=a, Bt=bt, C=c, M=M, N=N)
    np.testing.assert_array_equal(cp.asnumpy(c), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype, k", [(dace.float16, 64), (dace.float32, 32)])
@pytest.mark.parametrize("a_in_registers", [False, True])
def test_pure_tile(dtype, k, a_in_registers):
    """The reference implementation, on the same swizzled tiles and fragments as warpgroup MMA, matches numpy."""
    cp = require_memory_engine()
    sdfg = mma_tile_sdfg(64, 64, k, dtype=dtype, implementation="pure", a_in_registers=a_in_registers)
    for node, _ in mma_nodes(sdfg):
        node.swizzle_b = common.wgmma_swizzle_for(k, dtype)
        if not a_in_registers:
            node.swizzle_a = node.swizzle_b
    for frag in (n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, MMAFragmentCopy)):
        if frag.role == FragmentRole.A:
            frag.swizzle = common.wgmma_swizzle_for(k, dtype)
            # The configuration pass leaves the A tile alone (it is not an MMA operand), so its memory engine copy
            # must write the layout that the fragment copy reads
            for copy, _ in sdfg.all_nodes_recursive():
                if isinstance(copy, CopyLibraryNode) and copy.label == "tma_a_tile":
                    copy.swizzle = frag.swizzle
    M, N = 136, 72
    a, bt, expected = operands(cp, M, N, k, dtype)
    c = cp.zeros((M, N), dtype=cp.float32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        sdfg(A=a, Bt=bt, C=c, M=M, N=N)
    np.testing.assert_array_equal(cp.asnumpy(c), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_wgmma_tile_both_code_generators(implementation):
    cp = require_wgmma()
    sdfg = mma_tile_sdfg(64, 64, 64)
    sdfg.name += f"_{implementation}"
    a, bt, expected = operands(cp, 64, 64, 64, dace.float16)
    c = cp.zeros((64, 64), dtype=cp.float32)
    with hopper(implementation):
        sdfg(A=a, Bt=bt, C=c, M=64, N=64)
    np.testing.assert_array_equal(cp.asnumpy(c), expected)


@pytest.mark.gpu
def test_wgmma_tf32_random():
    """tf32 keeps 10 mantissa bits: random fp32 operands match numpy within tf32 precision."""
    cp = require_wgmma()
    sdfg = mma_tile_sdfg(64, 64, 32, dtype=dace.float32)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((64, 32), dtype=np.float32)
    bt = rng.standard_normal((64, 32), dtype=np.float32)
    c = cp.zeros((64, 64), dtype=cp.float32)
    with hopper():
        sdfg(A=cp.asarray(a), Bt=cp.asarray(bt), C=c, M=64, N=64)
    np.testing.assert_allclose(cp.asnumpy(c), a @ bt.T, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    test_validation_rejects_unsupported_type()
    test_validation_requires_threadblock_map()
    test_wgmma_requires_sm90a()
    test_wgmma_rejects_k_not_one_swizzle_span()
    test_serialization_round_trip()
    for impl in IMPLEMENTATIONS:
        test_codegen_single_tile(impl)
    test_codegen_instructions(64, 256, 32, dace.float16, 1, [("256", "16", "f16", "f16")] * 2)
    test_instruction_n_splits()
    test_codegen_a_in_registers()
    test_codegen_synchronous()
    test_codegen_pure()
    test_wgmma_tile(64, 128, 64, dace.float16, 1, False)
    test_wgmma_tile(64, 128, 64, dace.float16, 1, True)
    test_pure_tile(dace.float16, 64, False)
    for impl in IMPLEMENTATIONS:
        test_wgmma_tile_both_code_generators(impl)
    test_wgmma_tf32_random()
