# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The thread index of a ``GPU_Warp`` map, which the experimental CUDA backend reads through
``dace::cuda::linear_thread_index``."""

import pytest

import dace


def _warp_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("warp_thread_index")
    sdfg.add_array("A", [64], dace.float32, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    kernel_entry, kernel_exit = state.add_map("kernel", {"b": "0:2"}, schedule=dace.ScheduleType.GPU_Device)
    block_entry, block_exit = state.add_map(
        "block", {"tx": "0:32", "ty": "0:4"}, schedule=dace.ScheduleType.GPU_ThreadBlock
    )
    warp_entry, warp_exit = state.add_map("warps", {"w": "0:4"}, schedule=dace.ScheduleType.GPU_Warp)
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = w")
    state.add_memlet_path(kernel_entry, block_entry, warp_entry, tasklet, memlet=dace.Memlet())
    state.add_memlet_path(
        tasklet,
        warp_exit,
        block_exit,
        kernel_exit,
        state.add_write("A"),
        src_conn="o",
        memlet=dace.Memlet("A[b * 32 + w]"),
    )
    return sdfg


@pytest.mark.new_gpu_codegen_only
def test_constant_block_uses_template_overload():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        (code,) = [o.clean_code for o in _warp_sdfg().generate_code() if o.language == "cu"]
    assert "dace::cuda::linear_thread_index<4, 32, 1>()) / 32" in code


if __name__ == "__main__":
    test_constant_block_uses_template_overload()
