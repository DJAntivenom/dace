# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace.library
from dace.libraries.standard.environments.cuda import CUDA


@dace.library.environment
class WarpgroupMMA:
    """Warpgroup MMA (wgmma) device helpers: fragment layouts, swizzling, shared memory descriptors and fences."""

    cmake_minimum_version = None
    cmake_packages = []
    cmake_variables = {}
    cmake_includes = []
    cmake_libraries = []
    cmake_compile_flags = []
    cmake_link_flags = []
    cmake_files = []

    headers = {"cuda": ["dace/cuda/wgmma.cuh"]}
    state_fields = []
    init_code = ""
    finalize_code = ""
    dependencies = [CUDA]
