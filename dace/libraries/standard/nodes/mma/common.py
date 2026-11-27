# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared pieces of the ``MMA``, ``MMAFragmentCopy`` and ``MMAWait`` library nodes and their expansions.

Imported by the nodes and their expansions, so it must not import any of them.

**Overview** An ``MMA`` node computes ``C[M, N] += A[M, K] @ B[K, N]`` on one tile, collectively by every thread of the
thread block (it sits inside a ``GPU_Device`` map, outside any thread-block map, like a memory engine copy). The block
consists of ``W`` warpgroups of 128 threads. Warpgroup ``g`` computes the ``R = M / (64 W)`` fragments of 64 rows
``(g R + s) * 64``, ``s < R``.

``C`` lives in registers as an *accumulator fragment*: a transient per-thread ``Register`` array of ``R * N / 2``
floats, in the layout of the wgmma instructions (see ``dace/cuda/wgmma.cuh``). ``A`` is either a ``GPU_Shared`` tile or
an *A fragment* of ``R * (K / k_step) * e`` elements, ``e`` per instruction step (8 halves for f16, 4 tf32 values).
``B`` is always a ``GPU_Shared`` tile. ``MMAFragmentCopy`` moves fragments from and to tiles.

Shared memory operands are K-major: ``A`` is ``[M, K]`` and ``B`` is stored transposed as ``[N, K]``, both with rows of
exactly ``K`` contiguous elements. For the wgmma instructions, a row is one swizzle span (``K * itemsize`` is 32, 64 or
128 bytes) and the tile is swizzled as the memory engine writes it (``MemorySwizzle``).
"""

from dataclasses import dataclass

from dace import dtypes

A_CONNECTOR = "_a"
"""``A`` operand: a ``GPU_Shared`` ``[M, K]`` tile or an A fragment."""
B_CONNECTOR = "_b"
"""``B`` operand: a ``GPU_Shared`` ``[N, K]`` tile (``B`` transposed, i.e., K-major)."""
C_INPUT_CONNECTOR = "_cin"
"""The accumulator fragment before the MMA."""
C_OUTPUT_CONNECTOR = "_c"
"""The accumulator fragment after the MMA (wired to the same container as ``_cin``)."""

WARPGROUP_THREADS = 128
"""Threads that execute one warpgroup MMA instruction together."""
FRAGMENT_ROWS = 64
"""Rows (M) of the fragment one warpgroup MMA instruction computes."""


@dataclass(frozen=True)
class InputType:
    """How the warpgroup MMA instructions treat one input data type."""

    ptx: str
    """Type in the instruction name."""
    k_step: int
    """K of one instruction."""
    a_elements: int
    """Elements of one instruction step of the A fragment per thread."""


INPUT_TYPES = {
    dtypes.float16: InputType(ptx="f16", k_step=16, a_elements=8),
    # fp32 operands are multiplied as tf32
    dtypes.float32: InputType(ptx="tf32", k_step=8, a_elements=4),
}
"""Supported operand types."""


def input_type(dtype: dtypes.typeclass) -> InputType | None:
    """The instruction properties of operand type ``dtype``, or None if it is not supported."""
    return INPUT_TYPES.get(dtype)


def warpgroups(block_threads: int) -> int:
    """The number of warpgroups of a block of ``block_threads`` threads."""
    return block_threads // WARPGROUP_THREADS


def fragments_per_warpgroup(m: int, block_threads: int) -> int:
    """How many 64-row fragments each warpgroup computes of an ``m``-row tile."""
    return m // (FRAGMENT_ROWS * warpgroups(block_threads))
