# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``MMA`` library node: a block-collective matrix multiply-accumulate on a tile, with Hopper warpgroup MMA."""

from dataclasses import dataclass

from dace import SDFG, SDFGState, dtypes, library, nodes, properties
from dace.libraries.standard.nodes.copy.common import MemorySwizzle
from dace.libraries.standard.nodes.mma import common


@dataclass
class MMAOperands:
    """The validated operands of an ``MMA`` node."""

    m: int
    n: int
    k: int
    dtype: dtypes.typeclass
    """Type of ``A`` and ``B``."""
    block_threads: int
    a_in_registers: bool
    """Whether ``A`` is an A fragment (else a ``GPU_Shared`` tile)."""
    swizzle_a: MemorySwizzle | None
    """Layout of the ``A`` tile (None for an A fragment)."""
    swizzle_b: MemorySwizzle

    @property
    def itype(self) -> common.InputType:
        return common.INPUT_TYPES[self.dtype]

    @property
    def fragments(self) -> int:
        """Number of 64-row fragments per warpgroup."""
        return common.fragments_per_warpgroup(self.m, self.block_threads)

    @property
    def k_steps(self) -> int:
        return self.k // self.itype.k_step


def mma_operands(node: "MMA", state: SDFGState, wgmma: bool) -> tuple[MMAOperands | None, str | None]:
    """Validate ``node`` and resolve its operands.

    :param node: The MMA node.
    :param state: The state holding ``node``.
    :param wgmma: Also require what the warpgroup MMA instructions need (swizzled operands, ``sm_90a``).
    :return: ``(operands, None)`` if ``node`` can expand, ``(None, reason)`` otherwise.
    """
    raise NotImplementedError


@library.node
class MMA(nodes.LibraryNode):
    """``C[M, N] += A[M, K] @ B[K, N]`` on one tile, computed by every thread of the thread block together.

    ``C`` is an accumulator fragment (``_cin`` and ``_c`` connect to the same per-thread ``Register`` array), ``B`` a
    K-major ``[N, K]`` tile in ``GPU_Shared`` memory, and ``A`` a ``[M, K]`` tile in ``GPU_Shared`` memory or an A
    fragment.
    """

    shape = properties.ListProperty(element_type=int, default=[64, 64, 16], desc="Tile shape [M, N, K].")
    swizzle_a = properties.EnumProperty(
        dtype=MemorySwizzle,
        default=None,
        allow_none=True,
        desc="Layout of the shared A tile.",
    )
    swizzle_b = properties.EnumProperty(
        dtype=MemorySwizzle, default=None, allow_none=True, desc="Layout of the shared B tile, like ``swizzle_a``."
    )
    asynchronous = properties.Property(
        dtype=bool,
        default=True,
        category="Scheduling",
        desc="Let the warpgroup MMA only issue its instructions. ``InsertAsyncWaits`` places the ``MMAWait`` before "
        "the fragment is read or the operands are overwritten. Without that wait, the MMA waits for itself.",
    )
    wait_placed = properties.Property(
        dtype=bool, default=False, desc="Set by ``InsertAsyncWaits`` once it placed the waits of this MMA."
    )
    proxy_fence = properties.Property(
        dtype=bool,
        default=True,
        desc="Fence and synchronize the block before the MMA, which makes shared operands written by threads visible "
        "to the warpgroup MMA.",
    )

    def __init__(
        self,
        name: str,
        shape: tuple[int, int, int] = (64, 64, 16),
        swizzle_a: MemorySwizzle | None = None,
        swizzle_b: MemorySwizzle | None = None,
        asynchronous: bool = True,
        **kwargs,
    ):
        super().__init__(
            name,
            inputs={common.A_CONNECTOR, common.B_CONNECTOR, common.C_INPUT_CONNECTOR},
            outputs={common.C_OUTPUT_CONNECTOR},
            **kwargs,
        )
        self.shape = list(shape)
        self.swizzle_a = swizzle_a
        self.swizzle_b = swizzle_b
        self.asynchronous = asynchronous

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        _, reason = mma_operands(self, state, wgmma=False)
        if reason is not None:
            raise ValueError(f"MMA {self.label}: {reason}")

    def has_side_effects(self, sdfg: SDFG) -> bool:
        return True
