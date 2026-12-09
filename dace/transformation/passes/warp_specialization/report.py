# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""What ``LowerWarpSpecialization`` reports about each loop it split, for ``InsertAsyncWaits``."""

import dataclasses

from dace import symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.multiple_buffering.staging_analysis import StagedBuffer


@dataclasses.dataclass
class SpecializedLoop:
    """A loop split into a producer and consumers by ``LowerWarpSpecialization``.

    Tile ``n`` of the loop (its normalized iteration index ``index``) lives in slot ``n % depth`` of every staged
    buffer, in both loops.
    """

    label: str
    """The label of the marked loop."""
    depth: int
    """The number of slots of the staged buffers."""
    conditional: ConditionalBlock
    """The warp-specialized conditional block that replaced the loop."""
    producer_branch: ControlFlowRegion
    consumer_branch: ControlFlowRegion
    producer: LoopRegion
    """The loop of the producer branch, whose body is ``produce``."""
    consumer: LoopRegion
    """The loop of the consumer branch, whose body is ``consume``."""
    produce: ControlFlowRegion
    """Holds the staged copies."""
    consume: ControlFlowRegion
    """Holds the rest of the body."""
    index: symbolic.SymbolicType
    """The normalized iteration index ``n``, the same expression in both loops."""
    staged: list[StagedBuffer]
    first_consumer_warpgroup: int
    consumer_warpgroups: int
