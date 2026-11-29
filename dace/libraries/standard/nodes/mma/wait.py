# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``MMAWait`` library node: wait for asynchronous warpgroup MMA operations to complete."""

from dace import SDFG, SDFGState, dtypes, library, nodes, properties
from dace.libraries.standard.environments.wgmma import WarpgroupMMA
from dace.libraries.standard.nodes.mma import common
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandMMAWaitNative(ExpandTransformation):
    """``wgmma.wait_group.sync.aligned``: the accumulator fragment passing through is fenced, so the compiler does
    not move its reads before the wait."""

    environments = [WarpgroupMMA]

    @staticmethod
    def expansion(node: "MMAWait", parent_state: SDFGState, parent_sdfg: SDFG) -> nodes.Tasklet:
        reason = common.block_level_reason(parent_sdfg, parent_state, node)
        if reason is not None:
            raise ValueError(f"Cannot expand {node.label}: {reason}")
        in_edge = common.edge_of(parent_state, node, common.FRAGMENT_INPUT_CONNECTOR)
        out_edge = common.edge_of(parent_state, node, common.FRAGMENT_OUTPUT_CONNECTOR, out=True)
        inputs, outputs = {}, {}
        lines = [f"dace::cuda::wgmma::wait_group<{node.pending}>();"]
        if out_edge is not None:
            if in_edge is None or in_edge.data.data != out_edge.data.data:
                raise ValueError(f"{node.label}: _in and _out must pass the same fragment through")
            elements = parent_sdfg.arrays[out_edge.data.data].total_size
            ptr = dtypes.pointer(common.ACCUMULATOR_TYPE)
            inputs[common.FRAGMENT_INPUT_CONNECTOR] = ptr
            outputs[common.FRAGMENT_OUTPUT_CONNECTOR] = ptr
            lines += [
                "DACE_UNROLL",
                f"for (int __i = 0; __i < {elements}; ++__i) "
                f"dace::cuda::wgmma::fence_operand({common.FRAGMENT_OUTPUT_CONNECTOR}[__i]);",
            ]
        code = "#ifdef DACE_WGMMA_ENABLED\n" + "\n".join(lines) + "\n#endif"
        return nodes.Tasklet(node.label, inputs, outputs, code, language=dtypes.Language.CPP, side_effects=True)


@library.node
class MMAWait(nodes.LibraryNode):
    """Every warpgroup waits until at most ``pending`` of its committed warpgroup MMA groups are in flight. Afterwards
    the accumulator fragments of the completed MMAs can be read and their shared operands overwritten.

    The accumulator fragment of an MMA may pass through ``_in`` -> ``_out`` (same container), which orders its readers
    after the wait. ``InsertAsyncWaits`` places these nodes.
    """

    implementations = {"native": ExpandMMAWaitNative}
    default_implementation = "native"

    pending = properties.Property(dtype=int, default=0, desc="Committed MMA groups that may still be in flight.")

    def __init__(self, name: str, pending: int = 0, fragment: bool = False, **kwargs):
        """
        :param name: Node label.
        :param pending: Committed MMA groups that may still be in flight.
        :param fragment: Pass an accumulator fragment through ``_in`` -> ``_out``.
        """
        inputs = {common.FRAGMENT_INPUT_CONNECTOR} if fragment else set()
        outputs = {common.FRAGMENT_OUTPUT_CONNECTOR} if fragment else set()
        super().__init__(name, inputs=inputs, outputs=outputs, **kwargs)
        self.pending = pending

    def has_side_effects(self, sdfg: SDFG) -> bool:
        return True
