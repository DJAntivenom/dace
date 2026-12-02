# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lay out the shared memory operands of ``MMA`` nodes as warpgroup MMA reads them.

Warpgroup MMA reads its ``A`` and ``B`` tiles from shared memory in a swizzled layout, which the memory engine (TMA)
copies filling the tiles must produce. For every ``MMA`` node this pass

- resolves the layout (``swizzle_a`` / ``swizzle_b``) of each shared operand: the one set on the node, else the one
  its implementation needs (the swizzle whose span is a row of ``K`` elements for ``wgmma``, none for ``pure``).
- sets that ``swizzle`` on every memory engine copy writing the operand's container, anywhere in the SDFG, and checks
  that the copy can produce it (e.g., its box rows fit into the swizzle span).
- aligns the container to a swizzle atom (``alignment``), which only these containers get.
- clears ``proxy_fence`` if only memory engine copies write the operands, so the MMA needs no fence and block barrier
  to see them (the copies complete on mbarriers, which order the async proxy).

An operand also written by something else (e.g., a tasklet) keeps the fence. Such a writer must produce the swizzled
layout itself, so its swizzle must be set explicitly on the ``MMA`` node.

Runs after the copies are explicit and their implementations chosen, and before ``InsertAsyncWaits``, whose slot
alignment check reads the swizzle of the copies.
"""

from typing import Any

from dace import SDFG, SDFGState, dtypes, properties
from dace.libraries.standard.nodes.copy.common import (
    MemorySwizzle,
    memory_engine_geometry,
    required_shared_alignment,
)
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.mma import common
from dace.libraries.standard.nodes.mma.node import MMA, resolved_swizzle
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


@properties.make_properties
@transformation.explicit_cf_compatible
class ConfigureMMAOperands(ppl.Pass):
    """Set the swizzle of the memory engine copies filling the shared operands of ``MMA`` nodes, align the operand
    containers and decide whether the MMAs need a proxy fence."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        :param sdfg: The SDFG to configure, nested SDFGs included.
        :return: The number of MMA nodes configured, or None if there are none.
        :raises ValueError: If a writer of an operand cannot produce the layout the MMA needs.
        """
        count = 0
        for node, state in sdfg.all_nodes_recursive():
            if isinstance(node, MMA):
                configure_mma(node, state)
                count += 1
        return count or None


def configure_mma(node: MMA, state: SDFGState) -> None:
    """Configure the shared operands of ``node`` and the copies writing them (see the module documentation).

    :param node: The MMA node.
    :param state: The state holding ``node``.
    """
    sdfg = state.sdfg
    if len(node.shape) != 3:
        return  # Validation reports it
    k = int(node.shape[2])
    wgmma = node.implementation in (None, "wgmma")
    proxy_fence = False
    for conn, attr in ((common.A_CONNECTOR, "swizzle_a"), (common.B_CONNECTOR, "swizzle_b")):
        edge = common.edge_of(state, node, conn)
        if edge is None or edge.data.is_empty():
            continue
        desc = sdfg.arrays[edge.data.data]
        if desc.storage != dtypes.StorageType.GPU_Shared:
            continue  # A fragment
        explicit = getattr(node, attr) is not None
        swizzle = resolved_swizzle(getattr(node, attr), k, desc.dtype, wgmma)
        owner, name = outer_container(sdfg, state, edge)
        for wsdfg, wstate, writer in container_writers(owner, name):
            if isinstance(writer, CopyLibraryNode) and writer.implementation == "MemoryEngineBulk":
                _set_copy_swizzle(writer, wstate, swizzle, node)
            else:
                proxy_fence = True
                if swizzle != MemorySwizzle.NONE and not explicit:
                    raise ValueError(
                        f"MMA {node.label}: {name} needs the {swizzle.value} swizzled layout, but {writer} in "
                        f"{wstate} is not a memory engine copy. Set {attr} on the MMA if it writes that layout."
                    )
        setattr(node, attr, swizzle)
        owner_desc = owner.arrays[name]
        if swizzle != MemorySwizzle.NONE:
            owner_desc.alignment = max(owner_desc.alignment, required_shared_alignment(swizzle))
    node.proxy_fence = proxy_fence


def _set_copy_swizzle(copy: CopyLibraryNode, state: SDFGState, swizzle: MemorySwizzle, mma: MMA) -> None:
    """Make the memory engine copy ``copy`` write the ``swizzle`` layout, or raise if it cannot."""
    current = MemorySwizzle(copy.swizzle)
    if current not in (MemorySwizzle.NONE, swizzle):
        raise ValueError(
            f"MMA {mma.label}: {copy} already writes its tile with a {current.value} swizzle, not {swizzle.value}"
        )
    _, reason = memory_engine_geometry(copy, state, swizzle)
    if reason is not None:
        raise ValueError(f"MMA {mma.label}: {copy} cannot write the {swizzle.value} swizzled layout: {reason}")
    copy.swizzle = swizzle


def outer_container(sdfg: SDFG, state: SDFGState, edge) -> tuple[SDFG, str]:
    """The SDFG owning the container ``edge`` reads, and its name there: a non-transient array of a nested SDFG is
    followed out to the container connected to the nested SDFG node.

    :param sdfg: The SDFG holding ``state``.
    :param state: The state holding ``edge``.
    :param edge: An edge reading the container.
    """
    name, desc = common.outer_desc(state, edge)
    while not desc.transient and sdfg.parent_nsdfg_node is not None:
        nsdfg_node, parent_state = sdfg.parent_nsdfg_node, sdfg.parent
        outer = next(
            (e for e in parent_state.in_edges(nsdfg_node) if e.dst_conn == name),
            None,
        ) or next((e for e in parent_state.out_edges(nsdfg_node) if e.src_conn == name), None)
        if outer is None or outer.data.is_empty():
            break
        sdfg = parent_state.sdfg
        name = outer.data.data
        desc = sdfg.arrays[name]
    return sdfg, name


def container_writers(sdfg: SDFG, name: str) -> list[tuple[SDFG, SDFGState, nodes.Node]]:
    """Every node writing the container ``name`` of ``sdfg``, looking into nested SDFGs that write it.

    :return: ``(sdfg, state, writer)`` triples.
    """
    writers = []
    for state in sdfg.states():
        for an in state.data_nodes():
            if an.data != name:
                continue
            for edge in state.in_edges(an):
                if edge.data.is_empty():
                    continue
                first = state.memlet_path(edge)[0]
                src = first.src
                if isinstance(src, nodes.NestedSDFG):
                    inner = first.src_conn
                    if inner in src.sdfg.arrays:
                        writers.extend(container_writers(src.sdfg, inner))
                else:
                    writers.append((sdfg, state, src))
    return writers
