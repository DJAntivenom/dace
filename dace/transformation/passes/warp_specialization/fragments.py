# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The groups of ``MMA`` and ``MMAFragmentCopy`` nodes of a warp-specialized region, and the size of their fragments.

The nodes that share register fragments, directly or through other fragments (also through nested SDFGs), form a
group: they must all act on the same warpgroups. ``LowerWarpSpecialization`` makes every group that reaches into a
marked loop act on the consumer warpgroups. If the user set no count on the group, the pass sets it and resizes the
fragments, which were sized for another count. What else accesses a fragment decides whether that is possible:

==========================================================================  ==========================
Access to the fragment besides ``MMA`` nodes                                Resizing
==========================================================================  ==========================
A constant fill node covering the whole fragment                            Resizes the memlet
A partial or indexed memlet, a map, a copy, an interstate edge              Error
Code that receives the whole fragment: a tasklet or another library node    Resizes the memlet, warns
==========================================================================  ==========================
"""

import copy
import dataclasses
import warnings

import networkx as nx

import dace
from dace import data, dtypes, nodes, subsets
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.libraries.standard.nodes.mma import common
from dace.libraries.standard.nodes.mma.common import FragmentRole
from dace.libraries.standard.nodes.mma.fragment import MMAFragmentCopy
from dace.libraries.standard.nodes.mma.node import MMA
from dace.sdfg import warp_specialization as ws
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState

#: A register container, identified by its SDFG and name.
Key = tuple[int, str]


class WarpSpecializationError(ValueError):
    """A loop marked for warp specialization cannot be lowered."""


@dataclasses.dataclass
class Container:
    """A register fragment of a group."""

    sdfg: dace.SDFG
    name: str
    elements: int
    """The number of elements it must hold for the consumer warpgroups."""

    @property
    def desc(self) -> data.Array:
        return self.sdfg.arrays[self.name]


@dataclasses.dataclass
class MovedFill:
    """A constant fill of a fragment before the loop, which moves into the consumer branch."""

    state: SDFGState
    fill: FillLibraryNode
    name: str


@dataclasses.dataclass
class GroupPlan:
    """What ``LowerWarpSpecialization`` sets on the MMA groups of a marked loop, computed before it changes anything."""

    nodes: list[nodes.LibraryNode]
    """Every ``MMA`` and ``MMAFragmentCopy`` of the groups."""
    containers: list[Container]
    """Every fragment of the groups, with its size for the consumers."""
    resized_edges: list[tuple[SDFGState, object]]
    """The edges whose memlets cover a fragment that is resized."""
    warpgroups: int
    first_warpgroup: int
    moved_fills: list[MovedFill] = dataclasses.field(default_factory=list)
    """Constant fills of fragments that cross the region, which move to the start of the consumer branch."""

    def size(self, sdfg: dace.SDFG, name: str) -> int | None:
        """The number of elements of fragment ``name`` of ``sdfg`` after the plan is applied, or None if it is not a
        fragment of the groups."""
        for container in self.containers:
            if container.sdfg is sdfg and container.name == name:
                return container.elements
        return None

    def move_fills(self, branch: ControlFlowRegion, consumer: LoopRegion) -> None:
        """Move the fills of ``moved_fills`` into a new state of the consumer ``branch``, right before its loop
        ``consumer`` (after the branch switched to its register budget). A fragment initialized by all threads before
        the region would cross the small register budget of the producer, and ``ptxas`` would keep it in local
        memory, also in the consumer loop. Call after :meth:`apply`."""
        if not self.moved_fills:
            return
        state = branch.add_state_before(
            consumer, f"{branch.label}_fragment_init", is_start_block=branch.start_block is consumer
        )
        for moved in self.moved_fills:
            (edge,) = [e for e in moved.state.out_edges(moved.fill) if not e.data.is_empty()]
            access = edge.dst
            memlet = copy.deepcopy(edge.data)
            moved.state.remove_node(moved.fill)
            if moved.state.degree(access) == 0:
                moved.state.remove_node(access)
            state.add_node(moved.fill)
            state.add_edge(moved.fill, edge.src_conn, state.add_access(moved.name), edge.dst_conn, memlet)

    def apply(self) -> None:
        """Set the warpgroups of every node and resize the fragments."""
        for node in self.nodes:
            node.warpgroups = self.warpgroups
            node.first_warpgroup = self.first_warpgroup
        old = {}
        for container in self.containers:
            desc = container.desc
            if desc.total_size != container.elements:
                old[(id(container.sdfg), container.name)] = desc.total_size
                desc.set_shape((container.elements,), strides=(1,), total_size=container.elements, offset=(0,))
        for state, edge in self.resized_edges:
            if (id(state.sdfg), edge.data.data) not in old:
                continue
            elements = self.size(state.sdfg, edge.data.data)
            edge.data.subset = subsets.Range([(0, elements - 1, 1)])
            edge.data.volume = elements


class _UnionFind:
    def __init__(self):
        self.parent: dict[Key, Key] = {}

    def find(self, key: Key) -> Key:
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a: Key, b: Key) -> None:
        self.parent[self.find(a)] = self.find(b)


def _is_register(sdfg: dace.SDFG, name: str) -> bool:
    desc = sdfg.arrays.get(name)
    return isinstance(desc, data.Array) and desc.storage == dtypes.StorageType.Register


def _fragments(node: nodes.LibraryNode, state: SDFGState, warpgroups: int) -> list[tuple[str, int]]:
    """The register fragments ``node`` accesses, with the number of elements each holds for ``warpgroups``."""
    sdfg = state.sdfg
    threads = warpgroups * common.WARPGROUP_THREADS
    found = []
    if isinstance(node, MMA):
        m, n, k = (int(s) for s in node.shape)
        for conn, out in ((common.C_INPUT_CONNECTOR, False), (common.C_OUTPUT_CONNECTOR, True)):
            edge = common.edge_of(state, node, conn, out)
            if edge is not None and not edge.data.is_empty() and _is_register(sdfg, edge.data.data):
                found.append((edge.data.data, common.accumulator_elements(m, n, threads)))
        edge = common.edge_of(state, node, common.A_CONNECTOR)
        if edge is not None and not edge.data.is_empty() and _is_register(sdfg, edge.data.data):
            dtype = sdfg.arrays[edge.data.data].dtype
            if common.input_type(dtype) is not None:
                found.append((edge.data.data, common.a_fragment_elements(m, k, dtype, threads)))
    elif isinstance(node, MMAFragmentCopy):
        rows, cols = (int(s) for s in node.shape)
        edges = [
            common.edge_of(state, node, common.FRAGMENT_INPUT_CONNECTOR),
            common.edge_of(state, node, common.FRAGMENT_OUTPUT_CONNECTOR, True),
        ]
        edges = [e for e in edges if e is not None and not e.data.is_empty()]
        frag = [e for e in edges if _is_register(sdfg, e.data.data)]
        tile = [e for e in edges if not _is_register(sdfg, e.data.data)]
        if len(frag) == 1 and len(tile) == 1:
            if FragmentRole(node.role) == FragmentRole.ACCUMULATOR:
                found.append((frag[0].data.data, common.accumulator_elements(rows, cols, threads)))
            else:
                dtype = sdfg.arrays[tile[0].data.data].dtype
                if common.input_type(dtype) is not None:
                    found.append((frag[0].data.data, common.a_fragment_elements(rows, cols, dtype, threads)))
    return found


def _node_in_loop(state: SDFGState, loop: LoopRegion) -> bool:
    block = state
    while block is not None:
        if block is loop:
            return True
        if isinstance(block, dace.SDFG):
            block = block.parent
        else:
            block = block.parent_graph
    return False


def plan_groups(
    loop: LoopRegion, kstate: SDFGState, entry: nodes.MapEntry, warpgroups: int, first_warpgroup: int
) -> GroupPlan:
    """Find the MMA groups that reach into ``loop`` and plan their warpgroups and fragment sizes.

    :param loop: The loop marked for warp specialization.
    :param kstate: The state holding the kernel.
    :param entry: The kernel map entry.
    :param warpgroups: The number of consumer warpgroups.
    :param first_warpgroup: The first consumer warpgroup.
    :raises WarpSpecializationError: If a group cannot act on the consumer warpgroups.
    """
    uf = _UnionFind()
    sdfgs: dict[int, dace.SDFG] = {}
    members: list[tuple[nodes.LibraryNode, SDFGState, list[tuple[str, int]]]] = []
    for node, state in ws.kernel_nodes(kstate, entry):
        sdfgs[id(state.sdfg)] = state.sdfg
        if isinstance(node, nodes.NestedSDFG):
            sdfgs[id(node.sdfg)] = node.sdfg
            for edge in [*state.in_edges(node), *state.out_edges(node)]:
                if edge.data.is_empty() or not _is_register(state.sdfg, edge.data.data):
                    continue
                connector = edge.dst_conn if edge.dst is node else edge.src_conn
                uf.union((id(state.sdfg), edge.data.data), (id(node.sdfg), connector))
        elif isinstance(node, (MMA, MMAFragmentCopy)):
            frags = _fragments(node, state, warpgroups)
            members.append((node, state, frags))
            keys = [(id(state.sdfg), name) for name, _ in frags]
            for key in keys[1:]:
                uf.union(keys[0], key)

    # The groups (by root) with a node inside the loop
    inside = {
        uf.find((id(state.sdfg), name))
        for node, state, frags in members
        if _node_in_loop(state, loop)
        for name, _ in frags
    }
    group_nodes = [(n, s, f) for n, s, f in members if any(uf.find((id(s.sdfg), name)) in inside for name, _ in f)]

    # Rows must split into 64-row fragments of every consumer warpgroup
    for node, _, _ in group_nodes:
        rows = int(node.shape[0])
        if rows % (common.FRAGMENT_ROWS * warpgroups):
            raise WarpSpecializationError(
                f"{node.label}: M ({rows}) must be a multiple of 64 rows per consumer warpgroup "
                f"({common.FRAGMENT_ROWS * warpgroups} for {warpgroups} consumer warpgroups)"
            )

    # A count set by the user holds for the whole group and matches the consumers
    user_set = [n for n, _, _ in group_nodes if n.warpgroups is not None]
    if user_set:
        unset = [n.label for n, _, _ in group_nodes if n.warpgroups is None]
        if unset:
            raise WarpSpecializationError(
                f"warpgroups is set on {user_set[0].label} but not on {', '.join(unset)}, which share its fragments"
            )
        wrong = [n.label for n in user_set if n.warpgroups != warpgroups]
        if wrong:
            raise WarpSpecializationError(
                f"warpgroups of {', '.join(wrong)} must equal the number of consumer warpgroups ({warpgroups})"
            )

    # Fragment sizes: every node must agree on the size of a fragment
    sizes: dict[Key, int] = {}
    for node, state, frags in group_nodes:
        for name, elements in frags:
            key = (id(state.sdfg), name)
            if sizes.setdefault(key, elements) != elements:
                raise WarpSpecializationError(f"the nodes using fragment {name} disagree on its size")
    # Fragments reached only through nested SDFGs take the size of the fragment they are passed from
    for key in list(uf.parent):
        if uf.find(key) in inside and key not in sizes:
            peers = [size for other, size in sizes.items() if uf.find(other) == uf.find(key)]
            if peers:
                sizes[key] = peers[0]

    containers = [Container(sdfgs[sid], name, elements) for (sid, name), elements in sizes.items()]
    resized_edges = []
    if not user_set:
        for container in containers:
            resized_edges += _resizable_edges(container, loop)
    else:
        for container in containers:
            if container.desc.total_size != container.elements:
                raise WarpSpecializationError(
                    f"fragment {container.name} holds {container.desc.total_size} elements, but {container.elements} "
                    f"for the {warpgroups} warpgroups set on its nodes"
                )
    moved = _movable_fills(containers, loop)
    _warn_crossing_writers(containers, loop, moved)
    return GroupPlan([n for n, _, _ in group_nodes], containers, resized_edges, warpgroups, first_warpgroup, moved)


def _precedes(state: SDFGState, loop: LoopRegion) -> bool:
    """Whether ``state`` runs before ``loop``, in the region of ``loop``."""
    parent = loop.parent_graph
    return state.parent_graph is parent and state is not loop and nx.has_path(parent.nx, state, loop)


def _movable_fills(containers: list[Container], loop: LoopRegion) -> list[MovedFill]:
    """The constant fills of fragments that cross ``loop`` and can move into its consumer branch: in the region of the
    loop, before it, covering the whole fragment, its only writer outside the loop, and only ``MMA`` and
    ``MMAFragmentCopy`` nodes, which skip the threads outside their group, read the fragment outside the loop. So
    no thread outside the consumers can observe that the fill moved."""
    moved = []
    for container in containers:
        if container.sdfg is not loop.sdfg:
            continue
        fills, others = [], False
        for state in container.sdfg.states():
            if _node_in_loop(state, loop):
                continue
            for node in state.data_nodes():
                if node.data != container.name:
                    continue
                for edge in state.in_edges(node):
                    if edge.data.is_empty():
                        continue
                    if isinstance(edge.src, FillLibraryNode) and edge.src.value_edge(state) is None:
                        fills.append((state, edge.src))
                    else:
                        others = True
                for edge in state.out_edges(node):
                    if not edge.data.is_empty() and not isinstance(edge.dst, (MMA, MMAFragmentCopy)):
                        others = True
        if others or len(fills) != 1:
            continue
        state, fill = fills[0]
        if any(not e.data.is_empty() for e in state.in_edges(fill)) or not _precedes(state, loop):
            continue
        moved.append(MovedFill(state, fill, container.name))
    return moved


def _resizable_edges(container: Container, loop: LoopRegion) -> list[tuple[SDFGState, object]]:
    """The edges accessing ``container``, whose memlets follow when it is resized.

    :raises WarpSpecializationError: If an access states a size or index of the fragment.
    """
    sdfg, name, desc = container.sdfg, container.name, container.desc
    old = desc.total_size
    if old == container.elements:
        return []
    if len(desc.shape) != 1:
        raise WarpSpecializationError(f"fragment {name} must be one-dimensional to be resized")
    whole = subsets.Range([(0, old - 1, 1)])
    for edge in sdfg.all_interstate_edges(recursive=False):
        if name in edge.data.free_symbols:
            raise WarpSpecializationError(f"fragment {name} is accessed on an interstate edge, so it cannot be resized")
    edges = []
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.is_empty() or edge.data.data != name:
                continue
            src, dst = edge.src, edge.dst
            user = dst if isinstance(src, nodes.AccessNode) and src.data == name else src
            what = f"{user.label}" if hasattr(user, "label") else str(user)
            if isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode):
                raise WarpSpecializationError(
                    f"fragment {name} is copied ({src.data} -> {dst.data}), so it cannot be resized"
                )
            if isinstance(user, (nodes.EntryNode, nodes.ExitNode)):
                raise WarpSpecializationError(f"fragment {name} is accessed in map {what}, so it cannot be resized")
            if edge.data.subset != whole or edge.data.other_subset is not None:
                raise WarpSpecializationError(
                    f"{what} accesses {edge.data} of fragment {name}, not the whole fragment, so it cannot be resized"
                )
            if isinstance(user, (MMA, MMAFragmentCopy, nodes.NestedSDFG)):
                pass
            elif isinstance(user, FillLibraryNode):
                pass  # The fill follows its memlet
            elif isinstance(user, (nodes.Tasklet, nodes.LibraryNode)):
                warnings.warn(
                    f"{what} receives fragment {name}, which LowerWarpSpecialization resizes from {old} to "
                    f"{container.elements} elements for the consumer warpgroups. Code that depends on its size must "
                    "follow (use a fill node to initialize fragments)."
                )
            else:
                raise WarpSpecializationError(f"{what} accesses fragment {name}, so it cannot be resized")
            edges.append((state, edge))
    return edges


def _warn_crossing_writers(containers: list[Container], loop: LoopRegion, moved: list[MovedFill]) -> None:
    """Warn about fragments that cross the warp-specialized region and are written before it by anything else than an
    ``MMA`` node or a constant fill that moves into the consumers: their values also cross the small register budget
    of the producer, where ``ptxas`` spills them."""
    moved_names = {(id(m.state.sdfg), m.name) for m in moved}
    for container in containers:
        if (id(container.sdfg), container.name) in moved_names:
            continue
        for state in container.sdfg.states():
            if _node_in_loop(state, loop):
                continue
            for node in state.data_nodes():
                if node.data != container.name:
                    continue
                for edge in state.in_edges(node):
                    writer = edge.src
                    if edge.data.is_empty() or isinstance(writer, (MMA, MMAFragmentCopy, nodes.NestedSDFG)):
                        continue
                    warnings.warn(
                        f"{writer} writes fragment {container.name} outside the warp-specialized loop {loop.label}. "
                        "Its values cross the register budget of the producer, which may spill them. Prefer a "
                        "constant fill or initializing it in the consumers."
                    )
