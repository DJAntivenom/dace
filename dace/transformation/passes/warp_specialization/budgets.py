# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Register budgets of the branches of a warp-specialized region.

``setmaxnreg`` moves registers between warpgroups through a per-block pool, whose size is fixed at launch: with the
launch count ``R0`` per thread and ``T`` threads, the budgets must satisfy ``sum(budget * threads) <= R0 * T``.
``ptxas`` does not check this, so the budgets are resolved here:

- ``R0`` is the kernel's ``gpu_maxnreg`` if set, else the largest multiple of 8, at most 256, for which ``R0 * T`` fits
  in an SM.
- The producer gets the least it can work with (``PRODUCER_REGISTERS``, more if its estimate is higher), and the
  consumers share the rest, at most 256 each.

Each branch switches to its budget when it starts and back to ``R0`` when it ends, so code after the region runs with
uniform budgets. Values crossing the region must therefore fit in ``R0``.
"""

import dataclasses
import math

from dace import data, dtypes, nodes
from dace.libraries.standard.environments.warp_specialization import WarpSpecialization
from dace.libraries.standard.nodes.mma import common
from dace.libraries.standard.nodes.mma.node import MMA
from dace.sdfg import warp_specialization as ws
from dace.sdfg.state import ControlFlowRegion, SDFGState
from dace.transformation.passes.warp_specialization.fragments import WarpSpecializationError

#: The default budget of the producer warpgroup, which only issues memory engine loads.
PRODUCER_REGISTERS = 40


@dataclasses.dataclass
class Budgets:
    """The resolved register counts per thread."""

    launch: int
    """``R0``, the count the kernel launches with and every branch returns to."""
    producer: int
    consumer: int


def round_down(value: int) -> int:
    return value // ws.REGISTER_STEP * ws.REGISTER_STEP


def round_up(value: int) -> int:
    return ((value + ws.REGISTER_STEP - 1) // ws.REGISTER_STEP) * ws.REGISTER_STEP


def registers(desc: data.Data, elements: int | None = None) -> int:
    """The 32-bit registers a ``Register`` container takes per thread.

    :param desc: The container.
    :param elements: Its number of elements, if it differs from the descriptor (a fragment to be resized).
    """
    if elements is None:
        elements = desc.total_size
    return math.ceil(int(elements) * desc.dtype.bytes / 4)


def launch_registers(entry: nodes.MapEntry, threads: int) -> int:
    """``R0`` for kernel ``entry`` with ``threads`` threads per block.

    :raises WarpSpecializationError: If the pinned count of the kernel is not a valid budget or does not fit.
    """
    pinned = entry.map.gpu_maxnreg
    if pinned:
        if pinned < ws.MIN_REGISTERS or pinned > ws.MAX_REGISTERS or pinned % ws.REGISTER_STEP:
            raise WarpSpecializationError(
                f"gpu_maxnreg of {entry.label} ({pinned}) must be a multiple of {ws.REGISTER_STEP} from "
                f"{ws.MIN_REGISTERS} to {ws.MAX_REGISTERS}"
            )
        if pinned * threads > ws.SM_REGISTERS:
            raise WarpSpecializationError(
                f"gpu_maxnreg of {entry.label} ({pinned}) times {threads} threads exceeds the {ws.SM_REGISTERS} "
                "registers of an SM"
            )
        return pinned
    return min(ws.MAX_REGISTERS, round_down(ws.SM_REGISTERS // threads))


def estimate(states: list[SDFGState], size_of) -> int:
    """A lower bound of the registers per thread that the code in ``states`` needs: its live ``Register`` containers,
    plus the packed ``A`` registers of every ``MMA`` with an ``A`` fragment (an ``A`` tile in shared memory needs
    neither). Tasklets are opaque to it.

    :param states: The states of a branch.
    :param size_of: Maps ``(sdfg, name)`` to the number of elements of a container (resized fragments differ from their
        descriptors), or None to use the descriptor.
    """
    seen, total = set(), 0
    for state in states:
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode):
                desc = node.desc(state.sdfg)
                key = (id(state.sdfg), node.data)
                if desc.storage == dtypes.StorageType.Register and key not in seen:
                    seen.add(key)
                    total += registers(desc, size_of(state.sdfg, node.data))
            elif isinstance(node, MMA):
                edge = common.edge_of(state, node, common.A_CONNECTOR)
                if edge is not None and not edge.data.is_empty():
                    desc = state.sdfg.arrays[edge.data.data]
                    if desc.storage == dtypes.StorageType.Register:
                        # The fragment is packed into 32-bit operand registers of the wgmma instructions
                        total += registers(desc, size_of(state.sdfg, edge.data.data))
    return total


def resolve(
    entry: nodes.MapEntry,
    threads: int,
    producer_threads: int,
    producer_estimate: int,
    consumer_estimate: int,
    crossing: int,
) -> Budgets:
    """Resolve the budgets of a region with one producer and the rest of the block consuming.

    :param entry: The kernel map entry.
    :param threads: Threads per block.
    :param producer_threads: Threads of the producer branch.
    :param producer_estimate: Estimated registers of the producer.
    :param consumer_estimate: Estimated registers of a consumer.
    :param crossing: Registers of the values that cross the region (live before and after it).
    :raises WarpSpecializationError: If no feasible budgets exist.
    """
    launch = launch_registers(entry, threads)
    if crossing > launch:
        raise WarpSpecializationError(
            f"the register values crossing the region take {crossing} registers per thread, more than the {launch} "
            "every branch returns to (change the tile shape or the number of warpgroups)"
        )
    producer = max(PRODUCER_REGISTERS, round_up(producer_estimate))
    consumer_threads = threads - producer_threads
    consumer = min(ws.MAX_REGISTERS, round_down((launch * threads - producer * producer_threads) // consumer_threads))
    if producer > ws.MAX_REGISTERS or consumer < ws.MIN_REGISTERS:
        raise WarpSpecializationError(
            f"no feasible register budgets: the producer needs {producer} registers, which leaves {consumer} per "
            f"consumer thread (launch count {launch}, {threads} threads)"
        )
    if consumer_estimate > consumer:
        raise WarpSpecializationError(
            f"the consumers need at least {consumer_estimate} registers per thread, but get {consumer} (launch count "
            f"{launch}, {threads} threads; change the tile shape or the number of warpgroups)"
        )
    return Budgets(launch, producer, consumer)


def _switch_code(target: int, current: int) -> str | None:
    """The device code switching a warpgroup from ``current`` to ``target`` registers, or None if they are equal."""
    if target == current:
        return None
    direction = "inc" if target > current else "dec"
    return f"dace::cuda::warp_specialization::setmaxnreg_{direction}<{target}>();"


def _add_switch(state: SDFGState, label: str, code: str) -> None:
    tasklet = state.add_tasklet(label, {}, {}, code, language=dtypes.Language.CPP, side_effects=True)
    tasklet.environments = {WarpSpecialization.full_class_path()}


def add_switches(branch: ControlFlowRegion, budget: int, launch: int) -> None:
    """Switch ``branch`` to its ``budget`` in its first state and back to ``launch`` in its last one, which are added.

    :param branch: A branch of a warp-specialized region, holding one block.
    :param budget: The budget of the branch.
    :param launch: ``R0``.
    """
    enter = _switch_code(budget, launch)
    if enter is None:
        return
    (body,) = branch.nodes()
    first = branch.add_state_before(body, f"{branch.label}_registers", is_start_block=True)
    _add_switch(first, f"{branch.label}_registers", enter)
    last = branch.add_state_after(body, f"{branch.label}_registers_reset")
    _add_switch(last, f"{branch.label}_registers_reset", _switch_code(launch, budget))
