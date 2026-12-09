# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``Sync``: a barrier among the threads of a warp, a thread block or a whole grid of a GPU kernel, or a host wait for
a GPU stream or the whole device."""

import enum

import dace
from dace import dtypes, library, nodes, properties
from dace.codegen.common import get_gpu_backend
from dace.libraries.standard.environments.warp_specialization import WarpSpecialization
from dace.transformation.transformation import ExpandTransformation


class SyncScope(enum.Enum):
    """Which threads a :class:`Sync` waits for."""

    #: The (``mask`` selected) threads of a warp, ``__syncwarp``
    WARP = "warp"
    #: The threads of a thread block (CTA), ``__syncthreads``
    BLOCK = "block"
    #: Every thread of the grid, which a cooperative launch keeps resident
    GRID = "grid"
    #: The host waits for the work of the stream connected to :data:`STREAM_CONNECTOR`, or of the default stream
    #: (``nullptr``) when none is, as a kernel without a stream launches on it
    STREAM = "stream"
    #: The host waits for all work of the device
    DEVICE = "device"
    #: Each warpgroup of ``first_warpgroup`` to ``first_warpgroup + warpgroups - 1`` on its own, through named barrier
    #: ``g`` for warpgroup ``g`` of the block (CUDA, inside warp-specialized regions)
    WARPGROUP = "warpgroup"
    #: The warpgroups ``first_warpgroup`` to ``first_warpgroup + warpgroups - 1`` together, through named barrier
    #: :data:`WARPGROUP_RANGE_BARRIER` (CUDA, inside warp-specialized regions)
    WARPGROUP_RANGE = "warpgroup_range"


#: The in-connector of a stream barrier, which takes the stream
STREAM_CONNECTOR = "__stream"
#: The type of :data:`STREAM_CONNECTOR`
GPU_STREAM = dtypes.opaque("gpuStream_t")
#: Threads in a warpgroup
WARPGROUP_THREADS = 128
#: The named barrier of a :data:`SyncScope.WARPGROUP_RANGE` barrier. IDs 1 to 7 are those of the warpgroups of a block
#: (:data:`SyncScope.WARPGROUP`), 0 is ``__syncthreads``.
WARPGROUP_RANGE_BARRIER = 8
#: The most warpgroups a block holds (1024 threads)
MAX_WARPGROUPS = 8
#: The scopes that synchronize part of a thread block through named barriers
WARPGROUP_SCOPES = (SyncScope.WARPGROUP, SyncScope.WARPGROUP_RANGE)


def warpgroup_barrier_code(first_warpgroup: int, warpgroups: int) -> str:
    """Device code synchronizing each warpgroup ``g`` of ``first_warpgroup`` to ``first_warpgroup + warpgroups - 1``
    on its own, through named barrier ``g``. The IDs are constants (one branch per warpgroup): ``ptxas`` would count
    all 16 barriers for the kernel if the ID were held in a register."""
    ns = "dace::cuda::warp_specialization"
    lines = [f"switch ({ns}::warpgroup_index()) {{"]
    lines += [
        f"    case {g}: {ns}::named_barrier_sync<{g}, {WARPGROUP_THREADS}>(); break;"
        for g in range(first_warpgroup, first_warpgroup + warpgroups)
    ]
    lines += ["    default: break;", "}"]
    return "\n".join(lines)


def warpgroup_range_barrier_code(warpgroups: int) -> str:
    """Device code synchronizing ``warpgroups`` warpgroups together, through named barrier
    :data:`WARPGROUP_RANGE_BARRIER`."""
    threads = warpgroups * WARPGROUP_THREADS
    return f"dace::cuda::warp_specialization::named_barrier_sync<{WARPGROUP_RANGE_BARRIER}, {threads}>();"


def sync_code(
    scope: SyncScope,
    backend: str,
    mask: str | None = None,
    stream: str = "nullptr",
    first_warpgroup: int = 0,
    warpgroups: int = 1,
) -> str:
    """The code of a barrier of ``scope`` for the ``cuda`` or ``hip`` backend.

    :param scope: The threads that wait for each other.
    :param backend: The GPU backend.
    :param mask: The lanes of a warp barrier, or ``None`` for the whole warp.
    :param stream: The stream a stream barrier waits for.
    :param first_warpgroup: The first warpgroup of a warpgroup barrier.
    :param warpgroups: The number of warpgroups of a warpgroup barrier.
    """
    if scope in WARPGROUP_SCOPES:
        if backend != "cuda":
            raise ValueError(f"Sync {scope.value}: only supported on CUDA")
        if scope == SyncScope.WARPGROUP:
            return warpgroup_barrier_code(first_warpgroup, warpgroups)
        return warpgroup_range_barrier_code(warpgroups)
    if scope == SyncScope.STREAM:
        return f"DACE_GPU_CHECK({backend}StreamSynchronize({stream}));"
    if scope == SyncScope.DEVICE:
        return f"DACE_GPU_CHECK({backend}DeviceSynchronize());"
    if scope == SyncScope.BLOCK:
        return "__syncthreads();"
    if scope == SyncScope.GRID:
        return "cooperative_groups::this_grid().sync();"
    if scope == SyncScope.WARP:
        if backend == "hip":
            # A wavefront runs in lockstep, so a barrier of any lanes orders the memory accesses of the wavefront
            return (
                '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");\n'
                "__builtin_amdgcn_wave_barrier();\n"
                '__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");'
            )
        else:
            return f"__syncwarp({mask});" if mask is not None else "__syncwarp();"
    raise ValueError(f"Sync {scope.value}: unknown scope for backend {backend}")


@library.node
class Sync(nodes.LibraryNode):
    """A barrier among the threads of a warp, a thread block or the grid of a GPU kernel, or a host wait for a GPU
    stream or the whole device.

    The node orders what runs before and after it: through the (empty) edges of its state, or, as the only node of
    its state, through the control flow. Only a
    stream barrier takes a connector: :data:`STREAM_CONNECTOR`, typed :data:`GPU_STREAM`, which the pass wiring the
    streams adds; without it, the barrier waits for the default stream.
    """

    implementations = {}
    default_implementation = "Auto"

    scope = properties.EnumProperty(dtype=SyncScope, default=SyncScope.BLOCK, desc="Which threads wait for each other.")
    mask = properties.Property(
        dtype=str, allow_none=True, default=None, desc="The lanes of a warp barrier (CUDA), or None for the whole warp."
    )
    first_warpgroup = properties.Property(
        dtype=int, default=0, desc="The first warpgroup of the block a warpgroup barrier synchronizes."
    )
    warpgroups = properties.Property(
        dtype=int, default=1, desc="The number of warpgroups a warpgroup barrier synchronizes."
    )

    def __init__(
        self,
        name: str,
        *,
        scope: SyncScope = SyncScope.BLOCK,
        mask: str | None = None,
        first_warpgroup: int = 0,
        warpgroups: int = 1,
        **kwargs,
    ):
        super().__init__(name, **kwargs)
        self.scope = scope
        self.mask = mask
        self.first_warpgroup = first_warpgroup
        self.warpgroups = warpgroups

    def has_side_effects(self, sdfg) -> bool:
        return True

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState) -> None:
        if self.mask is not None and self.scope != SyncScope.WARP:
            raise ValueError(f"Sync {self.name}: only a warp barrier takes a mask")
        if self.scope in WARPGROUP_SCOPES:
            if (
                self.warpgroups < 1
                or self.first_warpgroup < 0
                or self.first_warpgroup + self.warpgroups > MAX_WARPGROUPS
            ):
                raise ValueError(
                    f"Sync {self.name}: the warpgroups {self.first_warpgroup}:{self.first_warpgroup + self.warpgroups} "
                    f"must lie in the {MAX_WARPGROUPS} warpgroups of a block"
                )
            if self.scope == SyncScope.WARPGROUP and self.first_warpgroup == 0:
                # Named barrier 0 is __syncthreads
                raise ValueError(f"Sync {self.name}: a warpgroup barrier cannot include warpgroup 0")
        expected = {STREAM_CONNECTOR} if self.scope == SyncScope.STREAM else set()
        if not set(self.in_connectors) <= expected or self.out_connectors:
            raise ValueError(
                f"Sync {self.name}: a {self.scope.value} barrier takes the in-connectors {expected or '{}'}"
            )


def _expand(node: Sync, state: dace.SDFGState, backend: str) -> nodes.Tasklet:
    wired = any(e.dst_conn == STREAM_CONNECTOR for e in state.in_edges(node))
    stream = STREAM_CONNECTOR if wired else "nullptr"
    tasklet = nodes.Tasklet(
        node.name,
        code=sync_code(node.scope, backend, node.mask, stream, node.first_warpgroup, node.warpgroups),
        language=dace.Language.CPP,
        side_effects=True,
    )
    if node.scope in WARPGROUP_SCOPES:
        tasklet.environments = {WarpSpecialization.full_class_path()}
    # Without edges to take over, the expansion would not add the tasklet to the state
    state.add_node(tasklet)
    return tasklet


@library.register_expansion(Sync, "CUDA")
class ExpandCUDA(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        return _expand(node, parent_state, "cuda")


@library.register_expansion(Sync, "HIP")
class ExpandHIP(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        return _expand(node, parent_state, "hip")


@library.register_expansion(Sync, "Auto")
class ExpandAuto(ExpandTransformation):
    """The expansion of the configured GPU backend."""

    environments = []

    @staticmethod
    def expansion(node: Sync, parent_state: dace.SDFGState, parent_sdfg: dace.SDFG) -> nodes.Tasklet:
        return _expand(node, parent_state, get_gpu_backend())
