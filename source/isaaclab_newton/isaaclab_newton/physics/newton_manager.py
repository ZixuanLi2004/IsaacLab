# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton physics manager for Isaac Lab."""

from __future__ import annotations

import contextlib
import gc
import inspect
import logging
import re
from abc import abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch
import warp as wp
from newton import (
    Axis,
    BodyFlags,
    CollisionPipeline,
    Contacts,
    Control,
    Heightfield,
    Model,
    ModelBuilder,
    ModelFlags,
    ShapeFlags,
    State,
    eval_fk,
)
from newton.selection import ArticulationView
from newton.sensors import SensorContact as NewtonContactSensor
from newton.sensors import SensorFrameTransform
from newton.sensors import SensorIMU as NewtonSensorIMU
from newton.solvers import SolverBase, SolverMuJoCo
from newton.usd import SchemaResolver, SchemaResolverMjc, SchemaResolverNewton, SchemaResolverPhysx

from pxr import Usd, UsdGeom

import isaaclab.cloner as cloner
from isaaclab.physics import CallbackHandle, PhysicsEvent, PhysicsManager
from isaaclab.scene_data import SceneDataBackend, SceneDataFormat, SceneDataProvider
from isaaclab.sim import SimulationContext
from isaaclab.utils import checked_apply, to_dict
from isaaclab.utils.buffers import TimestampedBuffer
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.timer import Timer
from isaaclab.utils.version import has_kit
from isaaclab.utils.warp.index_kernel import IndexKernelDispatcher

from isaaclab_newton.physics.featherstone_manager_cfg import FeatherstoneSolverCfg
from isaaclab_newton.physics.mjwarp_manager_cfg import MJWarpSolverCfg
from isaaclab_newton.physics.newton_collision_cfg import merge_collision_deterministic
from isaaclab_newton.physics.newton_manager_cfg import (
    NewtonBackendCfg,
    NewtonBuilderCfg,
    NewtonCfg,
    NewtonShapeCfg,
    NewtonSolverCfg,
)
from isaaclab_newton.physics.xpbd_manager_cfg import XPBDSolverCfg
from isaaclab_newton.renderers.visual_material import (
    VisualMaterialWriter,
    VisualShapeColorWriter,
)

if TYPE_CHECKING:
    from isaaclab.actuators.newton import NewtonActuatorAdapter
    from isaaclab.assets import BaseArticulation
    from isaaclab.renderers.base_renderer import VisualMaterialBatch

    from isaaclab_newton.physics.newton_collision_cfg import NewtonCollisionPipelineCfg


_SENSORS_BY_STATE_ATTRIBUTE = {
    "body_qdd": "the IMU or PVA sensor",
    "body_parent_f": "the joint-wrench sensor",
}
"""Which Isaac Lab sensors read each state attribute that MuJoCo's sensor stage fills."""

_SENSOR_STAGE_STATE_ATTRIBUTES = frozenset(_SENSORS_BY_STATE_ATTRIBUTE)
"""Extended state attributes that MuJoCo Warp's sensor stage fills via ``rne_postconstraint``."""

_STATE_ATTR_TO_OBSERVABLE_KIND = {
    "body_qdd": "body_qdd",
    "body_parent_f": "body_parent_f",
    "qfrc_actuator": "qfrc_actuator",
    "mujoco.qfrc_actuator": "qfrc_actuator",
}
"""Mapping from legacy extended state attribute names to Newton ``ObservableKind`` strings."""

_CONTACT_ATTR_TO_OBSERVABLE_KIND = {
    "force": "contact_f",
    "contact_f": "contact_f",
}
"""Mapping from legacy extended contact attribute names to Newton ``ObservableKind`` strings."""

_PARTICLE_PROPERTIES_FLAG = int(getattr(ModelFlags, "PARTICLE_PROPERTIES", ModelFlags.MODEL_PROPERTIES))
_NONE_MODEL_FLAG = int(getattr(ModelFlags, "NONE", 0))

_FALLBACK_MODEL_ATTRIBUTE_NOTIFY_FLAGS: dict[str, int] = {
    "gravity": int(ModelFlags.MODEL_PROPERTIES),
    "tendon_guide_mu": int(ModelFlags.TENDON_PROPERTIES),
    "tendon_segment_compliance": int(ModelFlags.TENDON_PROPERTIES),
    "tendon_segment_damping": int(ModelFlags.TENDON_PROPERTIES),
    "tendon_segment_rest_length": int(ModelFlags.TENDON_PROPERTIES),
    "particle_mass": _PARTICLE_PROPERTIES_FLAG,
    "particle_inv_mass": _PARTICLE_PROPERTIES_FLAG,
    "particle_radius": _PARTICLE_PROPERTIES_FLAG,
    "particle_flags": _PARTICLE_PROPERTIES_FLAG,
    "body_q": int(ModelFlags.BODY_PROPERTIES | ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES),
    "body_qd": int(ModelFlags.BODY_PROPERTIES),
    "body_com": int(ModelFlags.BODY_INERTIAL_PROPERTIES),
    "body_inertia": int(ModelFlags.BODY_INERTIAL_PROPERTIES),
    "body_inv_inertia": int(ModelFlags.BODY_INERTIAL_PROPERTIES),
    "body_mass": int(ModelFlags.BODY_INERTIAL_PROPERTIES),
    "body_inv_mass": int(ModelFlags.BODY_INERTIAL_PROPERTIES),
    "body_flags": int(ModelFlags.BODY_PROPERTIES),
    "shape_transform": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_ke": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_kd": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_kf": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_ka": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_mu": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_restitution": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_mu_torsional": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_mu_rolling": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_material_kh": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_surface_velocity": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_gap": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_is_solid": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_margin": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_scale": int(ModelFlags.SHAPE_PROPERTIES),
    "shape_collision_radius": int(ModelFlags.SHAPE_PROPERTIES),
    "attachment_particle_body_stiffness": int(ModelFlags.CONSTRAINT_PROPERTIES),
    "attachment_particle_body_damping": int(ModelFlags.CONSTRAINT_PROPERTIES),
    "attachment_particle_body_enabled": int(ModelFlags.CONSTRAINT_PROPERTIES),
    "joint_mimic_coeffs": int(ModelFlags.CONSTRAINT_PROPERTIES),
    "joint_X_p": int(ModelFlags.JOINT_PROPERTIES),
    "joint_X_c": int(ModelFlags.JOINT_PROPERTIES),
    "joint_enabled": int(ModelFlags.JOINT_PROPERTIES),
    "joint_q": int(ModelFlags.JOINT_PROPERTIES),
    "joint_f": _NONE_MODEL_FLAG,
    "joint_armature": int(ModelFlags.JOINT_DOF_INERTIAL_PROPERTIES),
    "joint_target_q": _NONE_MODEL_FLAG,
    "joint_target_qd": _NONE_MODEL_FLAG,
    "joint_act": _NONE_MODEL_FLAG,
    "joint_axis": int(ModelFlags.JOINT_PROPERTIES),
    "joint_target_mode": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_target_ke": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_target_kd": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_damping": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_stiffness": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_rest_q": int(ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES),
    "joint_limit_lower": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_limit_upper": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_limit_ke": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_limit_kd": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_effort_limit": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_friction": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
    "joint_velocity_limit": int(ModelFlags.JOINT_DOF_FORCE_PROPERTIES),
}
"""Fallback model-attribute to ``ModelFlags`` mapping for installed Newton 1.8 builds."""

# Conditional SAP broad-phase selection thresholds (empirically verified on RTX 5070 Ti):
# Below 8M total pairs or 256 colliding shapes per world (e.g. 4096-env RL with 16-64 shapes/env),
# BroadPhaseExplicit's single-kernel pair scan is 1.2x-4.8x faster on GPU than BroadPhaseSAP's
# multi-kernel sort+scan+sweep. At >=8M total pairs with >=256 colliding shapes in the busiest
# world (and bounded heterogeneous padding), BroadPhaseSAP beats explicit at runtime (1.16x-2.01x),
# avoids O(W*S^2) pair-table materialization (19x-1574x faster init, half pair-buffer VRAM), and
# preserves exact contact-pair equivalence when paired with shape_pairs_max=pair_count.
_AUTO_SAP_MIN_TOTAL_PAIRS = 8_000_000
_AUTO_SAP_MIN_WORLD_SHAPES = 256
_AUTO_SAP_MIN_PAIRS_PER_PADDED_ELEMENT = 16


def _compile_label_pattern(expr: str | list[str] | None) -> re.Pattern[str] | None:
    """Compile selector expressions for Newton's full label matching."""
    if not expr:
        return None
    return re.compile("|".join((expr,) if isinstance(expr, str) else expr))


logger = logging.getLogger(__name__)

# Tagged union for entries in _cl_site_index_map.
# _GlobalSite: (global_shape_idx, None)           — body_pattern was None
# _LocalSite:  (None, [[env0_idx, ...], ...])     — per-world site indices


@wp.kernel(enable_backward=False)
def _or_reset_masks_from_mask(
    env_mask: wp.array(dtype=wp.bool),
    articulation_ids: wp.array2d(dtype=int),
    world_mask: wp.array(dtype=wp.bool),
    fk_mask: wp.array(dtype=wp.bool),
):
    """OR env_mask into world_mask and set corresponding articulation bits in fk_mask."""
    world, arti = wp.tid()
    if env_mask[world]:
        world_mask[world] = True
        fk_mask[articulation_ids[world, arti]] = True


@wp.kernel(enable_backward=False)
def _scatter_reset_masks_from_ids(
    env_ids: wp.array(dtype=Any),
    articulation_ids: wp.array2d(dtype=int),
    world_mask: wp.array(dtype=wp.bool),
    fk_mask: wp.array(dtype=wp.bool),
):
    """Scatter-set world_mask and fk_mask from sparse env_ids."""
    i, arti = wp.tid()
    world = wp.int32(env_ids[i])
    world_mask[world] = True
    fk_mask[articulation_ids[world, arti]] = True


_SCATTER_RESET_MASKS_FROM_IDS_DISPATCHER = IndexKernelDispatcher(_scatter_reset_masks_from_ids, ("env_ids",))


def _scatter_reset_masks_from_ids_kernel(env_ids: wp.array | torch.Tensor) -> wp.Kernel:
    """Select the reset-mask writer matching the environment selector dtype."""
    return _SCATTER_RESET_MASKS_FROM_IDS_DISPATCHER.select(env_ids)


@wp.kernel(enable_backward=False)
def _or_indexed_reset_masks(
    env_mask: wp.array(dtype=wp.bool),
    world_ids: wp.array(dtype=int),
    articulation_ids: wp.array2d(dtype=int),
    world_mask: wp.array(dtype=wp.bool),
    fk_mask: wp.array(dtype=wp.bool),
):
    row, arti = wp.tid()
    if env_mask[row]:
        world = world_ids[row]
        if world < 0:
            world = world_mask.shape[0] - 1
        world_mask[world] = True
        fk_mask[articulation_ids[row, arti]] = True


@wp.kernel(enable_backward=False)
def _scatter_indexed_reset_masks(
    env_ids: wp.array(dtype=Any),
    world_ids: wp.array(dtype=int),
    articulation_ids: wp.array2d(dtype=int),
    world_mask: wp.array(dtype=wp.bool),
    fk_mask: wp.array(dtype=wp.bool),
):
    i, arti = wp.tid()
    row = wp.int32(env_ids[i])
    world = world_ids[row]
    if world < 0:
        world = world_mask.shape[0] - 1
    world_mask[world] = True
    fk_mask[articulation_ids[row, arti]] = True


_SCATTER_INDEXED_RESET_MASKS = IndexKernelDispatcher(_scatter_indexed_reset_masks, ("env_ids",))


@wp.kernel(enable_backward=False)
def _or_world_reset_mask_from_mask(env_mask: wp.array(dtype=wp.bool), world_mask: wp.array(dtype=wp.bool)):
    """Mark masked worlds for solver reset without requesting FK."""
    world = wp.tid()
    if env_mask[world]:
        world_mask[world] = True


@wp.kernel(enable_backward=False)
def _scatter_world_reset_mask_from_ids(env_ids: wp.array(dtype=wp.int32), world_mask: wp.array(dtype=wp.bool)):
    """Mark selected worlds for solver reset without requesting FK."""
    world_mask[env_ids[wp.tid()]] = True


@wp.kernel(enable_backward=False)
def _or_overflow_masks(step_overflow: wp.array(dtype=wp.int32), accum_overflow: wp.array(dtype=wp.int32)):
    """Bitwise-OR per-substep solver overflow flags into the per-step accumulator."""
    i = wp.tid()
    accum_overflow[i] = accum_overflow[i] | step_overflow[i]


@wp.kernel(enable_backward=False)
def _clear_masked_overflow(world_mask: wp.array(dtype=wp.bool), accum_overflow: wp.array(dtype=wp.int32)):
    """Zero accumulated overflow slots for reset worlds without host synchronization."""
    i = wp.tid()
    if world_mask[i]:
        accum_overflow[i] = 0


@wp.kernel(enable_backward=False)
def _clear_shared_overflow_if_all_worlds_reset(
    world_mask: wp.array(dtype=wp.bool),
    source_world_count: int,
    accum_overflow: wp.array(dtype=wp.int32),
):
    """Zero shared overflow slot 0 when all source worlds reset, and global slot [-1] if masked."""
    all_local = int(1)
    for w in range(source_world_count):
        if not world_mask[w]:
            all_local = int(0)
    if all_local != 0:
        accum_overflow[0] = 0
    if accum_overflow.shape[0] > 1 and world_mask.shape[0] > source_world_count:
        if world_mask[world_mask.shape[0] - 1]:
            accum_overflow[accum_overflow.shape[0] - 1] = 0


def create_newton_builder(cfg: NewtonBuilderCfg) -> ModelBuilder:
    """Construct a native builder through the selected physics manager's factory.

    Args:
        cfg: The selected physics configuration.

    Returns:
        An empty builder with the selected solver schemas and shape/BVH defaults.
    """
    if isinstance(cfg.physics_cfg, NewtonCfg):
        return cfg.physics_cfg.class_type.create_builder(physics_cfg=cfg.physics_cfg)
    return ModelBuilder()


@contextlib.contextmanager
def _maybe_wedojo_sdf_cache_scope():
    """Activate WeDojo's versioned ``.sdf-cache`` around ``builder.finalize()`` when available.

    Uses an optional guarded import so ``isaaclab_newton`` has zero hard dependency on ``Env``.
    When an outer ``newton_sdf_cache_scope()`` is already active, yields its report without
    shadowing it; when ``WEDOJO_SDF_CACHE_DIR`` is disabled, ``newton_sdf_cache_scope()`` acts
    as a no-op pass-through.
    """
    try:
        from Env.Environment.cooking import sdf_cache as _sdf_cache  # noqa: PLC0415
    except ImportError:
        yield None
        return

    outer_report = None
    already_patched = False
    try:
        sdf_cls = _sdf_cache._import_sdf_class()
        already_patched = getattr(sdf_cls.create_from_mesh, "_wedojo_original", None) is not None
        outer_report = _sdf_cache._ACTIVE_SDF_REPORT.get()
    except Exception:
        already_patched = False
        outer_report = None

    if already_patched:
        yield outer_report
        return

    with _sdf_cache.newton_sdf_cache_scope() as report:
        try:
            yield report
        finally:
            if outer_report is not None and outer_report is not report:
                outer_report.setdefault("entries", []).extend(report["entries"])
                outer_report["hits"] = int(outer_report.get("hits", 0)) + report["hits"]
                outer_report["misses"] = int(outer_report.get("misses", 0)) + report["misses"]
                outer_report["cache_dir"] = report["cache_dir"]
                outer_report["backend"] = report["backend"]


class NewtonBackend:
    """Own one finalized Newton model and its native state and control buffers."""

    def __init__(self, cfg: NewtonBackendCfg):
        builder = SimulationContext.instance().get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg.physics_cfg))
        with _maybe_wedojo_sdf_cache_scope():
            self.model = builder.finalize(device=cfg.device)
        self.particle_ranges: dict[str, tuple[int, int]] = {}
        # Newton 1.6 preserves groups through builder replication but not finalization.
        # Remove this snapshot when the pinned Newton includes newton-physics/newton#3326.
        families = (("surface", "surface_label", "surface"), ("volume", "volume_label", "volume"))
        if not hasattr(builder, "surface_label"):
            families = (("cloth", "_cloth_label", "surface"), ("soft", "_soft_label", "volume"))
        self.deformable_ranges = {
            label: (start, end - start, kind)
            for family, labels, kind in families
            for label, start, end in zip(
                getattr(builder, labels),
                getattr(builder, f"_{family}_particle_start"),
                getattr(builder, f"_{family}_particle_end"),
                strict=True,
            )
        }
        self.model.num_envs = self.model.world_count
        simulation = isinstance(cfg.physics_cfg, NewtonCfg)
        soft_contact = cfg.physics_cfg.soft_contact_cfg if simulation else None
        if soft_contact is not None:
            self.model.soft_contact_ke = float(soft_contact.soft_contact_ke)
            self.model.soft_contact_kd = float(soft_contact.soft_contact_kd)
            self.model.soft_contact_mu = float(soft_contact.soft_contact_mu)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state() if simulation else None
        self.control = self.model.control() if simulation else None
        self.geometry_offsets = (
            {} if simulation else {path: bounds[0] for path, bounds in self.deformable_ranges.items()}
        )
        self.bvh_refit = TimestampedBuffer()

    def create_visual_material_writer(self, batches: tuple[VisualMaterialBatch, ...]) -> VisualMaterialWriter:
        """Bind material writes to this resource's native shape-color buffer."""
        return VisualMaterialWriter(self.model, batches)

    def close(self) -> None:
        """Drop native handles after consumers release their bindings."""
        self.control = self.state_1 = self.state_0 = self.model = None
        self.deformable_ranges.clear()
        self.particle_ranges = {}
        self.geometry_offsets = {}
        self.bvh_refit = TimestampedBuffer()


class NewtonQueries:
    """Stateless query and capture functions operating on an explicit Newton resource."""

    @staticmethod
    def run_query(
        backend: NewtonBackend,
        timestamp: int,
        query: Callable[[], None],
        graph: tuple[tuple[int, ...], wp.Graph] | None,
        *,
        use_cuda_graph: bool = True,
    ) -> tuple[tuple[int, ...], wp.Graph] | None:
        """Refresh shared BVHs once per publication and run a consumer-owned query graph.

        Args:
            backend: Shared model, state, and acceleration structures.
            timestamp: Sum of the monotonic SDP transform and geometry timestamps for this state.
            query: Camera or ray-cast work using the supplied backend.
            graph: This consumer's previous captured query and pointer layout, or None.
            use_cuda_graph: Whether to capture GPU queries. CPU queries always run eagerly.

        Returns:
            The consumer's captured query and pointer layout, or None for eager execution.
        """
        model, state = backend.model, backend.state_0
        pointers = tuple(array.ptr if array is not None else 0 for array in (state.body_q, state.particle_q))
        cached = backend.bvh_refit
        if cached.timestamp != timestamp:
            if model.device.is_cuda and use_cuda_graph:
                if cached.data is None or cached.data[0] != pointers:
                    refit = partial(NewtonQueries._refit_bvh, backend)
                    cached.data = pointers, NewtonQueries.capture_graph(str(model.device), refit, relaxed=has_kit())
                wp.capture_launch(cached.data[1])
            else:
                NewtonQueries._refit_bvh(backend)
            cached.timestamp = timestamp
        if not model.device.is_cuda or not use_cuda_graph:
            query()
            return None
        if graph is None or graph[0] != pointers:
            graph = pointers, NewtonQueries.capture_graph(str(model.device), query, relaxed=has_kit())
        wp.capture_launch(graph[1])
        return graph

    @staticmethod
    def capture_graph(device: str, capture_target: Callable[[], None], *, relaxed: bool = False) -> wp.Graph:
        """Record work without an eager warmup or graph replay, using Warp's public capture API."""
        stream = wp.get_stream(device)
        mode = wp.CaptureMode.THREAD_LOCAL
        if relaxed:
            # RTX uses the legacy CUDA stream. A nonblocking stream avoids implicit synchronization.
            stream = wp.stream_from_torch(torch.cuda.Stream(device=device))
            mode = wp.CaptureMode.RELAXED
        with NewtonQueries._paused_gc(), wp.ScopedStream(stream):
            with wp.ScopedCapture(stream=stream, capture_mode=mode) as capture:
                capture_target()
        return capture.graph

    @staticmethod
    def _refit_bvh(backend: NewtonBackend) -> None:
        model, state = backend.model, backend.state_0
        if model.shape_count:
            model.bvh_refit_shapes(state)
        if model.particle_count:
            model.bvh_refit_particles(state)

    @staticmethod
    @contextlib.contextmanager
    def _paused_gc():
        """Keep collection-driven frees out of CUDA graph capture."""
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            yield
        finally:
            if was_enabled:
                gc.enable()
                gc.collect()


class NewtonSceneDataBackend(SceneDataBackend):
    """Scene data backend that reads rigid body transforms from Newton's simulation state.

    The backend reads ``body_q`` (an array of :class:`wp.transformf`) from
    Newton's current state and exposes it as :class:`SceneDataFormat.Transform`.
    Body paths come from the model's ``body_label`` attribute.
    """

    def __init__(self):
        self._transforms = SceneDataFormat.Transform()
        self.transforms_timestamp = 0
        self.geometry_timestamp = 0
        self._geometry_batches = []

    def initialize_geometry(self) -> None:
        """Bind imported geometry paths to native particle ranges and capsule endpoints."""
        state = NewtonManager.get_state_0()
        self._geometry_batches = [
            (source, ranges)
            for source, ranges in self._geometry_batches
            if source._cls is not SceneDataFormat.CapsuleEndpoints
        ]
        endpoints, ranges = [], {}
        offset = 0
        for path, shapes in NewtonManager._cable_bindings.items():
            ids = np.asarray(shapes, dtype=np.int32)
            left = np.concatenate((ids[:1], ids))
            right = np.concatenate((ids, ids[-1:]))
            left_sign = np.ones(len(left), dtype=np.int32)
            right_sign = -np.ones(len(right), dtype=np.int32)
            left_sign[0], right_sign[-1] = -1, 1
            endpoints.append(np.column_stack((left, left_sign, right, right_sign)))
            ranges[path] = (offset, len(left))
            offset += len(left)
        if endpoints:
            model = self.model
            source = SceneDataFormat.CapsuleEndpoints()
            source.transforms = state.body_q
            source.shape_body = model.shape_body
            source.shape_transform = model.shape_transform
            source.shape_scale = model.shape_scale
            source.endpoints = wp.array(np.concatenate(endpoints), dtype=wp.vec4i, device=model.device)
            self._geometry_batches.append((source, ranges))

    @property
    def native_geometry_formats(self) -> tuple[type, ...]:
        return (SceneDataFormat.Points, SceneDataFormat.WeightedPoints, SceneDataFormat.CapsuleEndpoints)

    def get_geometry_batches(self, output_format=SceneDataFormat.Points):
        """Publish native arrays; SDP derives cable endpoints and applies destination layouts."""
        state = self.state
        for source, _ in self._geometry_batches:
            attribute = "transforms" if source._cls is SceneDataFormat.CapsuleEndpoints else "points"
            data = state.particle_q if attribute == "points" else state.body_q
            if getattr(source, attribute) is not data:
                setattr(source, attribute, data)
                self.geometry_timestamp += 1
        return self._geometry_batches

    @property
    def transforms(self) -> SceneDataFormat.Transform:
        """Publish the authoritative native pointer, including solver state-buffer swaps."""
        transforms = self.state.body_q
        if self._transforms.transforms is not transforms:
            self._transforms.transforms = transforms
            self.transforms_timestamp += 1
        return self._transforms

    @property
    def transform_count(self) -> int:
        """Return the number of rigid body transforms in the Newton sim."""
        return self.model.body_count

    @property
    def transform_paths(self) -> list[str]:
        """Return the prim paths for each rigid body transform."""
        if self.model.body_label is not None:
            return list(self.model.body_label)
        return []

    @property
    def model(self) -> Model:
        return NewtonManager.get_model()

    @property
    def state(self) -> State:
        """Return native physics state without entering the rendering consumer path."""
        if NewtonManager.transforms_may_change_on_graph_replay:
            # Raw external graph replays bypass Python invalidation, so these reads must stay conservative.
            self.transforms_timestamp += 1
            self.geometry_timestamp += 1
        NewtonManager.forward()
        return NewtonManager.get_state_0()


def _eval_fk_unbound(world_reset_mask: wp.array | None, fk_mask: wp.array | None) -> None:
    """Default :attr:`NewtonManager._eval_fk` value before a solver is initialized.

    Raises so a stray ``forward()`` / ``step()`` before ``initialize_solver()`` fails loudly
    instead of silently running a wrong (or no) FK.
    """
    raise RuntimeError(
        "FK hook is not bound. NewtonManager.initialize_solver() must run "
        "(via reset()) before forward()/step() can run forward kinematics."
    )


def _reset_solver_internals_unbound(world_mask: wp.array | None) -> None:
    """Default reset-hook delegate value before a solver is initialized."""
    raise RuntimeError(
        "Solver reset hook is not bound. NewtonManager.initialize_solver() must run "
        "(via reset()) before forward()/step() can reset solver internals."
    )


class NewtonManager(PhysicsManager):
    """Abstract Newton physics manager for Isaac Lab.

    Class-level manager for physics lifecycle, solvers, contacts, sensors, replication, and
    CUDA graphs. Model, state, and control allocations belong to the registered native backend.
    Concrete subclasses (one per solver) implement :meth:`_build_solver` and
    may extend :meth:`_initialize_contacts`, :meth:`_prepare_builder_for_finalize`,
    :meth:`_step_solver`, :meth:`_supports_cuda_graph_capture`,
    :meth:`_reset_solver_internals`,
    :meth:`_solver_specific_clear`, :meth:`_check_solver_status`, and
    :meth:`_log_solver_debug`.

    Subclasses are selected via :attr:`NewtonSolverCfg.class_type`, which
    :meth:`NewtonCfg.__post_init__` propagates onto :attr:`NewtonCfg.class_type`
    so that ``SimulationContext`` resolves the matching subclass automatically.

    Lifecycle: ``initialize() -> reset() -> step()`` (repeated) ``-> close()``.

    .. note::
        Assign shared lifecycle state through :class:`NewtonManager`, not ``cls``.
        This keeps :attr:`backend` and solver state visible to every consumer without
        shadowing the base attributes on a concrete solver subclass.
    """

    @classmethod
    def provides_implicit_damping(cls) -> bool:
        # Newton's symplectic integrator has no implicit damping.
        return False

    @classmethod
    def setup_deformable_body(cls, prim: Any, deformable_type: str, sim_mesh_prim: Any, vis_mesh_prim: Any) -> None:
        """Apply Newton's token deformable anchor schemas and sync the visual mesh geometry."""
        sim_mesh_path = sim_mesh_prim.GetPath().pathString
        token = "PhysicsVolumeDeformableSimAPI" if deformable_type == "volume" else "PhysicsSurfaceDeformableSimAPI"
        if not sim_mesh_prim.AddAppliedSchema(token):
            raise RuntimeError(f"Failed to set {deformable_type} deformable sim API on prim '{sim_mesh_path}'.")
        # Newton renders the simulation mesh directly: overwrite the visual mesh geometry until
        # separate visual/simulation meshes are supported.
        vis_mesh = UsdGeom.Mesh(vis_mesh_prim)
        if deformable_type == "volume":
            tet_mesh = UsdGeom.TetMesh(sim_mesh_prim)
            surface_indices = tet_mesh.GetSurfaceFaceVertexIndicesAttr().Get()
            if surface_indices is None or len(surface_indices) == 0:
                raise ValueError(
                    f"Deformable body at '{prim.GetPath().pathString}' has no surface indices on its TetMesh"
                    " prim; cannot sync to visual mesh."
                )
            vis_mesh.GetPointsAttr().Set(tet_mesh.GetPointsAttr().Get())
            vis_mesh.GetFaceVertexIndicesAttr().Set(np.asarray(surface_indices).flatten())
            vis_mesh.GetFaceVertexCountsAttr().Set([3] * len(surface_indices))
        else:
            sim_mesh = UsdGeom.Mesh(sim_mesh_prim)
            vis_mesh.GetFaceVertexIndicesAttr().Set(sim_mesh.GetFaceVertexIndicesAttr().Get())
            vis_mesh.GetFaceVertexCountsAttr().Set(sim_mesh.GetFaceVertexCountsAttr().Get())
        if not prim.AddAppliedSchema("PhysicsDeformableBodyAPI"):
            raise RuntimeError(f"Failed to set deformable body API on prim '{prim.GetPath().pathString}'.")

    _solver_dt: float = 1.0 / 200.0
    _num_substeps: int = 1
    _decimation: int = 1
    _collision_decimation: int = 0
    _deterministic_mode: wp.DeterministicMode = wp.DeterministicMode.NOT_GUARANTEED
    _num_envs: int | None = None
    _supports_rigid_body_force_input: bool = False
    """Whether the solver consumes applied rigid-body forces from :class:`State`."""

    # Native ownership and physics orchestration
    backend: ClassVar[NewtonBackend | None] = None
    """Borrowed native resource shared by physics and scene consumers; the simulation registry owns it."""
    _solver: SolverBase | None = None
    _use_single_state: bool | None = None
    """Use only one state for both input and output for solver stepping. Requires solver support."""

    # Physics settings
    _gravity_vector: tuple[float, float, float] = (0.0, 0.0, -9.81)
    _up_axis: str = "Z"

    # Collision and contacts
    _contacts: Contacts | None = None
    _needs_collision_pipeline: bool = False
    _solver_owns_collision_pipeline: bool = False
    _collision_pipeline = None
    _collision_cfg: NewtonCollisionPipelineCfg | None = None
    _newton_contact_sensors: dict = {}  # Maps sensor_key to NewtonContactSensor
    _newton_frame_transform_sensors: list = []  # List of SensorFrameTransform
    _newton_imu_sensors: list = []  # List of NewtonSensorIMU
    _pending_extended_state_attributes: set[str] = set()
    _active_extended_state_attributes: set[str] = set()
    _pending_extended_contact_attributes: set[str] = set()
    _active_extended_contact_attributes: set[str] = set()
    _pending_observables: set[str] = set()
    _active_observables: set[str] = set()
    _report_contacts: bool = False
    _supports_contact_sensors: bool = True

    # Per-world reset masks (allocated in start_simulation, consumed in step/forward).
    # Newton reserves the final slot for global entities in world -1.
    _world_reset_mask: wp.array | None = None  # (num_envs + 1,) wp.bool
    _fk_reset_mask: wp.array | None = None  # (articulation_count,) wp.bool — for eval_fk(mask=...)
    kinematics_dirty: bool = False
    # Solver-specialized FK delegate. Bound in initialize_solver() to the active subclass's choice of FK implementation.
    _eval_fk: Callable[[wp.array | None, wp.array | None], None] = _eval_fk_unbound
    # Solver-specialized reset delegate. Like _eval_fk, this must dispatch correctly through the base manager.
    _reset_solver_internals_delegate: Callable[[wp.array | None], None] = _reset_solver_internals_unbound

    # Newton actuator adapter (owns actuators and double-buffered states)
    _adapter: NewtonActuatorAdapter | None = None
    # In-graph hooks invoked after the actuator step and before the solver
    # substeps, in registration order. Multiple articulations register their
    # implicit-DOF telemetry / FF-routing kernels here.
    _post_actuator_callbacks: list[Callable[[], None]] = []
    # In-graph hooks invoked immediately before every solver substep.
    _state_force_callbacks: list[Callable[[State], None]] = []
    # Body forces written to ``state_0`` before a step. The substep loop clears
    # the input state's forces, so every substep re-applies this copy.
    _staged_body_f: wp.array | None = None
    # In-graph hooks invoked after the last solver substep and before sensors,
    # in registration order. Articulations with non-identity ordering register
    # their backend-to-user state republish kernels here so the reorders are
    # recorded into every captured graph.
    _post_step_callbacks: list[Callable[[], None]] = []

    # CUDA graphing
    _graph = None
    _graph_capture_pending: bool = False

    # Native scene-data publication.
    transforms_may_change_on_graph_replay: bool = False
    _cable_bindings: dict[str, list[int]] = {}

    # Model changes (callbacks use unified system from PhysicsManager)
    _model_changes: set[int] = set()
    # Model changes the active solver does not apply, mapped to the reason; each is warned about once
    _ignored_model_changes: dict[int, str] = {}
    _warned_model_changes: set[int] = set()

    # Unified solver observables container (body_qdd, body_parent_f, contact_f, qfrc_actuator, overflow)
    # and cross-substep overflow retention.
    _solver_observables: Any | None = None
    _solver_observables_owner: SolverBase | None = None
    _observable_solver_override: SolverBase | None = None
    _notify_model_changed_delegates: tuple[SolverBase, ...] = ()
    _solver_observables_contacts: Contacts | None = None
    _solver_observables_kinds: frozenset[str] = frozenset()
    _solver_observables_requested_kinds: frozenset[str] = frozenset()
    _solver_observables_requested_contacts: Contacts | None = None
    _overflow_observables: Any | None = None
    _overflow_accum: wp.array | None = None
    _overflow_slot_count: int = 0
    _overflow_source_world_count: int = 0
    _overflow_is_shared_world: bool = False
    _overflow_owner: SolverBase | None = None

    # Scene data backend
    _scene_data_backend: NewtonSceneDataBackend | None = None

    _builder_attribute_solvers: tuple[type[SolverBase], ...] = ()
    _particle_ranges: dict[str, tuple[int, int]] = {}

    # CL: Cloning / Replication logic
    # TODO: These attributes support cloning-specific logic and should be moved into a cloner class
    # Pending site requests from sensors.
    # Key: (body_pattern, per_world, xform_floats), Value: (label, wp.transform)
    # identical (body_pattern, per_world, transform) reuses the same site.
    _cl_pending_sites: dict[tuple[str | None, bool, tuple[float, ...]], tuple[str, wp.transform]] = {}

    # Maps each site label to its resolved global or local site entry.
    _GlobalSite = tuple[int, None]
    _LocalSite = tuple[None, list[list[int]]]
    _SiteEntry = _GlobalSite | _LocalSite
    _cl_site_index_map: dict[str, _SiteEntry] = {}
    _world_xforms: list[wp.transform] | None = None
    # Per-source builders retained from replication, keyed by clone-plan source
    # path. Single-model consumers (e.g. batched Newton IK) finalize a single-env
    # model from these using the asset prototype's native source path.
    _cl_protos: dict[str, ModelBuilder] = {}
    _per_world_builder_hooks: list[Callable[[ModelBuilder, int, np.ndarray, np.ndarray], None]] = []

    @classmethod
    def initialize(cls, sim_context: SimulationContext) -> None:
        """Initialize the manager with simulation context.

        Args:
            sim_context: Parent simulation context.
        """
        super().initialize(sim_context)

        # This context imports NewtonManager, so it can only be imported after this module initializes.
        from isaaclab_newton.cloner import NewtonReplicateContext  # noqa: PLC0415

        cls.clone_context_type = NewtonReplicateContext

        # Newton-specific setup: get gravity from SimulationCfg (not physics manager cfg)
        sim = PhysicsManager._sim
        if sim is not None:
            NewtonManager._gravity_vector = sim.cfg.gravity  # type: ignore[union-attr]

        NewtonManager._scene_data_backend = NewtonSceneDataBackend()

    @classmethod
    def reset(cls, soft: bool = False) -> None:
        """Reset physics simulation.

        A hard reset (``soft=False``) re-finalizes the Newton model, reallocating
        its device arrays. The cached collision pipeline, contacts and any
        captured CUDA graph reference the old buffers, so they are released here
        and rebuilt against the re-finalized model by :meth:`initialize_solver`.
        This avoids the illegal CUDA memory access (CUDA error 700) that would
        otherwise occur on the first step after a hard reset.

        A soft reset (``soft=True``) skips this full reinitialization and reuses
        the existing model, solver, collision pipeline and CUDA graph.

        Args:
            soft: If True, skip full reinitialization.
        """
        if not soft:
            if NewtonManager.backend is not None:
                cls.dispatch_event(PhysicsEvent.STOP)
            # Release the cached collision pipeline, contacts and CUDA graph;
            # they point at the old model's freed buffers (CUDA 700 on next step).
            NewtonManager._graph = None
            NewtonManager._graph_capture_pending = False
            NewtonManager._collision_pipeline = None
            NewtonManager._contacts = None
            NewtonManager._solver = None
            NewtonManager._observable_solver_override = None
            NewtonManager._notify_model_changed_delegates = ()
            NewtonManager._solver_observables = None
            NewtonManager._solver_observables_owner = None
            NewtonManager._solver_observables_contacts = None
            NewtonManager._solver_observables_kinds = frozenset()
            NewtonManager._solver_observables_requested_kinds = frozenset()
            NewtonManager._solver_observables_requested_contacts = None
            NewtonManager._active_observables = set()
            NewtonManager._active_extended_state_attributes = set()
            NewtonManager._active_extended_contact_attributes = set()
            NewtonManager._overflow_observables = None
            NewtonManager._overflow_accum = None
            NewtonManager._overflow_slot_count = 0
            NewtonManager._overflow_source_world_count = 0
            NewtonManager._overflow_is_shared_world = False
            NewtonManager._overflow_owner = None
            NewtonManager._eval_fk = _eval_fk_unbound
            NewtonManager._reset_solver_internals_delegate = _reset_solver_internals_unbound
            NewtonManager._adapter = None
            # Clear sensors bound to the destroyed model so hard reset never updates or
            # returns stale sensor handles against the new backend.
            NewtonManager._newton_contact_sensors = {}
            NewtonManager._newton_frame_transform_sensors = []
            NewtonManager._newton_imu_sensors = []
            NewtonManager._report_contacts = False
            NewtonManager._supports_contact_sensors = True
            if NewtonManager.backend is not None:
                SimulationContext.instance().close_backend(NewtonManager.backend)
                NewtonManager.backend = None

            cls.start_simulation()
            cls.initialize_solver()
        else:
            cls.clear_overflow()

    @classmethod
    def _eval_fk_impl(cls, world_reset_mask: wp.array | None, fk_mask: wp.array | None) -> None:
        """Update body states from joint coordinates.

        Solver-specialized FK implementation. The base implementation runs Newton's generic
        ``eval_fk`` over the articulations selected by ``fk_mask``. Subclasses may override
        this method to use a solver-specific FK.

        Args:
            world_reset_mask: Per-world mask of environments to reset (``None`` means all).
                Unused by the base implementation; consumed by solver-specific overrides such as
                :meth:`NewtonKaminoManager._eval_fk_impl`.
            fk_mask: Per-articulation mask of articulations to update (``None`` means all).
        """
        backend = cls.backend
        eval_fk(backend.model, backend.state_0.joint_q, backend.state_0.joint_qd, backend.state_0, fk_mask)

    @classmethod
    def forward(cls) -> None:
        """Update articulation kinematics without stepping physics.

        Update body poses from joint coordinates via the solver-specialized FK delegate
        (:attr:`_eval_fk`, bound to the active subclass's :meth:`_eval_fk_impl` in
        :meth:`initialize_solver`). Only the articulations flagged dirty in
        :attr:`_fk_reset_mask` and :attr:`_world_reset_mask` (see :meth:`invalidate_fk`) are
        updated. The masks are consumed (zeroed) afterwards so the next :meth:`step` does not
        redundantly re-solve them.

        Asset and scene-data reads share the same pending work. The bound delegate dispatches
        calls on ``NewtonManager`` to the active solver's implementation.
        """
        if not (cls.kinematics_dirty or cls.transforms_may_change_on_graph_replay):
            return
        cls._reset_solver_internals_delegate(cls._world_reset_mask)
        cls._clear_overflow_for_reset_mask(cls._world_reset_mask)
        cls._eval_fk(cls._world_reset_mask, cls._fk_reset_mask)
        if cls._fk_reset_mask is not None:
            cls._fk_reset_mask.zero_()
        if cls._world_reset_mask is not None:
            cls._world_reset_mask.zero_()
        NewtonManager.kinematics_dirty = False

    @classmethod
    def video_capture_backend(cls) -> str:
        """Newton GL headless perspective video capture."""
        return "newton_gl"

    @classmethod
    def _mark_transforms_changed(cls) -> None:
        """Publish authored rigid-body changes and invalidate cable geometry."""
        if NewtonManager._scene_data_backend is not None:
            NewtonManager._scene_data_backend.transforms_timestamp += 1
            NewtonManager._scene_data_backend.geometry_timestamp += 1
        device = PhysicsManager._device
        if device is not None:
            device = wp.get_device(device)
            if device.is_cuda and device.stream.is_capturing:
                NewtonManager.transforms_may_change_on_graph_replay = True

    @classmethod
    def _mark_particles_dirty(cls) -> None:
        """Invalidate SDP geometry after native particle writes."""
        NewtonManager._scene_data_backend.geometry_timestamp += 1
        device = wp.get_device(PhysicsManager._device)
        if device.is_cuda and device.stream.is_capturing:
            NewtonManager.transforms_may_change_on_graph_replay = True

    @classmethod
    def step(cls) -> None:
        """Step the physics simulation.

        The stepping logic follows one of two paths depending on whether
        **all** actuators are CUDA-graph-safe:

        **All-graphable path** (:meth:`_simulate_full`):

        Actuators and solver substeps are captured together in a single
        CUDA graph containing the full
        ``decimation x (actuators + solver substeps)`` loop.

        **Eager-actuator path** (fallback, some actuators not graph-safe):

        Actuators are stepped eagerly on the CPU timeline (outside the
        graph), then a graph containing only the solver substeps is
        launched via :meth:`_simulate_physics_only`.

        In both paths the sequence within one physics step is::

            zero actuated DOFs in control.joint_f
            -> actuator.step (computes effort, writes to control.joint_f)
            -> solver.step x num_substeps (integrates, reads control.joint_f)
            -> sensors.update
        """
        sim = PhysicsManager._sim
        if sim is None or not sim.is_playing():
            return

        # Notify solver of model changes
        cls.flush_model_changes()

        # Reset-authored state and persistent solver resources must be ready before capture.
        # forward() also resets solver internals for the worlds flagged since the last boundary.
        cls.forward()
        cfg = PhysicsManager._cfg
        device = PhysicsManager._device
        physics_dt = cls._solver_dt * cls._num_substeps
        use_graph = cfg is not None and cfg.use_cuda_graph and cls._graph is not None and "cuda" in device  # type: ignore[union-attr]

        if cls._is_all_graphable():
            # --- All actuators are graph-safe: actuators + solver in one graph ---
            if use_graph:
                wp.capture_launch(cls._graph)
            else:
                with wp.ScopedDevice(device):
                    cls._simulate_full()
            PhysicsManager._sim_time += physics_dt * cls._decimation
        else:
            # --- Some actuators not graph-safe: step them eagerly, graph solver only ---
            if cls._adapter is not None:
                cls._adapter.step(cls.backend.state_0, cls.backend.control, physics_dt)
            for cb in cls._post_actuator_callbacks:
                cb()

            # Re-check _graph after eager callbacks in case a callback invalidated it
            # (for example via dynamic sensor or observable registration).
            if use_graph and cls._graph is not None:
                wp.capture_launch(cls._graph)
            else:
                with wp.ScopedDevice(device):
                    cls._simulate_physics_only()
            PhysicsManager._sim_time += physics_dt

        # Run the requested step eagerly before capture so lazy GPU allocations happen outside recording.
        if cls._graph_capture_pending and cfg is not None and cfg.use_cuda_graph:
            simulate = cls._simulate_full if cls._is_all_graphable() else cls._simulate_physics_only
            with Timer(name="newton_cuda_graph", msg="CUDA graph took:"):
                NewtonManager._graph = cls._capture_graph(simulate)
            NewtonManager._graph_capture_pending = False

        cls._mark_transforms_changed()

        cls._check_solver_status()

        # Launch solver-specific debug logging after stepping.
        cls._log_solver_debug()

    @classmethod
    def close(cls) -> None:
        """Clean up Newton physics resources."""
        super().close()
        cls.clear()

    @classmethod
    def get_scene_data_backend(cls) -> SceneDataBackend | None:
        """Return the SceneDataBackend for the SceneDataProvider."""
        return cls._scene_data_backend

    @classmethod
    def register_callback(
        cls,
        callback: Callable,
        event: PhysicsEvent,
        order: int = 0,
        name: str | None = None,
        wrap_weak_ref: bool = True,
    ) -> CallbackHandle:
        """Register a callback. Passes event to parent class."""
        return PhysicsManager.register_callback(callback, event, order, name, wrap_weak_ref)

    @classmethod
    def get_physics_sim_view(cls) -> list:
        """Return the registered articulation views."""
        return [view for (manager, _), view in cls.views.items() if manager is NewtonManager]

    @classmethod
    def is_fabric_enabled(cls) -> bool:
        """Check if fabric interface is enabled (not applicable for Newton)."""
        return False

    @classmethod
    def clear(cls):
        """Clear all Newton-specific state (callbacks cleared by super().close())."""
        NewtonManager._num_envs = None
        NewtonManager._solver = None
        NewtonManager._observable_solver_override = None
        NewtonManager._notify_model_changed_delegates = ()
        NewtonManager._use_single_state = None
        NewtonManager._supports_rigid_body_force_input = False
        NewtonManager._contacts = None
        NewtonManager._needs_collision_pipeline = False
        NewtonManager._solver_owns_collision_pipeline = False
        NewtonManager._ignored_model_changes = {}
        NewtonManager._warned_model_changes = set()
        NewtonManager._solver_observables = None
        NewtonManager._solver_observables_owner = None
        NewtonManager._solver_observables_contacts = None
        NewtonManager._solver_observables_kinds = frozenset()
        NewtonManager._solver_observables_requested_kinds = frozenset()
        NewtonManager._solver_observables_requested_contacts = None
        NewtonManager._overflow_observables = None
        NewtonManager._overflow_accum = None
        NewtonManager._overflow_slot_count = 0
        NewtonManager._overflow_source_world_count = 0
        NewtonManager._overflow_is_shared_world = False
        NewtonManager._overflow_owner = None
        NewtonManager._deterministic_mode = wp.DeterministicMode.NOT_GUARANTEED
        NewtonManager._eval_fk = _eval_fk_unbound
        NewtonManager._reset_solver_internals_delegate = _reset_solver_internals_unbound
        NewtonManager._collision_pipeline = None
        NewtonManager._collision_cfg = None
        NewtonManager._newton_contact_sensors = {}
        NewtonManager._newton_frame_transform_sensors = []
        NewtonManager._newton_imu_sensors = []
        NewtonManager._report_contacts = False
        NewtonManager._supports_contact_sensors = True
        NewtonManager._adapter = None
        NewtonManager._post_actuator_callbacks = []
        NewtonManager._state_force_callbacks = []
        NewtonManager._staged_body_f = None
        NewtonManager._post_step_callbacks = []
        # Set by an articulation that took the ``use_newton_actuators=True``
        # branch in ``_process_actuators_cfg``.  Together with the adapter
        # check, this gates whether the decimation loop can be captured into
        # a CUDA graph (see :meth:`_is_all_graphable`).
        NewtonManager._use_newton_actuators_active = False
        NewtonManager._decimation = 1
        # Per-world reset masks
        NewtonManager._world_reset_mask = None
        NewtonManager._fk_reset_mask = None
        NewtonManager.kinematics_dirty = False
        NewtonManager._graph = None
        NewtonManager._graph_capture_pending = False
        NewtonManager.transforms_may_change_on_graph_replay = False
        NewtonManager._cable_bindings = {}
        NewtonManager._particle_ranges = {}
        NewtonManager._per_world_builder_hooks = []
        NewtonManager._up_axis = "Z"
        NewtonManager._model_changes = set()
        NewtonManager._scene_data_backend = None
        NewtonManager._cl_pending_sites = {}
        NewtonManager._cl_site_index_map = {}
        NewtonManager._world_xforms = None
        NewtonManager._cl_protos = {}
        NewtonManager._pending_extended_state_attributes = set()
        NewtonManager._active_extended_state_attributes = set()
        NewtonManager._pending_extended_contact_attributes = set()
        NewtonManager._active_extended_contact_attributes = set()
        NewtonManager._pending_observables = set()
        NewtonManager._active_observables = set()
        for key in [key for key in NewtonManager.views if key[0] is NewtonManager]:
            del NewtonManager.views[key]
        cls._solver_specific_clear()
        if NewtonManager.backend is not None:
            SimulationContext.instance().close_backend(NewtonManager.backend)
            NewtonManager.backend = None

    @classmethod
    def create_builder(
        cls, up_axis: str | None = None, *, physics_cfg: NewtonCfg | None = None, **kwargs
    ) -> ModelBuilder:
        """Create a :class:`ModelBuilder` configured with default settings.

        Forwards :class:`NewtonShapeCfg` defaults onto Newton's upstream
        ``ModelBuilder.default_shape_cfg`` via :func:`~isaaclab.utils.checked_apply`.
        Falls back to wrapper defaults when no Newton config is active so
        rough-terrain margin/gap still apply during early construction.

        Args:
            up_axis: Override for the up-axis. Defaults to ``None``, which uses
                the manager's ``_up_axis``.
            physics_cfg: Explicit builder settings; None uses the active physics configuration.
            **kwargs: Forwarded to :class:`ModelBuilder`.

        Returns:
            New builder with up-axis and per-shape defaults (gap, margin) applied.
        """
        # Resolve which NewtonShapeCfg to apply: user override if active config
        # is NewtonCfg, else the wrapper's own defaults so callers from non-Newton
        # contexts (tests, early construction) still get the rough-terrain margin.
        cfg = PhysicsManager._cfg if physics_cfg is None else physics_cfg

        builder = ModelBuilder(up_axis=up_axis or cls._up_axis, **kwargs)
        builder.default_bvh_cfg = ModelBuilder.BvhConfig(
            mesh_constructor=cfg.bvh_constructor_geometry if isinstance(cfg, NewtonCfg) else None,
            gaussian_constructor=cfg.bvh_constructor_gaussian if isinstance(cfg, NewtonCfg) else None,
            shape_constructor=cfg.bvh_constructor_scene if isinstance(cfg, NewtonCfg) else None,
            shape_flags=ShapeFlags.VISIBLE,
        )

        cls._register_builder_attributes(builder)
        shape_cfg = cfg.default_shape_cfg if isinstance(cfg, NewtonCfg) else NewtonShapeCfg()
        checked_apply(shape_cfg, builder.default_shape_cfg)
        return builder

    @classmethod
    def _register_builder_attributes(cls, builder: ModelBuilder) -> None:
        """Register custom attributes required by the active solver."""
        for solver_cls in cls._builder_attribute_solvers:
            solver_cls.register_custom_attributes(builder)

    @classmethod
    def _registers_builder_attributes_from_solver(cls, solver_cls: type[SolverBase]) -> bool:
        """Return whether this manager registers custom attributes from ``solver_cls``."""
        return solver_cls in cls._builder_attribute_solvers

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        """Subclass hook to normalize *builder* before model finalization.

        Override in solver subclasses that need to adapt imported or replicated
        builder data before :meth:`ModelBuilder.finalize` allocates model arrays.
        The default implementation is a no-op.
        """

    @classmethod
    def cl_register_site(cls, body_pattern: str | None, xform: wp.transform, *, per_world: bool = False) -> str:
        """Register a site request for injection into prototypes before replication.

        Sensors call this during ``__init__``. Sites are injected into prototype
        builders by :meth:`_cl_inject_sites` (called from ``newton_replicate``)
        before ``add_builder``, so they replicate correctly per-world.

        Identical ``(body_pattern, per_world, transform)`` registrations share sites.

        The *body_pattern* is matched against prototype-local body labels
        (e.g. ``"Robot/link.*"``) when replication is active, or against the
        flat builder's body labels in the fallback path. Wildcard patterns
        that match multiple bodies create one site per matched body.

        Args:
            body_pattern: Regex pattern matched against body labels in the
                prototype builder (e.g. ``"Robot/link0"`` or ``"Robot/finger.*"``
                for multi-body wildcards), or ``None`` for global sites
                (world-origin reference, etc.).
            xform: Site transform relative to body.
            per_world: When ``True``, ``body_pattern`` must be ``None`` and one
                bodyless site is created in each cloned world's frame.

        Returns:
            Assigned site label suffix.
        """
        if per_world and body_pattern is not None:
            raise ValueError("per_world site registration requires body_pattern=None.")
        xform_key = tuple(xform)
        key = (body_pattern, per_world, xform_key)
        if key in cls._cl_pending_sites:
            return cls._cl_pending_sites[key][0]
        label = f"ft_{len(cls._cl_pending_sites)}"
        cls._cl_pending_sites[key] = (label, xform)
        return label

    @classmethod
    def _observable_solver(cls) -> SolverBase | None:
        """Return the concrete solver that owns observables (including composite manager overrides)."""
        if NewtonManager._observable_solver_override is not None:
            return NewtonManager._observable_solver_override
        return cls._solver

    @classmethod
    def _notify_solvers(cls) -> tuple[SolverBase, ...]:
        """Return concrete solver target(s) that must receive ``notify_model_changed``."""
        if NewtonManager._notify_model_changed_delegates:
            return tuple(sub for sub in NewtonManager._notify_model_changed_delegates if sub is not None)
        return (cls._solver,) if cls._solver is not None else ()

    @classmethod
    def request_observable(cls, kind: str) -> None:
        """Request a solver observable kind (e.g. ``"body_qdd"``, ``"body_parent_f"``, ``"contact_f"``).

        Sensors and consumers may call this during ``__init__`` (before model finalization)
        or dynamically after solver initialization. Requested kinds supported by the active
        solver are allocated into :meth:`get_observables` and populated by ``solver.step()``.
        """
        kind_str = str(kind)
        solver = cls._observable_solver()
        if solver is not None:
            obs_kind_cls = getattr(solver, "ObservableKind", getattr(SolverBase, "ObservableKind", None))
            contact_f_kind = getattr(obs_kind_cls, "CONTACT_F", "contact_f")
            if kind_str in ("contact_f", contact_f_kind) and not NewtonManager._supports_contact_sensors:
                raise NotImplementedError(
                    "Contact-indexed solver observables ('contact_f') are not supported by the active coupled solver "
                    "because its rigid contacts are not exported into manager contacts."
                )
            dev = getattr(getattr(solver, "model", None), "device", None)
            if cls._is_device_capturing(dev):
                raise RuntimeError(
                    f"Cannot dynamically request solver observable {kind_str!r} while CUDA graph capture is active."
                )
        NewtonManager._pending_observables.add(kind_str)
        if solver is not None:
            NewtonManager._active_observables.add(kind_str)
            if kind_str in _SENSOR_STAGE_STATE_ATTRIBUTES:
                NewtonManager._active_extended_state_attributes.add(kind_str)
            if cls._solver_observables_need_reinit(solver):
                prev_obs = cls._solver_observables
                cls._initialize_solver_observables()
                if cls._solver_observables is not prev_obs and cls._graph is not None:
                    cls._invalidate_graph()

    @classmethod
    def request_extended_state_attribute(cls, attr: str) -> None:
        """Request an extended state attribute (e.g. ``"body_qdd"``).

        Sensors call this during ``__init__``, before model finalization.
        On Newton 1.8+, known attributes are also mapped to solver observable kinds
        and forwarded to ``builder.request_state_attributes`` only when available.

        Args:
            attr: State attribute name (e.g. ``"body_qdd"``, ``"body_parent_f"``).
        """
        cls._pending_extended_state_attributes.add(attr)
        obs_kind = _STATE_ATTR_TO_OBSERVABLE_KIND.get(attr)
        if obs_kind is not None:
            NewtonManager._pending_observables.add(obs_kind)

    @classmethod
    def request_extended_contact_attribute(cls, attr: str) -> None:
        """Request an extended contact attribute (e.g. ``"force"``).

        Sensors call this during ``__init__``, before model finalization.
        On Newton 1.8+, ``"force"`` is also mapped to ``ObservableKind.CONTACT_F``
        and forwarded to ``builder.request_contact_attributes`` only when available.

        Args:
            attr: Contact attribute name.
        """
        cls._pending_extended_contact_attributes.add(attr)
        obs_kind = _CONTACT_ATTR_TO_OBSERVABLE_KIND.get(attr)
        if obs_kind is not None:
            NewtonManager._pending_observables.add(obs_kind)

    @classmethod
    def _cl_inject_sites(
        cls,
        main_builder: ModelBuilder,
        source_builders: dict[str, ModelBuilder],
    ) -> tuple[dict[str, int], dict[int, dict[str, list[int]]], dict[str, wp.transform]]:
        """Inject registered sites into source builders or an explicitly supplied main builder.

        Body sites are matched against source builders, then the main builder containing
        shared assets. Bodyless global sites are added to *main_builder* with ``body=-1``.

        Returns builder-local shape indices so that ``newton_replicate`` can
        compute final indices during replication without a second pattern match.

        Pending requests are cleared after processing.

        Args:
            main_builder: Top-level builder that receives global sites.
            source_builders: ``{source_path: ModelBuilder}`` source builders.

        Returns:
            Tuple of ``(global_site_indices, source_site_indices, env_root_sites)`` where
            *global_site_indices* maps ``{label: main_builder_shape_idx}``,
            *source_site_indices* maps ``{id(builder): {label: [builder_shape_idx, ...]}}``,
            and *env_root_sites* maps ``{label: env_root_relative_transform}``.
        """
        global_site_indices: dict[str, int] = {}
        source_site_indices: dict[int, dict[str, list[int]]] = {}

        env_root_sites: dict[str, wp.transform] = {}

        for (body_pattern, per_world, _xform_key), (label, xform) in cls._cl_pending_sites.items():
            if per_world:
                env_root_sites[label] = xform
                continue
            if body_pattern is None:
                site_idx = main_builder.add_site(body=-1, xform=xform, label=label)
                global_site_indices[label] = site_idx
                continue

            any_matched = False
            for source_builder in (*source_builders.values(), main_builder):
                if source_builder is main_builder and any_matched:
                    break
                matched_indices, matched_names = resolve_matching_names(
                    body_pattern, source_builder.body_label, raise_when_no_match=False
                )
                if not matched_indices:  # Pattern has no matches in this source builder
                    continue

                any_matched = True
                site_indices: list[int] = []
                for body_idx, body_name in zip(matched_indices, matched_names):
                    site_label = f"{body_name}/{label}"
                    source_site_idx = source_builder.add_site(body=body_idx, xform=xform, label=site_label)
                    site_indices.append(source_site_idx)
                    logger.debug(f"Injected site '{site_label}' into builder")
                source_site_indices.setdefault(id(source_builder), {})[label] = site_indices

            if not any_matched:
                raise ValueError(f"Site '{label}' with body_pattern '{body_pattern}' matched no builder bodies.")

        cls._cl_pending_sites.clear()
        return global_site_indices, source_site_indices, env_root_sites

    @classmethod
    def _is_device_capturing(cls, device: Any = None) -> bool:
        """Return whether the active Warp CUDA stream/device is currently recording a graph."""
        dev = device if device is not None else PhysicsManager._device
        if dev is None and cls._solver is not None:
            dev = getattr(getattr(cls._solver, "model", None), "device", None)
        if dev is None:
            return False
        if isinstance(dev, str):
            try:
                dev = wp.get_device(dev)
            except Exception:
                return False
        if not getattr(dev, "is_cuda", False):
            return False
        if getattr(dev, "is_capturing", False):
            return True
        stream = getattr(dev, "stream", None)
        return bool(stream is not None and getattr(stream, "is_capturing", False))

    @classmethod
    def get_attribute_notify_flags(
        cls,
        attr_name: str,
        *,
        model: Model | None = None,
    ) -> ModelFlags | int | None:
        """Resolve ``ModelFlags`` required after editing a model attribute in place.

        Delegates to ``Model.get_attribute_notify_flags(attr_name)`` on Newton 1.9+
        and falls back to the reviewed built-in attribute map on installed Newton 1.8.
        Returns ``0`` / ``ModelFlags.NONE`` when solvers read the attribute every step,
        or ``None`` when no flag covers the attribute (solver rebuild required).
        """
        target_model = model if model is not None else cls.get_model()
        if target_model is None:
            raise RuntimeError("Newton model is not initialized.")
        native_fn = getattr(target_model, "get_attribute_notify_flags", None)
        if callable(native_fn):
            return native_fn(attr_name)
        namespace, sep, attribute = attr_name.rpartition(":")
        owner = getattr(target_model, namespace, None) if sep else target_model
        if owner is None or not hasattr(owner, attribute):
            raise KeyError(f"No model attribute '{attr_name}' exists")
        if attr_name in _FALLBACK_MODEL_ATTRIBUTE_NOTIFY_FLAGS:
            raw_flags = _FALLBACK_MODEL_ATTRIBUTE_NOTIFY_FLAGS[attr_name]
            try:
                return ModelFlags(raw_flags)
            except ValueError:
                return int(raw_flags)
        if sep and namespace == "mpm":
            try:
                return ModelFlags(_PARTICLE_PROPERTIES_FLAG)
            except ValueError:
                return int(_PARTICLE_PROPERTIES_FLAG)
        return None

    @classmethod
    def is_notify_model_changed_graphable(
        cls,
        flags: ModelFlags | int,
        *,
        solver: SolverBase | None = None,
    ) -> bool:
        """Return whether ``solver.notify_model_changed(flags)`` is safe inside CUDA graph capture.

        Delegates to ``SolverBase.is_notify_model_changed_graphable(flags)`` when present
        (Newton 1.9+) and uses a conservative fallback on installed Newton 1.8 (graphable
        only for zero flags or solvers using the no-op base ``notify_model_changed``).
        """
        flags_int = int(flags)
        if flags_int == 0:
            return True
        if solver is None:
            targets = cls._notify_solvers()
            if not targets:
                return False
            return all(cls.is_notify_model_changed_graphable(flags_int, solver=sub) for sub in targets)
        target_solver = solver
        graphable_fn = getattr(target_solver, "is_notify_model_changed_graphable", None)
        if callable(graphable_fn):
            return bool(graphable_fn(flags_int))
        notify_fn = getattr(target_solver, "notify_model_changed", None)
        if (
            notify_fn is None
            or getattr(type(target_solver), "notify_model_changed", None) is SolverBase.notify_model_changed
        ):
            return True
        return False

    @classmethod
    def classify_model_change(
        cls,
        change: ModelFlags | int | str,
        *,
        model: Model | None = None,
        solver: SolverBase | None = None,
    ) -> dict[str, Any]:
        """Classify a model edit (attribute name or ``ModelFlags``) by CUDA graph compatibility."""
        attr_name: str | None = None
        if isinstance(change, str):
            attr_name = change
            resolved = cls.get_attribute_notify_flags(change, model=model)
            if resolved is None:
                return {
                    "attribute": attr_name,
                    "flags": None,
                    "category": "rebuild_required",
                    "graphable": False,
                    "requires_graph_invalidation": True,
                }
            flags_int = int(resolved)
        else:
            flags_int = int(change)
        if flags_int == 0:
            return {
                "attribute": attr_name,
                "flags": 0,
                "category": "none",
                "graphable": True,
                "requires_graph_invalidation": False,
            }
        graphable = cls.is_notify_model_changed_graphable(flags_int, solver=solver)
        return {
            "attribute": attr_name,
            "flags": flags_int,
            "category": "graphable" if graphable else "non_graphable",
            "graphable": graphable,
            "requires_graph_invalidation": not graphable,
        }

    @classmethod
    def assert_notify_model_changed_graphable(cls, change: ModelFlags | int | str) -> None:
        """Preflight capture graphability before enqueueing mutations that require notification."""
        targets = cls._notify_solvers()
        if not targets:
            return
        info = cls.classify_model_change(change)
        if info["category"] == "rebuild_required":
            raise ValueError(
                f"Model attribute {change!r} has no notify_model_changed flag; rebuild the solver instead."
            )
        flags_int = int(info["flags"])
        if flags_int == 0:
            return
        solver_dev = getattr(getattr(targets[0], "model", None), "device", None)
        dev = solver_dev if solver_dev is not None else PhysicsManager._device
        if cls._is_device_capturing(dev) and not info["graphable"]:
            solver_names = ", ".join(type(sub).__name__ for sub in targets)
            raise RuntimeError(
                f"{solver_names}.notify_model_changed(0x{flags_int:x}) is not CUDA-graph "
                "capturable; execute outside graph capture and recapture."
            )

    @classmethod
    def notify_model_changed(
        cls,
        change: ModelFlags | int | str,
        *,
        invalidate_graph_on_non_graphable: bool = True,
    ) -> dict[str, Any]:
        """Notify the active solver immediately with CUDA graphability gating.

        Non-graphable notifications raise inside CUDA graph capture and invalidate
        any cached step graph when executed outside capture so the next step recaptures.
        """
        info = cls.classify_model_change(change)
        if info["category"] == "rebuild_required":
            raise ValueError(
                f"Model attribute {change!r} has no notify_model_changed flag; rebuild the solver instead."
            )
        flags_int = int(info["flags"])
        targets = cls._notify_solvers()
        if flags_int == 0 or not targets:
            return info
        solver_dev = getattr(getattr(targets[0], "model", None), "device", None)
        dev = solver_dev if solver_dev is not None else PhysicsManager._device
        capturing = cls._is_device_capturing(dev)
        if capturing and not info["graphable"]:
            solver_names = ", ".join(type(sub).__name__ for sub in targets)
            raise RuntimeError(
                f"{solver_names}.notify_model_changed(0x{flags_int:x}) is not CUDA-graph "
                "capturable; execute outside graph capture and recapture."
            )
        device_ctx = wp.ScopedDevice(dev) if dev is not None else contextlib.nullcontext()
        with device_ctx:
            for sub in targets:
                sub.notify_model_changed(flags_int)
        if (
            not capturing
            and invalidate_graph_on_non_graphable
            and info["requires_graph_invalidation"]
            and cls._graph is not None
        ):
            cls._invalidate_graph()
        return info

    @classmethod
    def flush_model_changes(cls) -> int:
        """Flush queued model change notifications with graphability gating and invalidation."""
        if not cls._model_changes:
            return 0
        merged_flags = 0
        for change in cls._model_changes:
            if change in cls._ignored_model_changes and change not in cls._warned_model_changes:
                logger.warning(cls._ignored_model_changes[change])
                cls._warned_model_changes.add(change)
            merged_flags |= int(change)
        targets = cls._notify_solvers()
        if merged_flags and targets:
            solver_dev = getattr(getattr(targets[0], "model", None), "device", None)
            dev = solver_dev if solver_dev is not None else PhysicsManager._device
            capturing = cls._is_device_capturing(dev)
            graphable = cls.is_notify_model_changed_graphable(merged_flags)
            if capturing and not graphable:
                raise RuntimeError(
                    f"Cannot flush non-graphable model changes 0x{merged_flags:x} during CUDA graph capture; "
                    "flush outside graph capture and recapture."
                )
            device_ctx = wp.ScopedDevice(dev) if dev is not None else contextlib.nullcontext()
            with device_ctx:
                for sub in targets:
                    sub.notify_model_changed(merged_flags)
            if not capturing and not graphable and cls._graph is not None:
                cls._invalidate_graph()
        NewtonManager._model_changes = set()
        return merged_flags

    @classmethod
    def add_model_change(cls, change: ModelFlags | int | str) -> None:
        """Register a model change (``ModelFlags`` bitmask or model attribute name) to notify the solver."""
        if isinstance(change, str):
            resolved = cls.get_attribute_notify_flags(change)
            if resolved is None:
                raise ValueError(
                    f"Model attribute {change!r} has no notify_model_changed flag; rebuild the solver instead."
                )
            if int(resolved) == 0:
                return
            change = resolved
        if int(change) == 0:
            return
        if cls._is_device_capturing():
            if cls._solver is None or not cls.is_notify_model_changed_graphable(change):
                raise RuntimeError(
                    f"Cannot notify non-graphable model change 0x{int(change):x} during CUDA graph capture; "
                    "apply the model change outside capture and recapture."
                )
            cls._solver.notify_model_changed(int(change))
            return
        cls._model_changes.add(change)

    @classmethod
    def invalidate_fk(
        cls,
        env_mask: wp.array | None = None,
        env_ids: wp.array | None = None,
        articulation_ids: wp.array | None = None,
        world_ids: wp.array | None = None,
    ) -> None:
        """Mark environments as needing FK recomputation and solver reset.

        Called by asset write methods that modify joint coordinates or root
        transforms. The masks are consumed by the next forward, raw-state,
        rendering, or physics-step boundary.

        Args:
            env_mask: Boolean mask of dirtied environments. Shape ``(num_envs,)``.
                Used by ``_mask`` write methods.
            env_ids: Integer indices of dirtied environments.
                Used by ``_index`` write methods.
            articulation_ids: Mapping from ``(world, arti)`` to model articulation
                index. Shape ``(world_count, count_per_world)``. Obtained from
                ``ArticulationView.articulation_ids``.
            world_ids: Optional mapping from view rows to original model worlds.
        """
        cls._mark_transforms_changed()

        if cls._world_reset_mask is None or cls._fk_reset_mask is None:
            return
        NewtonManager.kinematics_dirty = True

        if articulation_ids is not None and world_ids is not None and env_mask is not None:
            wp.launch(
                _or_indexed_reset_masks,
                dim=articulation_ids.shape,
                inputs=[env_mask, world_ids, articulation_ids],
                outputs=[NewtonManager._world_reset_mask, NewtonManager._fk_reset_mask],
                device=PhysicsManager._device,
            )
        elif articulation_ids is not None and world_ids is not None and env_ids is not None:
            wp.launch(
                _SCATTER_INDEXED_RESET_MASKS.select(env_ids),
                dim=(env_ids.shape[0], articulation_ids.shape[1]),
                inputs=[env_ids, world_ids, articulation_ids],
                outputs=[NewtonManager._world_reset_mask, NewtonManager._fk_reset_mask],
                device=PhysicsManager._device,
            )
        elif articulation_ids is not None and env_mask is not None:
            wp.launch(
                _or_reset_masks_from_mask,
                dim=articulation_ids.shape,
                inputs=[env_mask, articulation_ids],
                outputs=[NewtonManager._world_reset_mask, NewtonManager._fk_reset_mask],
                device=PhysicsManager._device,
            )
        elif articulation_ids is not None and env_ids is not None:
            wp.launch(
                _scatter_reset_masks_from_ids_kernel(env_ids),
                dim=(env_ids.shape[0], articulation_ids.shape[1]),
                inputs=[env_ids, articulation_ids],
                outputs=[NewtonManager._world_reset_mask, NewtonManager._fk_reset_mask],
                device=PhysicsManager._device,
            )
        else:
            # Fallback: no topology info — mark everything dirty
            NewtonManager._world_reset_mask[: cls.backend.model.world_count].fill_(True)
            NewtonManager._fk_reset_mask.fill_(True)

    @classmethod
    def invalidate_body_state(
        cls, env_ids: wp.array(dtype=wp.int32) | None = None, env_mask: wp.array(dtype=wp.bool) | None = None
    ) -> None:
        """Mark selected maximal-coordinate body state as changed without requesting FK.

        Args:
            env_ids: Integer indices of dirtied environments. Used by index write methods.
            env_mask: Boolean mask of dirtied environments. Used by mask write methods.
        """
        cls._mark_transforms_changed()
        if cls._world_reset_mask is None:
            return
        NewtonManager.kinematics_dirty = True
        if env_mask is not None:
            wp.launch(
                _or_world_reset_mask_from_mask,
                dim=env_mask.shape[0],
                inputs=[env_mask],
                outputs=[NewtonManager._world_reset_mask],
                device=PhysicsManager._device,
            )
        elif env_ids is not None:
            wp.launch(
                _scatter_world_reset_mask_from_ids,
                dim=env_ids.shape[0],
                inputs=[env_ids],
                outputs=[NewtonManager._world_reset_mask],
                device=PhysicsManager._device,
            )
        else:
            NewtonManager._world_reset_mask[: cls.backend.model.world_count].fill_(True)

    @classmethod
    def _drain_stale_cuda_error(cls) -> None:
        """Clear a stale CUDA error latched on the device before (re)initialization.

        Warp 1.15 leaves the per-thread CUDA error uncleared when
        ``wp_free_device_async`` fails to add a graph memory free node while a
        capture is still registered (its "capture ended" sibling branch clears
        the identical error as benign), and the next Warp array copy then
        surfaces that stale error as its own failure, aborting simulation
        initialization. Draining here keeps a prior simulation lifecycle's
        latched error from poisoning this one. Remove once the upstream Warp
        fix lands.
        """
        device = wp.get_device(str(PhysicsManager._device))
        if not device.is_cuda:
            return
        # Private Warp API: the drain primitives are not exposed publicly; getting the
        # device above guarantees the runtime is initialized. Guard the whole private
        # interaction so a future Warp internals reshuffle degrades to a skipped drain
        # rather than hard-failing simulation start.
        try:
            from warp._src.context import runtime as _wp_runtime

            core = _wp_runtime.core
            # wp_cuda_context_check drains via cudaGetLastError() but returns the
            # post-sync error state (0 once a non-sticky error was drained), and its
            # internal check_cuda() prints the drained error verbatim to stderr;
            # suppress the print and diff Warp's error buffer to report the drain.
            before = core.wp_get_error_string()
            was_enabled = bool(core.wp_is_error_output_enabled())
            core.wp_set_error_output_enabled(0)
            try:
                persistent = core.wp_cuda_context_check(device.context)
            finally:
                core.wp_set_error_output_enabled(1 if was_enabled else 0)
            after = core.wp_get_error_string()
        except (ImportError, AttributeError) as exc:
            logger.warning("Skipping stale CUDA error drain; Warp internals unavailable: %s", exc)
            return

        if persistent != 0:
            logger.error(
                "CUDA error %d persists after drain; the device context is likely unrecoverable: %s",
                persistent,
                after.decode(errors="replace"),
            )
        elif after != before:
            logger.warning(
                "Drained stale CUDA error latched by a prior lifecycle: %s (last Warp error recorded before drain: %s)",
                after.decode(errors="replace"),
                before.decode(errors="replace") or "<none>",
            )

    @classmethod
    def start_simulation(cls) -> None:
        """Start simulation by finalizing model and initializing state.

        This function finalizes the model and initializes the simulation state.
        Note: Collision pipeline is initialized later in initialize_solver() after
        we determine whether the solver needs external collision detection.
        """
        sim = SimulationContext.instance()
        cfg = NewtonBackendCfg(physics_cfg=sim.cfg.physics, device=sim.device)
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=cfg.physics_cfg))
        cls._drain_stale_cuda_error()

        logger.info("Dispatching MODEL_INIT callbacks")
        cls.dispatch_event(PhysicsEvent.MODEL_INIT)

        # Explicit builders and MODEL_INIT callbacks use the same site import as clone prototypes.
        if cls._cl_pending_sites:
            global_sites, body_sites, world_sites = cls._cl_inject_sites(builder, {})
            cls._cl_site_index_map.update((label, (index, None)) for label, index in global_sites.items())
            cls._cl_site_index_map.update(
                (label, (None, [indices])) for label, indices in body_sites.get(id(builder), {}).items()
            )
            for label, xform in world_sites.items():
                index = builder.add_site(body=-1, xform=xform, label=label)
                cls._cl_site_index_map[label] = (None, [[index]])

        device = PhysicsManager._device
        logger.info(f"Finalizing model on device: {device}")
        builder.up_axis = Axis.from_string(cls._up_axis)
        # Forward pending extended attribute / observable requests and clear pending sets.
        # Active sets are retained because initialize_solver() runs afterwards and must know
        # which observables to allocate and which sensors depend on MuJoCo's sensor stage.
        if cls._pending_observables:
            NewtonManager._active_observables |= cls._pending_observables
            NewtonManager._active_extended_state_attributes |= (
                cls._pending_observables & _SENSOR_STAGE_STATE_ATTRIBUTES
            )
            NewtonManager._pending_observables = set()
        if cls._pending_extended_state_attributes:
            request_state_attrs = getattr(builder, "request_state_attributes", None)
            if callable(request_state_attrs):
                request_state_attrs(*sorted(cls._pending_extended_state_attributes))
            NewtonManager._active_extended_state_attributes |= cls._pending_extended_state_attributes
            for attr in cls._pending_extended_state_attributes:
                obs_kind = _STATE_ATTR_TO_OBSERVABLE_KIND.get(attr)
                if obs_kind is not None:
                    NewtonManager._active_observables.add(obs_kind)
            NewtonManager._pending_extended_state_attributes = set()
        cls._prepare_builder_for_finalize(builder)
        if cls._pending_extended_contact_attributes:
            request_contact_attrs = getattr(builder, "request_contact_attributes", None)
            if callable(request_contact_attrs):
                request_contact_attrs(*sorted(cls._pending_extended_contact_attributes))
            NewtonManager._active_extended_contact_attributes |= cls._pending_extended_contact_attributes
            for attr in cls._pending_extended_contact_attributes:
                obs_kind = _CONTACT_ATTR_TO_OBSERVABLE_KIND.get(attr)
                if obs_kind is not None:
                    NewtonManager._active_observables.add(obs_kind)
            NewtonManager._pending_extended_contact_attributes = set()
        with Timer(
            name="newton_finalize_builder",
            msg="Finalize builder took:",
            activity="Finalizing physics model",
            synchronize="both",
            device=device,
        ):
            NewtonManager.backend = sim.get_or_create_backend(cfg)
            cls.backend.particle_ranges = cls._particle_ranges
            cls.backend.model.set_gravity(cls._gravity_vector)
            if cls._num_envs is not None:
                cls.backend.model.num_envs = cls._num_envs
            NewtonManager._num_envs = cls.backend.model.num_envs
        # The initial body-state update from joint coordinates is deferred to the tail of
        # initialize_solver(), where it runs through the solver-specialized FK delegate after the solver is initialized.

        # The single global actuator adapter is built lazily on the first
        # call to ``activate_newton_actuator_path`` from any Newton-fast-path
        # articulation after this point. Assign through the explicit base
        # class so external readers (which import ``NewtonManager`` directly)
        # observe the canonical state regardless of which subclass is active.
        NewtonManager._adapter = None
        NewtonManager._use_newton_actuators_active = False

        # Newton's final reset-mask slot selects global entities in world -1.
        # Isaac Lab resets local environments only, so that slot remains false.
        NewtonManager._world_reset_mask = wp.zeros(cls.backend.model.world_count + 1, dtype=wp.bool, device=device)
        NewtonManager._fk_reset_mask = wp.zeros(cls.backend.model.articulation_count, dtype=wp.bool, device=device)

        cls._scene_data_backend.initialize_geometry()
        logger.info("Dispatching PHYSICS_READY callbacks")
        cls.dispatch_event(PhysicsEvent.PHYSICS_READY)

    @classmethod
    def _inject_terrain_heightfields(
        cls, stage: Usd.Stage, builder: ModelBuilder, *, root_paths: Sequence[str]
    ) -> list[str]:
        """Replace height-field-tagged terrain colliders with Newton heightfields.

        Scans the stage for prims carrying the ``newton:heightfield:resolution``
        attribute authored by :class:`~isaaclab.terrains.TerrainImporter`. For each,
        the collision mesh is rasterized into a :class:`newton.Heightfield` through
        :meth:`newton.Heightfield.create_from_mesh` and added to *builder* as a
        static heightfield shape. The tagged prim paths are returned so the caller
        can exclude them from ``add_usd`` -- otherwise the terrain would be imported
        twice (once as a mesh, once as a heightfield).

        Heightfields compile on the MuJoCo solver roughly two orders of magnitude
        faster than the equivalent multi-hundred-thousand-vertex terrain mesh while
        colliding identically at the same horizontal resolution.

        Args:
            stage: The USD stage being imported.
            builder: The Newton model builder receiving the heightfield shapes.
            root_paths: Concrete subtree roots to scan.

        Returns:
            Prim paths of terrain colliders that were converted to heightfields.
        """
        ignore_paths: list[str] = []
        xform_cache = UsdGeom.XformCache()
        for prim in (prim for root_path in root_paths for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path))):
            attr = prim.GetAttribute("newton:heightfield:resolution")
            if not attr or not attr.HasAuthoredValue():
                continue
            resolution = float(attr.Get())
            # Locate the collision mesh under the tagged prim.
            if prim.IsA(UsdGeom.Mesh):
                mesh_prim = prim
            else:
                mesh_prim = next((p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)), None)
            if mesh_prim is None:
                continue
            mesh = UsdGeom.Mesh(mesh_prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            # Transform vertices into world frame (USD uses row-vector convention).
            mat = np.array(xform_cache.GetLocalToWorldTransform(mesh_prim), dtype=np.float64).reshape(4, 4)
            world = (points @ mat[:3, :3] + mat[3, :3]).astype(np.float32)
            device = str(PhysicsManager._device)
            wp_mesh = wp.Mesh(
                points=wp.array(world, dtype=wp.vec3, device=device),
                indices=wp.array(faces, dtype=wp.int32, device=device),
            )
            heightfield, xform = Heightfield.create_from_mesh(wp_mesh, resolution)
            builder.add_shape_heightfield(heightfield=heightfield, xform=xform)
            logger.info(
                "Converted terrain collider %s (%d faces) to a %dx%d heightfield.",
                prim.GetPath().pathString,
                faces.shape[0] // 3,
                heightfield.nrow,
                heightfield.ncol,
            )
            ignore_paths.append(prim.GetPath().pathString)
        return ignore_paths

    @classmethod
    def _get_usd_import_schema_resolvers(cls) -> list[SchemaResolver]:
        """Return ordered schema resolvers for physics-model USD imports.

        MJC is enabled for managers that register ``SolverMuJoCo`` attributes.
        Visualization and articulation-ordering builders keep their fixed pair
        because solver attributes do not affect their outputs.
        """
        resolvers: list[SchemaResolver] = [SchemaResolverNewton(), SchemaResolverPhysx()]
        if cls._registers_builder_attributes_from_solver(SolverMuJoCo):
            resolvers.append(SchemaResolverMjc())
        return resolvers

    @classmethod
    def instantiate_builder_from_stage(cls):
        """Import the explicitly declared clone plan into the Newton builder."""
        cloner.replicate(PhysicsManager._sim.get_clone_plan())

    @staticmethod
    def _model_supports_auto_sap(
        model: Model | Any, pipeline_args: dict[str, Any] | None = None
    ) -> tuple[bool, int]:
        """Return ``(eligible, pair_count)`` for conditional SAP broad-phase selection.

        SAP is eligible ONLY when exact semantic equivalence to ``broad_phase="explicit"``
        is provably guaranteed AND the model meets the empirically verified GPU speedup
        thresholds:

        - No explicit ``shape_pairs_filtered`` / ``narrow_phase`` / ``body_pair_reduction``
          / hydroelastic / speculative displacement-cap options (SAP ignores
          ``shape_pairs_filtered`` and clamps speculative sort-axis projection).
        - No ``shape_contact_pairs`` override on ``model`` or any ``ModelView`` ancestor,
          no body variant rows, and no ``BodyFlags.PROXY`` bodies.
        - Live ``shape_world`` (all ``>= -1``), ``ShapeFlags.COLLIDE_SHAPES`` bits,
          ``shape_collision_group``, ``shape_body``, and ``shape_collision_filter_pairs``
          match the finalized ``_ShapeContactPairs`` topology exactly.
        - CUDA device, ``total_pairs >= _AUTO_SAP_MIN_TOTAL_PAIRS``,
          ``busiest_world_shapes >= _AUTO_SAP_MIN_WORLD_SHAPES``, and bounded SAP padding
          (``total_pairs >= _AUTO_SAP_MIN_PAIRS_PER_PADDED_ELEMENT * padded_sap_elements``).
        """
        args = pipeline_args or {}
        if (
            args.get("shape_pairs_filtered") is not None
            or args.get("shape_pairs_max") is not None
            or args.get("narrow_phase") is not None
            or args.get("body_pair_reduction") is not None
            or args.get("sdf_hydroelastic_config") is not None
            or args.get("speculative_contact_gap_max") is not None
        ):
            return False, 0
        if model is None or getattr(model, "shape_count", 0) <= 1 or getattr(model, "shape_world", None) is None:
            return False, 0
        device = getattr(model, "device", None)
        if device is None or not getattr(device, "is_cuda", False):
            return False, 0
        if getattr(model, "_has_variant_rows", False):
            return False, 0

        # Walk any ModelView chain to ensure no custom pair or filter overrides exist.
        cur = model
        while True:
            overrides = vars(cur).get("_overrides")
            if overrides is None:
                break
            parent = vars(cur).get("_parent")
            if "shape_contact_pairs" in overrides:
                return False, 0
            if "shape_collision_filter_pairs" in overrides and overrides["shape_collision_filter_pairs"] is not getattr(
                parent, "shape_collision_filter_pairs", None
            ):
                return False, 0
            if parent is None:
                break
            cur = parent
        root = cur

        topology = getattr(root, "_shape_contact_pair_data", None)
        if topology is None:
            return False, 0
        shape_count = int(model.shape_count)
        if len(topology.shape_body) != shape_count:
            return False, 0

        pair_count = int(topology.counts.sum())
        cached_pairs = getattr(root, "_shape_contact_pairs", None)
        if cached_pairs is not None and len(cached_pairs) != pair_count:
            return False, 0
        if pair_count < _AUTO_SAP_MIN_TOTAL_PAIRS:
            return False, pair_count

        body_flags = getattr(model, "body_flags", None)
        if body_flags is not None and body_flags.shape[0] > 0:
            if np.any((body_flags.numpy() & int(BodyFlags.PROXY)) != 0):
                return False, pair_count

        shape_world = model.shape_world.numpy()
        if shape_world.shape[0] != shape_count or not np.array_equal(shape_world, topology.shape_world):
            return False, pair_count
        if np.any(shape_world < -1):
            return False, pair_count

        shape_flags_arr = getattr(model, "shape_flags", None)
        if shape_flags_arr is None:
            return False, pair_count
        shape_flags = shape_flags_arr.numpy()
        if shape_flags.shape[0] != shape_count:
            return False, pair_count
        if np.any((shape_flags & int(ShapeFlags.HYDROELASTIC)) != 0):
            return False, pair_count
        colliding = (shape_flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        if not np.array_equal(colliding, (topology.shape_flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0):
            return False, pair_count

        shape_group_arr = getattr(model, "shape_collision_group", None)
        if shape_group_arr is None:
            return False, pair_count
        if not np.array_equal(shape_group_arr.numpy(), topology.shape_group):
            return False, pair_count

        shape_body_arr = getattr(model, "shape_body", None)
        if shape_body_arr is None:
            return False, pair_count
        if not np.array_equal(np.maximum(shape_body_arr.numpy(), -1), topology.shape_body):
            return False, pair_count

        filter_arr = model.shape_collision_filter_pairs_array()
        if filter_arr.shape[0] != topology.filter_pairs.shape[0]:
            return False, pair_count
        if filter_arr.shape[0] > 0:
            live_packed = (filter_arr[:, 0].astype(np.int64) << 32) | filter_arr[:, 1].astype(np.int64)
            if not np.array_equal(live_packed, topology.filter_pairs):
                return False, pair_count

        # Mirror BroadPhaseSAP's per-world segment sizing to verify per-world density and padding.
        sw_colliding = shape_world[colliding]
        n_global = int(np.count_nonzero(sw_colliding == -1))
        local_worlds = sw_colliding[sw_colliding >= 0]
        if local_worlds.size > 0:
            _, world_counts = np.unique(local_worlds, return_counts=True)
            num_segments = int(world_counts.size) + 1
            busiest_world_shapes = max(int(world_counts.max()) + n_global, n_global)
        else:
            num_segments = 1 if n_global > 0 else 0
            busiest_world_shapes = n_global

        if busiest_world_shapes < _AUTO_SAP_MIN_WORLD_SHAPES or num_segments <= 0:
            return False, pair_count

        padded_max = busiest_world_shapes
        if 1 <= padded_max <= 512:
            if padded_max <= 32:
                padded_max = 32
            elif padded_max <= 64:
                padded_max = 64
            elif padded_max <= 128:
                padded_max = 128
            elif padded_max <= 256:
                padded_max = 256
            else:
                padded_max = 512
        padded_sap_elements = num_segments * padded_max
        if padded_sap_elements <= 0 or pair_count < _AUTO_SAP_MIN_PAIRS_PER_PADDED_ELEMENT * padded_sap_elements:
            return False, pair_count

        return True, pair_count

    @classmethod
    def _resolve_default_broad_phase_options(
        cls, model: Model | Any, pipeline_args: dict[str, Any]
    ) -> dict[str, Any]:
        """Resolve default broad-phase mode, upgrading to SAP only when provably equivalent and faster."""
        if pipeline_args.get("broad_phase") not in (None, "explicit"):
            return pipeline_args
        eligible, pair_count = cls._model_supports_auto_sap(model, pipeline_args)
        if eligible:
            pipeline_args["broad_phase"] = "sap"
            # Exact legal-pair count is an airtight zero-overflow upper bound on SAP candidate pairs
            # and strictly <= _compute_per_world_shape_pairs_max(model), without materializing pairs.
            if pipeline_args.get("shape_pairs_max") is None and pair_count > 0:
                pipeline_args["shape_pairs_max"] = pair_count
        else:
            pipeline_args["broad_phase"] = "explicit"
        return pipeline_args

    @classmethod
    def _create_contacts(
        cls,
        rigid_contact_max: int,
        soft_contact_max: int = 0,
        *,
        device: Any = None,
    ) -> Contacts:
        """Construct a ``Contacts`` container compatible with both Newton 1.8 and 1.9."""
        kwargs: dict[str, Any] = {
            "rigid_contact_max": rigid_contact_max,
            "soft_contact_max": soft_contact_max,
            "device": PhysicsManager._device if device is None else device,
        }
        model = cls.backend.model if cls.backend is not None else None
        get_req = getattr(model, "get_requested_contact_attributes", None) if model is not None else None
        if callable(get_req) and "requested_attributes" in inspect.signature(Contacts.__init__).parameters:
            req_attrs = get_req()
            if req_attrs:
                kwargs["requested_attributes"] = req_attrs
        return Contacts(**kwargs)

    @classmethod
    def _initialize_contacts(cls) -> None:
        """Initialize contacts using Newton's :class:`CollisionPipeline`.

        This default implementation handles solvers that rely on Newton's
        unified collision pipeline (XPBD, Featherstone, and MuJoCo with
        ``use_mujoco_contacts=False``).  Solver subclasses with internal
        contact handling (e.g. :class:`NewtonMJWarpManager` when
        ``use_mujoco_contacts=True``) override this method to allocate a
        :class:`Contacts` object sized to the solver's internal contact buffer.
        """
        if not cls._needs_collision_pipeline:
            return
        pipeline_args: dict[str, Any] = {"broad_phase": "explicit"}
        if cls._collision_cfg is not None:
            pipeline_args = cls._collision_cfg.to_pipeline_args()
        elif cls._collision_pipeline is None:
            cls._resolve_default_broad_phase_options(cls.backend.model, pipeline_args)
        else:
            pipeline_args["broad_phase"] = cls._collision_pipeline.broad_phase_mode
            if pipeline_args["broad_phase"] in ("sap", "nxn"):
                pipeline_args["shape_pairs_max"] = cls._collision_pipeline.shape_pairs_max
        NewtonManager._collision_deterministic_mode = merge_collision_deterministic(
            pipeline_args,
            cls._deterministic_mode,
            cls._collision_cfg,
        )
        if cls._collision_pipeline is None:
            NewtonManager._collision_pipeline = CollisionPipeline(cls.backend.model, **pipeline_args)
        if cls._contacts is None:
            NewtonManager._contacts = cls._collision_pipeline.contacts()
            # Grow the collision-pipeline contact buffer to the solver's max when the
            # solver (e.g. MuJoCo/mujoco_warp) requires more contacts than the pipeline
            # auto-estimate. Without this, the RSL-RL sensor path (use_mujoco_contacts=
            # False) sizes _contacts from the pipeline alone and solver.update_contacts()
            # raises when naconmax (nconmax * num_envs) exceeds rigid_contact_max.
            # Mirrors the mjwarp_manager.py override for the use_mujoco_contacts=True path.
            _solver = cls._solver
            if _solver is not None and hasattr(_solver, "get_max_contact_count"):
                _need = _solver.get_max_contact_count()
                if _need > NewtonManager._contacts.rigid_contact_max:
                    if pipeline_args.get("deterministic"):
                        # In deterministic mode, CollisionPipeline sizes _sort_key_array from rigid_contact_max at
                        # construction. Rebuild so the sort and contact buffers retain matching capacity; replacing
                        # Contacts alone would leave the sorting buffer undersized.
                        pipeline_args["rigid_contact_max"] = _need
                        NewtonManager._collision_pipeline = CollisionPipeline(cls.backend.model, **pipeline_args)
                        NewtonManager._contacts = cls._collision_pipeline.contacts()
                    else:
                        NewtonManager._contacts = cls._create_contacts(
                            rigid_contact_max=_need,
                            soft_contact_max=0,
                            device=PhysicsManager._device,
                        )

    # ----- Solver construction (subclass contract) ------------------------

    @classmethod
    def _create_solver(cls, model: Model, solver_cfg) -> SolverBase:
        """Construct a solver without changing the active manager state.

        Solver-manager subclasses override this hook so nested consumers can
        reuse their typed construction logic through ``solver_cfg.class_type``.
        """
        raise NotImplementedError(f"{cls.__name__} does not implement solver construction.")

    @classmethod
    @abstractmethod
    def _build_solver(cls, model: Model, solver_cfg) -> None:
        """Construct the solver this manager owns and assign it onto the base class.

        Subclasses must populate the canonical :class:`NewtonManager` slots:

        * :attr:`NewtonManager._solver` — the constructed :class:`SolverBase`
          instance.
        * :attr:`NewtonManager._use_single_state` — ``True`` if the solver
          steps in-place on a single :class:`State` (e.g. MuJoCo); ``False``
          if it needs separate input/output states (e.g. XPBD, Featherstone,
          Kamino).
        * :attr:`NewtonManager._needs_collision_pipeline` — ``True`` if the
          manager owns Newton's :class:`CollisionPipeline` for contact
          generation; ``False`` if the solver runs internal collision
          detection (MuJoCo internal contacts, Kamino with its own detector).
        * :attr:`NewtonManager._solver_owns_collision_pipeline` — ``True`` if
          the solver refreshes that shared pipeline during every solver
          substep. The manager still allocates and passes the shared contacts
          buffer, but skips its generic outer and mid-loop queries.
        * :attr:`NewtonManager._supports_rigid_body_force_input` — ``True`` if
          the solver consumes external rigid-body forces from
          :attr:`State.body_f`; ``False`` otherwise.

        Writing through ``NewtonManager._foo`` (rather than ``cls._foo``)
        keeps the canonical state visible to external readers regardless of
        which subclass is active.

        Args:
            model: Finalized Newton model the solver should run on.
            solver_cfg: The manager-specific :class:`NewtonSolverCfg`
                subclass (i.e. the inner ``cfg.solver_cfg``, not the outer
                :class:`NewtonCfg`).
        """
        raise NotImplementedError("NewtonManager subclasses must implement _build_solver()")

    @staticmethod
    def _filter_solver_kwargs(solver_cls: type, solver_cfg) -> dict:
        """Return cfg fields that match ``solver_cls.__init__`` parameters.

        Drops keys that the solver constructor doesn't accept (e.g. cfg-only
        metadata like ``solver_type`` / ``class_type``). ``self`` and ``model``
        are always excluded — ``model`` is passed positionally at construction.
        """
        valid = set(inspect.signature(solver_cls.__init__).parameters) - {"self", "model"}
        kwargs = {k: v for k, v in to_dict(solver_cfg).items() if k in valid}
        if "deterministic" in valid:
            kwargs["deterministic"] = NewtonManager._deterministic_mode
        return kwargs

    @classmethod
    def _validate_deterministic_solver_cfg(
        cls, solver_cfg: NewtonSolverCfg, deterministic_mode: wp.DeterministicMode
    ) -> None:
        """Validate that a solver can provide the requested determinism guarantee."""
        if deterministic_mode == wp.DeterministicMode.NOT_GUARANTEED:
            return
        solver_cfg_type = type(solver_cfg).__name__
        if not isinstance(solver_cfg, (FeatherstoneSolverCfg, MJWarpSolverCfg, XPBDSolverCfg)):
            raise ValueError(
                f"Newton deterministic mode {deterministic_mode.name} is not supported by {solver_cfg_type}. "
                "Use MJWarp on the GPU, XPBD, or Featherstone, or disable deterministic mode."
            )
        if getattr(solver_cfg, "use_mujoco_cpu", False):
            raise ValueError(
                f"Newton deterministic mode {deterministic_mode.name} is not supported by the MuJoCo CPU backend. "
                "Set MJWarpSolverCfg.use_mujoco_cpu=False or disable deterministic mode."
            )
        if isinstance(solver_cfg, MJWarpSolverCfg) and not solver_cfg.disable_sensors:
            raise ValueError(
                f"Newton deterministic mode {deterministic_mode.name} is not supported while MuJoCo Warp's "
                "internal sensor computation is enabled. Set MJWarpSolverCfg.disable_sensors=True or disable "
                "deterministic mode."
            )
        blocked = (
            cls._active_extended_state_attributes | cls._active_observables | cls._pending_observables
        ) & _SENSOR_STAGE_STATE_ATTRIBUTES
        if isinstance(solver_cfg, MJWarpSolverCfg) and blocked:
            sensors = sorted({_SENSORS_BY_STATE_ATTRIBUTE[attr] for attr in blocked})
            raise ValueError(
                f"This task does not support deterministic physics: it uses {' and '.join(sensors)},"
                f" reading {sorted(blocked)}. Those attributes come from MuJoCo's post-constraint pass,"
                " which runs inside the sensor stage that a determinism guarantee must disable, so the"
                " values would never be refreshed. Remove the sensors, or drop the determinism request"
                f" (deterministic_mode={deterministic_mode.name})."
            )

    @classmethod
    def _apply_deterministic_request(cls, cfg: NewtonCfg) -> wp.DeterministicMode:
        """Translate the backend-agnostic determinism request into Newton settings.

        :attr:`~isaaclab.physics.PhysicsCfg.deterministic` is the generic request. An explicitly
        set :attr:`~isaaclab_newton.physics.NewtonCfg.deterministic_mode` is the more specific
        instruction and wins. MuJoCo on the CPU is already reproducible and Warp's deterministic
        mode does not reach it, so no mode is applied there and the request is logged instead.

        Args:
            cfg: Resolved Newton configuration.

        Returns:
            The deterministic mode to apply to the solver.
        """
        solver_cfg = cfg.solver_cfg
        # MuJoCo-C is reproducible on its own and Warp's deterministic mode never reaches it, so
        # no Newton setting applies -- report the request rather than dropping it silently.
        if getattr(solver_cfg, "use_mujoco_cpu", False):
            if cfg.deterministic or cfg.deterministic_mode != "not_guaranteed":
                logger.info("MuJoCo CPU backend is already reproducible; Newton's deterministic mode is not applied.")
            return wp.DeterministicMode.NOT_GUARANTEED

        # Precedence: an explicit mode, then the generic request, then no guarantee. An explicit
        # mode's prerequisites stay the caller's responsibility, so it is returned untouched.
        if cfg.deterministic_mode != "not_guaranteed":
            return cls._resolve_deterministic_mode(cfg.deterministic_mode)
        if not cfg.deterministic:
            return wp.DeterministicMode.NOT_GUARANTEED
        # MuJoCo Warp cannot honour a guarantee while its internal sensor kernels run, so the
        # generic request implies the prerequisite rather than failing on it.
        if isinstance(solver_cfg, MJWarpSolverCfg):
            solver_cfg.disable_sensors = True
        return wp.DeterministicMode.RUN_TO_RUN

    @staticmethod
    def _resolve_deterministic_mode(deterministic_mode: str) -> wp.DeterministicMode:
        """Convert a Newton config value to Warp's deterministic-mode enum."""
        return {
            "not_guaranteed": wp.DeterministicMode.NOT_GUARANTEED,
            "run_to_run": wp.DeterministicMode.RUN_TO_RUN,
            "gpu_to_gpu": wp.DeterministicMode.GPU_TO_GPU,
        }[deterministic_mode]

    @classmethod
    def _desired_solver_observable_spec(cls, solver: SolverBase) -> tuple[frozenset[str], Contacts | None]:
        """Compute the supported observable kinds and contact layout required for ``solver``."""
        supported = getattr(solver, "supported_observables", ())
        if not supported or not callable(getattr(solver, "observables", None)):
            return frozenset(), None
        obs_kind_cls = getattr(solver, "ObservableKind", getattr(SolverBase, "ObservableKind", None))
        overflow_kind = getattr(obs_kind_cls, "OVERFLOW", None)
        body_qdd_kind = getattr(obs_kind_cls, "BODY_QDD", "body_qdd")
        body_parent_f_kind = getattr(obs_kind_cls, "BODY_PARENT_F", "body_parent_f")
        contact_f_kind = getattr(obs_kind_cls, "CONTACT_F", "contact_f")
        qfrc_actuator_kind = getattr(obs_kind_cls, "QFRC_ACTUATOR", "qfrc_actuator")

        requested: set[str] = set(cls._active_observables) | set(cls._pending_observables)
        if overflow_kind is not None:
            requested.add(overflow_kind)
        if cls._newton_imu_sensors:
            requested.add(body_qdd_kind)
        for attr in cls._active_extended_state_attributes:
            mapped = _STATE_ATTR_TO_OBSERVABLE_KIND.get(attr)
            if mapped == "body_qdd":
                requested.add(body_qdd_kind)
            elif mapped == "body_parent_f":
                requested.add(body_parent_f_kind)
            elif mapped == "qfrc_actuator":
                requested.add(qfrc_actuator_kind)
        if cls._report_contacts or any(
            _CONTACT_ATTR_TO_OBSERVABLE_KIND.get(attr) == "contact_f"
            for attr in cls._active_extended_contact_attributes
        ):
            requested.add(contact_f_kind)

        kinds = frozenset(kind for kind in requested if kind in supported)
        obs_contacts: Contacts | None = None
        if contact_f_kind in kinds:
            if not NewtonManager._supports_contact_sensors:
                kinds = kinds.difference({contact_f_kind})
            else:
                if (
                    getattr(solver, "collision_pipeline", None) is not None
                    and getattr(solver, "contacts", None) is not None
                ):
                    obs_contacts = solver.contacts
                else:
                    obs_contacts = cls._contacts
                if obs_contacts is None:
                    kinds = kinds.difference({contact_f_kind})
        return kinds, obs_contacts

    @classmethod
    def _solver_observables_need_reinit(cls, solver: SolverBase) -> bool:
        """Return whether ``solver`` observables must be (re-)initialized for the current request spec."""
        desired_kinds, desired_contacts = cls._desired_solver_observable_spec(solver)
        return (
            cls._solver_observables_owner is not solver
            or cls._overflow_owner is not solver
            or cls._solver_observables_requested_kinds != desired_kinds
            or cls._solver_observables_requested_contacts is not desired_contacts
        )

    @staticmethod
    def _copy_preserved_observable_arrays(
        prev_obs: Any,
        new_obs: Any,
        *,
        preserve_contact_fields: bool,
    ) -> None:
        """Copy compatible Warp array values from ``prev_obs`` into ``new_obs`` on dynamic expansion."""
        obs_fields_fn = getattr(type(new_obs), "_observable_fields", None)
        contact_freq = getattr(getattr(Model, "AttributeFrequency", None), "CONTACT", None)
        if callable(obs_fields_fn):
            candidates = [
                (field_name, contact_freq is not None and getattr(spec, "frequency", None) == contact_freq)
                for field_name, spec in obs_fields_fn().values()
            ]
        else:
            candidates = [
                (name, name == "contact_f")
                for name, value in vars(new_obs).items()
                if not name.startswith("_") and isinstance(value, wp.array)
            ]
        for field_name, is_contact_field in candidates:
            if is_contact_field and not preserve_contact_fields:
                continue
            old_arr = getattr(prev_obs, field_name, None)
            new_arr = getattr(new_obs, field_name, None)
            if (
                isinstance(old_arr, wp.array)
                and isinstance(new_arr, wp.array)
                and old_arr is not new_arr
                and old_arr.shape == new_arr.shape
                and old_arr.dtype == new_arr.dtype
                and old_arr.device == new_arr.device
                and old_arr.size > 0
            ):
                wp.copy(new_arr, old_arr)

    @classmethod
    def _initialize_solver_observables(cls) -> None:
        """Allocate unified solver observables (sensors, contact forces, overflow) when supported."""
        solver = cls._observable_solver()
        prev_obs = cls._solver_observables
        prev_obs_owner = cls._solver_observables_owner
        prev_obs_contacts = cls._solver_observables_contacts
        prev_overflow_accum = cls._overflow_accum
        prev_overflow_owner = cls._overflow_owner
        same_obs_owner = solver is not None and prev_obs is not None and prev_obs_owner is solver
        same_overflow_owner = solver is not None and prev_overflow_accum is not None and prev_overflow_owner is solver

        NewtonManager._solver_observables = None
        NewtonManager._solver_observables_owner = None
        NewtonManager._solver_observables_contacts = None
        NewtonManager._solver_observables_kinds = frozenset()
        NewtonManager._solver_observables_requested_kinds = frozenset()
        NewtonManager._solver_observables_requested_contacts = None
        NewtonManager._overflow_observables = None
        NewtonManager._overflow_accum = None
        NewtonManager._overflow_slot_count = 0
        NewtonManager._overflow_source_world_count = 0
        NewtonManager._overflow_is_shared_world = False
        NewtonManager._solver_observables_owner = solver
        NewtonManager._overflow_owner = solver
        if solver is None:
            return

        kinds, obs_contacts = cls._desired_solver_observable_spec(solver)
        attempted_kinds = kinds
        attempted_contacts = obs_contacts
        if not kinds:
            NewtonManager._solver_observables_requested_kinds = attempted_kinds
            NewtonManager._solver_observables_requested_contacts = attempted_contacts
            return

        obs_kind_cls = getattr(solver, "ObservableKind", getattr(SolverBase, "ObservableKind", None))
        overflow_kind = getattr(obs_kind_cls, "OVERFLOW", None)
        contact_f_kind = getattr(obs_kind_cls, "CONTACT_F", "contact_f")
        alloc_kinds = set(kinds)
        try:
            if contact_f_kind in alloc_kinds and obs_contacts is not None:
                obs = solver.observables(alloc_kinds, contacts=obs_contacts)
            else:
                obs = solver.observables(alloc_kinds)
        except Exception as exc:
            # If contact-indexed allocation failed (e.g., undersized custom contacts), retry without CONTACT_F.
            if contact_f_kind in alloc_kinds:
                logger.warning("Disabling CONTACT_F observable allocation for %s: %s", type(solver).__name__, exc)
                alloc_kinds.discard(contact_f_kind)
                obs_contacts = None
                if not alloc_kinds:
                    NewtonManager._solver_observables_requested_kinds = attempted_kinds
                    NewtonManager._solver_observables_requested_contacts = attempted_contacts
                    return
                obs = solver.observables(alloc_kinds)
            else:
                raise

        new_obs_contacts = obs_contacts if contact_f_kind in alloc_kinds else None
        if same_obs_owner:
            cls._copy_preserved_observable_arrays(
                prev_obs,
                obs,
                preserve_contact_fields=(prev_obs_contacts is new_obs_contacts),
            )

        NewtonManager._solver_observables = obs
        NewtonManager._solver_observables_contacts = new_obs_contacts
        NewtonManager._solver_observables_kinds = frozenset(alloc_kinds)
        NewtonManager._solver_observables_requested_kinds = attempted_kinds
        NewtonManager._solver_observables_requested_contacts = attempted_contacts

        if overflow_kind is None or overflow_kind not in alloc_kinds:
            return
        overflow_arr = getattr(obs, "overflow", None)
        if not isinstance(overflow_arr, wp.array) or overflow_arr.size == 0:
            return
        # Handle both Newton 1.8 (world_count,) and Newton 1.9 (world_count + 1,) WORLD-frequency
        # layouts where slot [-1] holds the global world -1. Never drop slot [-1].
        # FlattenedWorldMuJoCo and separate_worlds=False use mjw_data.nworld == 1:
        # local worlds share slot 0 while Newton 1.9 keeps global world -1 in slot [-1].
        mjw_data = getattr(solver, "mjw_data", None)
        nworld = getattr(mjw_data, "nworld", None) if mjw_data is not None else None
        model = getattr(solver, "model", None)
        if model is None and cls.backend is not None:
            model = cls.backend.model
        model_worlds = int(getattr(model, "world_count", 0) or 0)
        arr_len = int(overflow_arr.shape[0])
        has_global_slot = model_worlds > 0 and arr_len == model_worlds + 1
        if has_global_slot:
            slot_count = arr_len
        else:
            slot_count = arr_len
            if nworld is not None:
                slot_count = min(slot_count, int(nworld))
        if slot_count <= 0:
            return
        source_worlds = getattr(solver, "source_world_count", None)
        if source_worlds is None:
            source_worlds = cls._num_envs
        if source_worlds is None and model_worlds > 0:
            source_worlds = model_worlds
        new_overflow_accum = wp.zeros(slot_count, dtype=wp.int32, device=overflow_arr.device)
        if (
            same_overflow_owner
            and isinstance(prev_overflow_accum, wp.array)
            and prev_overflow_accum.shape == new_overflow_accum.shape
            and prev_overflow_accum.dtype == new_overflow_accum.dtype
            and prev_overflow_accum.device == new_overflow_accum.device
            and prev_overflow_accum.size > 0
        ):
            wp.copy(new_overflow_accum, prev_overflow_accum)
        NewtonManager._overflow_observables = obs
        NewtonManager._overflow_accum = new_overflow_accum
        NewtonManager._overflow_slot_count = slot_count
        NewtonManager._overflow_source_world_count = int(source_worlds) if source_worlds is not None else slot_count
        NewtonManager._overflow_is_shared_world = (
            source_worlds is not None
            and int(source_worlds) > 1
            and ((nworld is not None and int(nworld) == 1) or slot_count == 1)
        )

    @classmethod
    def _initialize_overflow_observables(cls) -> None:
        """Allocate solver observables including overflow retention when supported."""
        cls._initialize_solver_observables()

    @classmethod
    def _reset_step_overflow(cls) -> None:
        """Clear accumulated per-step overflow flags before running solver substeps."""
        if cls._overflow_accum is not None:
            cls._overflow_accum.zero_()

    @classmethod
    def get_overflow_mask(cls) -> wp.array | None:
        """Return the device-side accumulated overflow bitmask for the last physics step."""
        return cls._overflow_accum

    @classmethod
    def is_overflow_shared_world(cls) -> bool:
        """Return ``True`` when overflow slot 0 aggregates multiple source worlds (``nworld == 1``)."""
        return cls._overflow_is_shared_world

    @classmethod
    def read_overflow(cls) -> dict[str, Any]:
        """Read retained overflow flags on host at a reporting boundary.

        Returns a dict with ``mask`` (bitwise OR across all active slots), ``per_slot``
        (1-D numpy int32 array of length ``slot_count``), ``slot_count``, and
        ``shared_world`` (``True`` when ``mjw_data.nworld == 1`` for multi-world setups
        such as ``FlattenedWorldMuJoCo``).
        """
        accum = cls._overflow_accum
        slot_count = cls._overflow_slot_count
        if accum is None or slot_count <= 0:
            return {
                "mask": 0,
                "per_slot": np.zeros(0, dtype=np.int32),
                "slot_count": 0,
                "shared_world": False,
            }
        per_slot = np.asarray(accum.numpy()[:slot_count], dtype=np.int32)
        combined = int(np.bitwise_or.reduce(per_slot)) if per_slot.size > 0 else 0
        return {
            "mask": combined,
            "per_slot": per_slot,
            "slot_count": slot_count,
            "shared_world": cls._overflow_is_shared_world,
        }

    @classmethod
    def clear_overflow(cls) -> None:
        """Clear accumulated overflow flags."""
        cls._reset_step_overflow()

    @classmethod
    def _clear_overflow_for_reset_mask(cls, world_mask: wp.array | None) -> None:
        """Clear accumulated overflow flags for a full (``None``) or per-world reset mask."""
        accum = cls._overflow_accum
        slot_count = cls._overflow_slot_count
        if accum is None or slot_count <= 0:
            return
        if world_mask is None:
            cls.clear_overflow()
            return
        if (
            not isinstance(world_mask, wp.array)
            or world_mask.dtype != wp.bool
            or world_mask.device != accum.device
        ):
            return
        if cls._overflow_is_shared_world:
            source_world_count = cls._overflow_source_world_count
            if source_world_count > 0 and world_mask.shape[0] >= source_world_count:
                wp.launch(
                    _clear_shared_overflow_if_all_worlds_reset,
                    dim=1,
                    inputs=[world_mask, source_world_count, accum],
                    device=accum.device,
                )
        elif world_mask.shape[0] > 0:
            clear_count = min(int(world_mask.shape[0]), slot_count)
            wp.launch(
                _clear_masked_overflow,
                dim=clear_count,
                inputs=[world_mask, accum],
                device=accum.device,
            )

    @classmethod
    def _can_defer_intermediate_fk(cls, contacts: Contacts | None, collide_mid_loop: bool) -> bool:
        """Return whether intermediate substeps may safely pass ``skip_fk=True`` to ``SolverMuJoCo.step``."""
        if cls._num_substeps <= 1:
            return False
        if collide_mid_loop or cls._needs_collision_pipeline or cls._solver_owns_collision_pipeline:
            return False
        if cls._state_force_callbacks:
            return False
        solver = cls._solver
        if type(solver) is not SolverMuJoCo:
            return False
        if (
            cls._step_solver.__func__ is not NewtonManager._step_solver.__func__
            and "skip_fk" not in inspect.signature(cls._step_solver).parameters
        ):
            return False
        if "skip_fk" not in inspect.signature(type(solver).step).parameters:
            return False
        if getattr(solver, "_use_speculative_contacts", False):
            return False
        if not getattr(solver, "use_mujoco_cpu", False):
            mjw_model = getattr(solver, "mjw_model", None)
            opt = getattr(mjw_model, "opt", None)
            if opt is None or not getattr(opt, "run_collision_detection", False):
                return False
        backend = cls.backend
        if backend is None or backend.state_0 is None:
            return False
        can_skip = getattr(solver, "_can_skip_fk", None)
        if callable(can_skip):
            active_obs = cls._solver_observables if cls._solver_observables is not None else cls._overflow_observables
            if not can_skip(backend.state_0, active_obs):
                return False
            if not cls._use_single_state and backend.state_1 is not None:
                if not can_skip(backend.state_1, active_obs):
                    return False
        return True

    @classmethod
    def _step_solver(
        cls,
        state_0: State,
        state_1: State,
        control: Control,
        contacts: Contacts | None,
        substep_dt: float,
        *,
        skip_fk: bool = False,
    ) -> None:
        """Run one solver substep.

        Default invokes :attr:`_solver` once.  Subclasses can override to
        batch multiple solvers within a single substep.
        """
        solver = cls._solver
        if solver is not None and cls._solver_observables_need_reinit(solver):
            dev = getattr(getattr(solver, "model", None), "device", None)
            if not cls._is_device_capturing(dev):
                cls._initialize_solver_observables()
        obs = cls._solver_observables if cls._solver_observables is not None else cls._overflow_observables
        step_contacts = contacts
        if (
            obs is not None
            and step_contacts is None
            and getattr(solver, "collision_pipeline", None) is None
            and getattr(obs, "contacts", None) is not None
        ):
            step_contacts = obs.contacts
        step_kwargs: dict[str, Any] = {}
        if skip_fk:
            step_kwargs["skip_fk"] = True
        if obs is not None:
            step_kwargs["observables"] = obs
            solver.step(state_0, state_1, control, step_contacts, substep_dt, **step_kwargs)
            overflow_arr = getattr(obs, "overflow", None)
            accum = cls._overflow_accum
            slot_count = cls._overflow_slot_count
            if overflow_arr is not None and accum is not None and slot_count > 0:
                or_count = min(slot_count, int(overflow_arr.shape[0]), int(accum.shape[0]))
                if or_count > 0:
                    wp.launch(
                        _or_overflow_masks,
                        dim=or_count,
                        inputs=[overflow_arr, accum],
                        device=accum.device,
                    )
        elif step_kwargs:
            solver.step(state_0, state_1, control, step_contacts, substep_dt, **step_kwargs)
        else:
            solver.step(state_0, state_1, control, step_contacts, substep_dt)

    @classmethod
    def _solver_specific_clear(cls) -> None:
        """Solver-specific cleanup hook called from :meth:`clear`.

        Default no-op.  Subclasses override to release sub-solver references
        or other solver-specific resources.
        """

    @classmethod
    def _check_solver_status(cls) -> None:
        """Raise solver-specific asynchronous failures after stepping.

        Default no-op. Subclasses override when a solver requires a host-side
        status check after CUDA graph replay.
        """

    @classmethod
    def _log_solver_debug(cls) -> None:
        """Solver-specific debug logging after stepping.

        Default no-op.  Subclasses override to log solver-specific debug info
        (e.g. constraint violations, contact forces, etc.) after stepping.
        """

    @classmethod
    def _reset_solver_internals(cls, world_mask: wp.array | None) -> None:
        """Clear solver-internal state for environments reset since the last boundary.

        The hook runs immediately before reset masks are consumed by :meth:`step`
        and :meth:`forward`. The base implementation delegates to
        :meth:`SolverBase.reset` with ``flags=0``, preserving the joint state
        authored by Isaac Lab while clearing solver-owned buffers. Solvers with
        no reset implementation are unaffected.

        Args:
            world_mask: Per-world reset mask, or ``None`` when no simulation
                state is available.
        """
        if world_mask is None:
            cls.clear_overflow()
            return
        cls._solver.reset(cls.backend.state_0, world_mask=world_mask, flags=0)
        cls._clear_overflow_for_reset_mask(world_mask)

    # ----- Lifecycle orchestration ----------------------------------------

    @classmethod
    def initialize_solver(cls) -> None:
        """Initialize the solver and collision pipeline.

        Construct the solver and contacts, establish the initial body state, and schedule
        graph capture for the first step after the environment has authored its initial state.
        Initialization and capture do not advance physics.
        """
        cfg = PhysicsManager._cfg
        if cfg is None:
            return

        with Timer(
            name="newton_initialize_solver",
            msg="Initialize solver took:",
            activity="Initializing solver",
            synchronize="both",
            device=cls.get_device(),
        ):
            NewtonManager._num_substeps = cfg.num_substeps  # type: ignore[union-attr]
            NewtonManager._collision_decimation = cfg.collision_decimation  # type: ignore[union-attr]
            deterministic_mode = cls._apply_deterministic_request(cfg)  # type: ignore[arg-type]
            cls._validate_deterministic_solver_cfg(cfg.solver_cfg, deterministic_mode)  # type: ignore[union-attr]
            NewtonManager._deterministic_mode = deterministic_mode
            NewtonManager._solver_dt = cls.get_physics_dt() / cls._num_substeps
            NewtonManager._collision_cfg = cfg.collision_cfg  # type: ignore[union-attr]
            NewtonManager._solver_owns_collision_pipeline = False

            cls._build_solver(cls.backend.model, cfg.solver_cfg)  # type: ignore[union-attr]
            if NewtonManager._solver is None:
                raise RuntimeError(
                    f"{cls.__name__}._build_solver did not assign NewtonManager._solver. "
                    "Subclasses of NewtonManager must populate NewtonManager._solver, "
                    "NewtonManager._use_single_state, NewtonManager._needs_collision_pipeline, and "
                    "NewtonManager._supports_rigid_body_force_input."
                )
            cls._initialize_contacts()
            cls._initialize_overflow_observables()
            state_0 = cls.backend.state_0
            NewtonManager._staged_body_f = wp.zeros_like(state_0.body_f) if state_0.body_count else None

        # Picking callbacks must be registered after the concrete solver has
        # published its force-input capability, but before CUDA graph capture.
        sim = PhysicsManager._sim
        if NewtonManager._supports_rigid_body_force_input and sim is not None:
            sim._prepare_newton_visualizer_for_capture()

        # Bind the solver-specialized FK delegate to the active subclass's _eval_fk_impl so
        # that forward()/step() dispatch correctly even when forward() is invoked through the
        # base class (the data layer imports NewtonManager directly). ``cls`` is the concrete
        # subclass here, since initialize_solver is reached via sim.physics_manager.reset().
        NewtonManager._eval_fk = cls._eval_fk_impl
        NewtonManager._reset_solver_internals_delegate = cls._reset_solver_internals

        # Establish the initial kinematically-consistent body state through the
        # solver-specialized FK delegate, now that the solver and the delegate both exist.
        cls._eval_fk(None, None)
        cls._mark_transforms_changed()

        cls._invalidate_graph()

    @classmethod
    def _invalidate_graph(cls) -> None:
        """Schedule capture after reset and decimation setup, without advancing physics."""
        NewtonManager._graph = None
        NewtonManager._graph_capture_pending = False
        cfg = PhysicsManager._cfg
        device = PhysicsManager._device
        if cfg is None or device is None or not cfg.use_cuda_graph or "cuda" not in device:
            return
        if not cls._supports_cuda_graph_capture():
            logger.warning(
                "%s does not support CUDA graph capture for the current solver configuration; using eager execution.",
                cls.__name__,
            )
            return
        NewtonManager._graph_capture_pending = True

    @classmethod
    def _supports_cuda_graph_capture(cls) -> bool:
        """Return whether the active solver configuration supports CUDA graph capture."""
        return True

    @classmethod
    def _capture_graph(cls, capture_target: Callable[[], None]) -> wp.Graph:
        """Record physics or scene queries without an eager warmup or graph replay."""
        sim = PhysicsManager._sim
        relaxed = has_kit() and (sim.has_gui or sim.has_offscreen_render)
        return NewtonQueries.capture_graph(PhysicsManager._device, capture_target, relaxed=relaxed)

    # ------------------------------------------------------------------
    # Building blocks — used by _simulate_full / _simulate_physics_only
    # ------------------------------------------------------------------

    @classmethod
    def _stage_body_forces(cls) -> None:
        """Copy the body forces written to ``state_0`` before the step, so that every solver substep applies them."""
        if cls._staged_body_f is not None:
            wp.copy(cls._staged_body_f, cls.backend.state_0.body_f)

    @classmethod
    def _apply_staged_body_forces(cls, state: State) -> None:
        """Write the staged body forces into the input state of a solver substep."""
        if cls._staged_body_f is not None:
            wp.copy(state.body_f, cls._staged_body_f)

    @classmethod
    def _run_solver_substeps(cls, contacts) -> None:
        """Run ``num_substeps`` solver iterations, handling double-buffered state swap.

        The staged body forces overwrite the input state's ``body_f``, so they are written before the state-force
        callbacks, which add on top of them.
        """
        backend = cls.backend
        collide_every = cls._collision_decimation
        # For manager-owned pipelines, the last substep is skipped because its
        # contact set would only feed the next tick's top-of-loop query. A solver
        # that owns the pipeline refreshes it inside every substep instead.
        collide_mid_loop = (
            collide_every > 0
            and cls._needs_collision_pipeline
            and not cls._solver_owns_collision_pipeline
            and contacts is not None
        )

        defer_intermediate_fk = cls._can_defer_intermediate_fk(contacts, collide_mid_loop)

        if cls._use_single_state:
            for i in range(cls._num_substeps):
                cls._apply_staged_body_forces(backend.state_0)
                for callback in cls._state_force_callbacks:
                    callback(backend.state_0)
                if defer_intermediate_fk and i + 1 < cls._num_substeps:
                    cls._step_solver(
                        backend.state_0, backend.state_0, backend.control, contacts, cls._solver_dt, skip_fk=True
                    )
                else:
                    cls._step_solver(backend.state_0, backend.state_0, backend.control, contacts, cls._solver_dt)
                backend.state_0.clear_forces()
                if collide_mid_loop and (i + 1) % collide_every == 0 and i + 1 < cls._num_substeps:
                    cls._collision_pipeline.collide(backend.state_0, contacts)
        else:
            cfg = PhysicsManager._cfg
            need_copy_on_last = cfg is not None and cls._num_substeps % 2 == 1
            for i in range(cls._num_substeps):
                cls._apply_staged_body_forces(backend.state_0)
                for callback in cls._state_force_callbacks:
                    callback(backend.state_0)
                if defer_intermediate_fk and i + 1 < cls._num_substeps:
                    cls._step_solver(
                        backend.state_0, backend.state_1, backend.control, contacts, cls._solver_dt, skip_fk=True
                    )
                else:
                    cls._step_solver(backend.state_0, backend.state_1, backend.control, contacts, cls._solver_dt)
                if need_copy_on_last and i == cls._num_substeps - 1:
                    backend.state_0.assign(backend.state_1)
                else:
                    backend.state_0, backend.state_1 = backend.state_1, backend.state_0
                backend.state_0.clear_forces()
                if collide_mid_loop and (i + 1) % collide_every == 0 and i + 1 < cls._num_substeps:
                    cls._collision_pipeline.collide(backend.state_0, contacts)

    @classmethod
    def _update_sensors(cls, contacts) -> None:
        """Push latest state and solver observables to all registered Newton sensors."""
        obs = cls._solver_observables
        for sensor in cls._newton_frame_transform_sensors:
            sensor.update(cls.backend.state_0)
        has_obs_body_qdd = obs is not None and getattr(obs, "body_qdd", None) is not None
        for sensor in cls._newton_imu_sensors:
            if has_obs_body_qdd:
                try:
                    sensor.update(cls.backend.state_0, observables=obs)
                except TypeError:
                    sensor.update(cls.backend.state_0)
            else:
                sensor.update(cls.backend.state_0)
        if cls._report_contacts:
            has_obs_contact_f = obs is not None and getattr(obs, "contact_f", None) is not None
            if has_obs_contact_f:
                obs_contacts = getattr(obs, "contacts", None)
                eval_contacts = (
                    obs_contacts if obs_contacts is not None else (contacts if contacts is not None else cls._contacts)
                )
                if eval_contacts is not None:
                    for sensor in cls._newton_contact_sensors.values():
                        try:
                            sensor.update(cls.backend.state_0, eval_contacts, observables=obs)
                        except TypeError:
                            sensor.update(cls.backend.state_0, eval_contacts)
            else:
                eval_contacts = contacts if contacts is not None else cls._contacts
                if eval_contacts is not None:
                    update_contacts = getattr(cls._solver, "update_contacts", None)
                    if callable(update_contacts):
                        update_contacts(eval_contacts, cls.backend.state_0)
                    for sensor in cls._newton_contact_sensors.values():
                        sensor.update(cls.backend.state_0, eval_contacts)

    # ------------------------------------------------------------------
    # Composite stepping routines
    # ------------------------------------------------------------------

    @classmethod
    def _simulate_full(cls) -> None:
        """Run ``decimation x (actuators + solver substeps)``, then sensors.

        Works for any decimation count (including 1).  All actuators must be
        graph-safe so the entire loop can be captured as a single CUDA graph.
        """
        physics_dt = cls._solver_dt * cls._num_substeps
        contacts = cls._contacts if cls._needs_collision_pipeline else None

        cls._reset_step_overflow()
        cls._stage_body_forces()
        for i in range(cls._decimation):
            if cls._needs_collision_pipeline and not cls._solver_owns_collision_pipeline:
                cls._collision_pipeline.collide(cls.backend.state_0, cls._contacts)

            if cls._adapter is not None:
                cls._adapter.step(
                    cls.backend.state_0,
                    cls.backend.control,
                    physics_dt,
                    swap_state=cls._decimation % 2 == 0 or i < cls._decimation - 1,
                )
            for cb in cls._post_actuator_callbacks:
                cb()

            cls._run_solver_substeps(contacts)

        for cb in cls._post_step_callbacks:
            cb()
        cls._update_sensors(contacts)

    @classmethod
    def _simulate_physics_only(cls) -> None:
        """Collision + solver substeps + sensors (no actuators, no USD sync).

        Used when actuators are stepped eagerly outside the graph, or when
        there are no actuators at all.
        """
        cls._reset_step_overflow()
        cls._stage_body_forces()
        if cls._needs_collision_pipeline:
            contacts = cls._contacts
            if not cls._solver_owns_collision_pipeline:
                cls._collision_pipeline.collide(cls.backend.state_0, contacts)
        else:
            contacts = None

        cls._run_solver_substeps(contacts)
        for cb in cls._post_step_callbacks:
            cb()
        cls._update_sensors(contacts)

    # State accessors (used extensively by articulation/rigid object data)
    @classmethod
    def create_visual_material_writer(cls, batches: tuple[VisualMaterialBatch, ...]) -> VisualMaterialWriter:
        """Compile material-to-shape addresses for the active Newton model."""
        return cls.backend.create_visual_material_writer(batches)

    @classmethod
    def create_visual_shape_color_writer(
        cls, asset: BaseArticulation, body_names: tuple[str, ...]
    ) -> VisualShapeColorWriter:
        """Compile selected articulation-body shape addresses for the active Newton model."""
        model = cls.get_model()
        view = asset.root_view
        if not isinstance(view, ArticulationView):
            root_expr = asset.cfg.prim_path
            root_expr += (
                "(?:/.*)?" if asset.cfg.articulation_root_prim_path is None else asset.cfg.articulation_root_prim_path
            )
            prim_paths = [path for path in model.articulation_label if re.fullmatch(root_expr, path)]
            view = ArticulationView(model, prim_paths, verbose=False)
        return VisualShapeColorWriter(model, view, body_names)

    @classmethod
    def get_model(cls) -> Model:
        """Return the active physics model. Render consumers acquire their backend from the registry."""
        return None if cls.backend is None else cls.backend.model

    @classmethod
    def get_state_0(cls) -> State:
        """Get the current state."""
        return None if cls.backend is None else cls.backend.state_0

    @classmethod
    def get_contacts(cls) -> Contacts | None:
        """Get the current Newton contact buffer, if the active solver exposes one."""
        return cls._contacts

    @classmethod
    def get_observables(cls) -> Any | None:
        """Get the active ``SolverBase.Observables`` container allocated by the solver, if any."""
        return cls._solver_observables

    @classmethod
    def get_num_envs(cls) -> int:
        return cls._num_envs

    @classmethod
    def get_scene_data_provider(cls) -> SceneDataProvider:
        """Return the active scene data provider."""
        return SimulationContext.instance().get_scene_data_provider()

    @classmethod
    def get_state_1(cls) -> State:
        """Get the next state."""
        return None if cls.backend is None else cls.backend.state_1

    @classmethod
    def get_control(cls) -> Control:
        """Get the control object."""
        return None if cls.backend is None else cls.backend.control

    @classmethod
    def get_dt(cls) -> float:
        """Get the physics timestep. Alias for get_physics_dt()."""
        return cls.get_physics_dt()

    @classmethod
    def get_solver_dt(cls) -> float:
        """Get the solver substep timestep."""
        return cls._solver_dt

    @classmethod
    def _is_all_graphable(cls) -> bool:
        """``True`` when the decimation loop can be captured into a CUDA graph.

        Requires:
          1. An articulation took the ``use_newton_actuators=True`` branch
             (signalled via :meth:`activate_newton_actuator_path`).
          2. Either no actuator adapter was needed (all-implicit) or every
             actuator in the adapter is CUDA-graph-safe.
        """
        if not cls._use_newton_actuators_active:
            return False
        return cls._adapter is None or cls._adapter.is_all_graphable

    @classmethod
    def activate_newton_actuator_path(cls) -> None:
        """Opt an articulation into the Newton actuator fast path.

        Idempotent — called by every Newton-fast-path articulation's
        ``_process_actuators_cfg``:

        1. Sets :attr:`_use_newton_actuators_active`, which
           :meth:`_is_all_graphable` checks (adapter presence alone
           cannot distinguish the fast path from the standard Lab path).
        2. On first call, builds the single sim-level
           :class:`NewtonActuatorAdapter` over the full flat DOF layout;
           later calls reuse it.
        """
        # Shared state lives on the base class so all readers (including
        # framework code that imports ``NewtonManager`` directly) see the
        # same flag regardless of which solver subclass is active.
        NewtonManager._use_newton_actuators_active = True

        if cls._adapter is not None:
            return
        if cls.backend is None or not cls.backend.model.actuators:
            return
        from isaaclab.actuators.newton import NewtonActuatorAdapter  # noqa: PLC0415

        dofs_per_env = cls.backend.model.joint_dof_count // cls._num_envs
        NewtonManager._adapter = NewtonActuatorAdapter(
            actuators=list(cls.backend.model.actuators),
            num_envs=cls._num_envs,
            num_joints=dofs_per_env,
            dof_offset=0,
            dof_world=np.repeat(
                cls.backend.model.joint_world.numpy(), np.diff(cls.backend.model.joint_qd_start.numpy())
            ),
            device=PhysicsManager._device,
        )
        cls._adapter.finalize(cls.backend.control)

    @classmethod
    def register_post_actuator_callback(cls, callback: Callable[[], None]) -> None:
        """Append a hook to the list invoked after the actuator step on every iteration.

        Each callback runs inside the captured CUDA graph (when
        :meth:`_is_all_graphable` is ``True``) right after
        :meth:`NewtonActuatorAdapter.step` and before the solver substeps,
        so kernel writes to ``state``/``control`` are visible to the
        integrator on the same iteration. Multiple articulations register
        their own implicit-DOF telemetry / FF-routing kernels here; all
        registered callbacks fire in registration order each step.
        """
        cls._post_actuator_callbacks.append(callback)

    @classmethod
    def unregister_post_actuator_callback(cls, callback: Callable[[], None]) -> None:
        """Release a model-specific actuator callback when its asset is rebuilt."""
        if callback in cls._post_actuator_callbacks:
            cls._post_actuator_callbacks.remove(callback)

    @classmethod
    def register_state_force_callback(cls, callback: Callable[[State], None]) -> None:
        """Register a graph-safe callback that applies forces before every solver substep.

        Callbacks must be registered before solver initialization so they are
        included in CUDA graph capture.

        Args:
            callback: Function that adds forces [N, N·m] to the provided state.
        """
        if callback in NewtonManager._state_force_callbacks:
            return
        NewtonManager._state_force_callbacks.append(callback)

    @classmethod
    def register_post_step_callback(cls, callback: Callable[[], None]) -> None:
        """Append a hook to the list invoked after the last solver substep on every step.

        Each callback runs inside the stepped (and, when
        :meth:`_is_all_graphable` is ``True``, captured) region right after the
        final solver substep of the decimation loop and before
        :meth:`_update_sensors`, so the launches it issues are recorded into
        every captured CUDA graph and replayed on each tick. The hook fires
        exactly once per :meth:`step` call, reflecting the state after all
        decimation iterations (and their solver substeps) have completed -- not
        once per substep and not once per decimation iteration. Callbacks must be
        graph-safe (fixed shapes, no host branching on device data) and must be
        registered before capture. Articulations with non-identity ordering
        register their backend-to-user state republish here; all registered
        callbacks fire in registration order each step.
        """
        cls._post_step_callbacks.append(callback)

    @classmethod
    def unregister_post_step_callback(cls, callback: Callable[[], None]) -> None:
        """Remove a previously registered post-step callback.

        Symmetric to :meth:`register_post_step_callback`, this lets an
        articulation deregister its republish hook when its callbacks are
        cleared so the bound method does not linger on the class-level list
        after the articulation is gone. Removing a callback that was never
        registered (or was already removed) is a safe no-op, matching the
        tolerant deregistration of other handles.
        """
        with contextlib.suppress(ValueError):
            cls._post_step_callbacks.remove(callback)

    @classmethod
    def create_fixed_tendon_control(cls, articulation):
        """Build the solver's fixed-tendon command adapter for ``articulation``.

        Tendon *state* is backend-neutral and lives on the articulation; how a target reaches the
        solver is not. MuJoCo drives tendons through actuator controls, so only the MJWarp manager
        implements this. The articulation stores what it gets, the way it stores its actuator
        control, and never needs to know which solver is active.

        Only the MuJoCo solver registers the ``mujoco:tendon`` frequency, so an articulation reports
        tendons under MJWarp alone and this base is unreachable through the normal path. Reaching it
        means a solver gained tendons with no way to command them, which is worth saying rather than
        returning nothing -- ``None`` already means "this asset's tendons are all passive".

        Args:
            articulation: Newton articulation to drive.

        Raises:
            NotImplementedError: Always -- this solver has no fixed-tendon transmission.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not drive fixed tendons. Fixed-tendon targets require a solver"
            " that transmits to tendons, such as MJWarp."
        )

    @classmethod
    def set_decimation(cls, decimation: int) -> None:
        """Set the decimation count and re-capture the CUDA graph.

        When all actuators are graphable the entire decimation loop
        (actuators + solver substeps, repeated *decimation* times)
        is captured as a single CUDA graph.

        Invalidate the existing graph when the loop changes. Its replacement is captured
        immediately after the next requested step runs eagerly.
        """
        cls._decimation = max(1, decimation)
        if cls._is_all_graphable():
            cls._invalidate_graph()

    @classmethod
    def handles_decimation(cls) -> bool:
        """``True`` when :meth:`step` executes the full decimation loop internally.

        This is the case when all Newton actuators are CUDA-graph-safe.
        The full decimation loop (including the trivial ``decimation=1`` case)
        is folded into a single :meth:`step` call.
        """
        return cls._is_all_graphable()

    @classmethod
    def add_contact_sensor(
        cls,
        body_names_expr: str | list[str] | None = None,
        shape_names_expr: str | list[str] | None = None,
        contact_partners_body_expr: str | list[str] | None = None,
        contact_partners_shape_expr: str | list[str] | None = None,
        verbose: bool = False,
    ) -> tuple[str | list[str] | None, str | list[str] | None, str | list[str] | None, str | list[str] | None]:
        """Add a contact sensor for reporting contacts between bodies/shapes.

        Compiles the Isaac Lab regular expressions and delegates to
        :class:`newton.sensors.SensorContact`, which full-matches compiled patterns
        against model labels.

        Args:
            body_names_expr: Expression for body names to sense.
            shape_names_expr: Expression for shape names to sense.
            contact_partners_body_expr: Expression for contact partner body names.
            contact_partners_shape_expr: Expression for contact partner shape names.
            verbose: Print verbose information.
        """
        if not NewtonManager._supports_contact_sensors:
            raise NotImplementedError(
                "Newton contact sensors are not yet supported by the active coupled solver because its "
                "contact forces live in per-entry buffers."
            )
        obs_solver = cls._observable_solver()
        capture_dev = (
            getattr(getattr(obs_solver, "model", None), "device", None)
            or getattr(getattr(cls.backend, "model", None), "device", None)
            or PhysicsManager._device
        )
        if cls._is_device_capturing(capture_dev):
            raise RuntimeError("Cannot register a contact sensor while CUDA graph capture is active.")
        if body_names_expr is None and shape_names_expr is None:
            raise ValueError("At least one of body_names_expr or shape_names_expr must be provided")
        if body_names_expr is not None and shape_names_expr is not None:
            raise ValueError("Only one of body_names_expr or shape_names_expr must be provided")
        if contact_partners_body_expr is not None and contact_partners_shape_expr is not None:
            raise ValueError("Only one of contact_partners_body_expr or contact_partners_shape_expr must be provided")

        sensor_target = body_names_expr or shape_names_expr
        partner_filter = contact_partners_body_expr or contact_partners_shape_expr or "all bodies/shapes"
        logger.info(f"Adding contact sensor for {sensor_target} with filter {partner_filter}")

        def _hashable_key(x):
            return tuple(x) if isinstance(x, list) else x

        sensor_key = (
            _hashable_key(body_names_expr),
            _hashable_key(shape_names_expr),
            _hashable_key(contact_partners_body_expr),
            _hashable_key(contact_partners_shape_expr),
        )

        with Timer(
            name="newton_contact_sensor",
            msg="Contact sensor construction took:",
            synchronize="both",
            device=cls.get_device(),
        ):
            contact_sensor_kwargs: dict[str, Any] = {
                "sensing_bodies": _compile_label_pattern(body_names_expr),
                "sensing_shapes": _compile_label_pattern(shape_names_expr),
                "counterpart_bodies": _compile_label_pattern(contact_partners_body_expr),
                "counterpart_shapes": _compile_label_pattern(contact_partners_shape_expr),
                "measure_total": True,
                "verbose": verbose,
            }
            if "request_contact_attributes" in inspect.signature(NewtonContactSensor.__init__).parameters:
                contact_sensor_kwargs["request_contact_attributes"] = False
            sensor = NewtonContactSensor(cls.backend.model, **contact_sensor_kwargs)

        cls._newton_contact_sensors[sensor_key] = sensor
        NewtonManager._report_contacts = True

        obs_solver = cls._observable_solver()
        if obs_solver is not None:
            if cls._contacts is None:
                cls._initialize_contacts()
            dev = getattr(getattr(obs_solver, "model", None), "device", None)
            if not cls._is_device_capturing(dev):
                if cls._solver_observables_need_reinit(obs_solver):
                    cls._initialize_solver_observables()
                # A newly registered sensor changes the Python sensor update list even when
                # the solver observables container identity is unchanged, so invalidate any
                # captured step graph to ensure the new sensor is updated on replay.
                if cls._graph is not None:
                    cls._invalidate_graph()
            obs = cls._solver_observables
            has_obs_contact_f = obs is not None and getattr(obs, "contact_f", None) is not None
            if not has_obs_contact_f and cls._contacts is not None and getattr(cls._contacts, "force", None) is None:
                req_fn = getattr(cls.backend.model, "request_contact_attributes", None)
                if callable(req_fn):
                    req_fn("force")
                cls._initialize_contacts()

        return sensor_key

    @classmethod
    def add_frame_transform_sensor(cls, shapes: list[int], reference_sites: list[int]) -> int:
        """Add a frame transform sensor for measuring relative transforms.

        Creates a :class:`SensorFrameTransform` from pre-resolved shape and reference
        site indices, appends it to the internal list, and returns its index.

        Args:
            shapes: Ordered list of shape indices to measure.
            reference_sites: 1:1 list of reference site indices (same length as shapes).

        Returns:
            Index of the newly created sensor in :attr:`_newton_frame_transform_sensors`.
        """
        obs_solver = cls._observable_solver()
        capture_dev = (
            getattr(getattr(obs_solver, "model", None), "device", None)
            or getattr(getattr(cls.backend, "model", None), "device", None)
            or PhysicsManager._device
        )
        if cls._is_device_capturing(capture_dev):
            raise RuntimeError("Cannot register a frame transform sensor while CUDA graph capture is active.")
        sensor = SensorFrameTransform(
            cls.backend.model,
            shapes=shapes,
            reference_sites=reference_sites,
        )
        idx = len(cls._newton_frame_transform_sensors)
        cls._newton_frame_transform_sensors.append(sensor)
        dev = getattr(getattr(obs_solver, "model", None), "device", None) if obs_solver is not None else None
        if cls._graph is not None and not cls._is_device_capturing(dev):
            cls._invalidate_graph()
        logger.info(f"Added frame transform sensor (index={idx}, shapes={len(shapes)})")
        return idx

    @classmethod
    def add_imu_sensor(cls, sites: list[int]) -> int:
        """Add an IMU sensor for measuring acceleration and angular velocity at sites.

        Creates a ``newton.sensors.SensorIMU`` from pre-resolved site indices,
        appends it to the internal list, and returns its index.

        Args:
            sites: Ordered list of site indices (one per environment).

        Returns:
            Index of the newly created sensor in the internal IMU sensor list.
        """
        if cls.backend is None:
            raise RuntimeError("add_imu_sensor called before model finalization (start_simulation).")
        obs_solver = cls._observable_solver()
        capture_dev = (
            getattr(getattr(obs_solver, "model", None), "device", None)
            or getattr(getattr(cls.backend, "model", None), "device", None)
            or PhysicsManager._device
        )
        if cls._is_device_capturing(capture_dev):
            raise RuntimeError("Cannot register an IMU sensor while CUDA graph capture is active.")
        imu_kwargs: dict[str, Any] = {"sites": sites}
        if "request_state_attributes" in inspect.signature(NewtonSensorIMU.__init__).parameters:
            imu_kwargs["request_state_attributes"] = False
        sensor = NewtonSensorIMU(cls.backend.model, **imu_kwargs)
        idx = len(cls._newton_imu_sensors)
        cls._newton_imu_sensors.append(sensor)
        NewtonManager._active_observables.add("body_qdd")
        NewtonManager._active_extended_state_attributes.add("body_qdd")
        obs_solver = cls._observable_solver()
        if obs_solver is not None:
            dev = getattr(getattr(obs_solver, "model", None), "device", None)
            if not cls._is_device_capturing(dev):
                if cls._solver_observables_need_reinit(obs_solver):
                    cls._initialize_solver_observables()
                # Invalidate any captured step graph even when body_qdd was already provisioned
                # so the newly appended IMU sensor runs on subsequent graph replays.
                if cls._graph is not None:
                    cls._invalidate_graph()
        logger.info(f"Added IMU sensor (index={idx}, sites={len(sites)})")
        return idx
