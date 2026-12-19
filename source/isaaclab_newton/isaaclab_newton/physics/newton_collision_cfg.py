# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for Newton collision pipeline."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Mapping
from typing import Any, Literal

from isaaclab.utils import configclass, to_dict


def _coerce_collision_deterministic_mode(value: Any) -> Any:
    """Convert bool/str/DeterministicMode to ``wp.DeterministicMode`` when available."""
    import warp as wp  # noqa: PLC0415

    det_cls = getattr(wp, "DeterministicMode", None)
    if det_cls is None:
        return bool(value)
    if isinstance(value, det_cls):
        return value
    if isinstance(value, bool):
        return det_cls.RUN_TO_RUN if value else det_cls.NOT_GUARANTEED
    if isinstance(value, str):
        norm = value.strip().lower()
        mapping = {
            "not_guaranteed": det_cls.NOT_GUARANTEED,
            "run_to_run": det_cls.RUN_TO_RUN,
            "gpu_to_gpu": det_cls.GPU_TO_GPU,
        }
        if norm in mapping:
            return mapping[norm]
        raise ValueError(
            f"Unsupported deterministic mode {value!r}; expected one of {sorted(mapping)}."
        )
    raise TypeError(
        f"deterministic must be bool, str, warp.DeterministicMode, or None, got {type(value).__name__}."
    )


def _deterministic_mode_rank(mode: Any) -> int:
    """Rank determinism strength: NOT_GUARANTEED(0) < RUN_TO_RUN(1) < GPU_TO_GPU(2)."""
    import warp as wp  # noqa: PLC0415

    det_cls = getattr(wp, "DeterministicMode", None)
    if det_cls is not None and isinstance(mode, det_cls):
        if mode == det_cls.GPU_TO_GPU:
            return 2
        if mode == det_cls.RUN_TO_RUN:
            return 1
        return 0
    return 1 if bool(mode) else 0


def strongest_deterministic_mode(*values: Any) -> Any:
    """Return the strongest determinism guarantee among *values* (ignoring ``None``)."""
    best = None
    best_rank = -1
    for raw in values:
        if raw is None:
            continue
        mode = _coerce_collision_deterministic_mode(raw)
        rank = _deterministic_mode_rank(mode)
        if rank > best_rank:
            best = mode
            best_rank = rank
    if best is None:
        return _coerce_collision_deterministic_mode(False)
    return best


def merge_collision_deterministic(
    pipeline_args: dict[str, Any],
    manager_mode: Any,
    collision_cfg: Any = None,
) -> Any:
    """Resolve collision determinism by preserving the strongest requested guarantee.

    Updates ``pipeline_args["deterministic"]`` in place with the boolean expected by
    ``CollisionPipeline`` and returns the strongest ``wp.DeterministicMode`` (or ``bool``).
    """
    cfg_raw = None
    if collision_cfg is not None:
        resolved_fn = getattr(collision_cfg, "resolved_deterministic_mode", None)
        if callable(resolved_fn):
            cfg_raw = resolved_fn()
        else:
            cfg_raw = getattr(collision_cfg, "deterministic", None)
    effective = strongest_deterministic_mode(
        manager_mode,
        cfg_raw,
        pipeline_args.get("deterministic"),
    )
    pipeline_args["deterministic"] = _deterministic_mode_rank(effective) > 0
    return effective


def _coerce_collision_deterministic_bool(value: Any) -> bool:
    """Normalize bool/str/DeterministicMode to a canonical ``bool`` for ``CollisionPipeline``."""
    mode = _coerce_collision_deterministic_mode(value)
    return _deterministic_mode_rank(mode) > 0


@configclass
class HydroelasticSDFCfg:
    """Configuration for SDF-based hydroelastic collision handling.

    Hydroelastic contacts generate distributed contact areas instead of point contacts,
    providing more realistic force distribution for manipulation and compliant surfaces.

    For more details, see the `Newton hydroelastic contacts guide`_.

    .. _Newton hydroelastic contacts guide: https://newton-physics.github.io/newton/latest/concepts/collisions.html#hydroelastic-contacts
    """

    reduce_contacts: bool = True
    """Whether to reduce contacts to a smaller representative set per shape pair.

    When False, all generated contacts are passed through without reduction.

    Defaults to ``True`` (same as Newton's default).
    """

    buffer_fraction: float = 1.0
    """Fraction of worst-case hydroelastic buffer allocations. Range: (0, 1].

    Lower values reduce memory usage but may cause overflows in dense scenes.
    Overflows are bounds-safe and emit warnings; increase this value when warnings appear.

    Defaults to ``1.0`` (same as Newton's default).
    """

    normal_matching: bool = True
    """Whether to rotate reduced contact normals to align with aggregate force direction.

    Only active when ``reduce_contacts`` is True.

    Defaults to ``True`` (same as Newton's default).
    """

    anchor_contact: bool = False
    """Whether to add an anchor contact at the center of pressure for each normal bin.

    The anchor contact helps preserve moment balance. Only active when ``reduce_contacts`` is True.

    Defaults to ``False`` (same as Newton's default).
    """

    margin_contact_area: float | None = None
    """Deprecated and ignored in Newton 1.9 (removed from ``HydroelasticSDF.Config``).

    Retained as an optional config field so legacy YAML/Python configs parse cleanly,
    but never forwarded to ``HydroelasticSDF.Config``.
    """

    output_contact_surface: bool = False
    """Whether to output hydroelastic contact surface vertices for visualization.

    Defaults to ``False`` (same as Newton's default).
    """


@configclass
class NewtonCollisionPipelineCfg:
    """Configuration for Newton collision pipeline.

    Full-featured collision pipeline with GJK/MPR narrow phase and pluggable broad phase.
    When this config is set on :attr:`NewtonCfg.collision_cfg`:

    - **MJWarpSolverCfg**: Newton's collision pipeline replaces MuJoCo's internal contact solver.
    - **Other solvers** (XPBD, Featherstone, etc.): Configures the collision pipeline parameters
      (these solvers always use Newton's collision pipeline).

    Key features:

    - GJK/MPR algorithms for convex-convex collision detection
    - Multiple broad phase options: NXN (all-pairs), SAP (sweep-and-prune), EXPLICIT (precomputed pairs)
    - Mesh-mesh collision via SDF with contact reduction
    - Optional hydroelastic contact model for compliant surfaces

    For more details, see the `Newton collision pipeline guide`_ and `CollisionPipeline API`_.

    .. _Newton collision pipeline guide: https://newton-physics.github.io/newton/latest/concepts/collisions.html
    .. _CollisionPipeline API: https://newton-physics.github.io/newton/api/_generated/newton.CollisionPipeline.html
    """

    broad_phase: Literal["explicit", "nxn", "sap"] = "explicit"
    """Broad phase algorithm for collision detection.

    Options:

    - ``"explicit"``: Use precomputed shape pairs from ``model.shape_contact_pairs``.
    - ``"nxn"``: All-pairs brute force. Simple but O(n^2) complexity.
    - ``"sap"``: Sweep-and-prune. Good for scenes with many dynamic objects.

    Defaults to ``"explicit"`` (same as Newton's default when ``broad_phase=None``).
    """

    reduce_contacts: bool = True
    """Whether to reduce contacts for mesh-mesh collisions.

    When True, uses shared memory contact reduction to select representative contacts.
    Improves performance and stability for meshes with many vertices.

    Defaults to ``True`` (same as Newton's default).
    """

    rigid_contact_max: int | None = None
    """Maximum number of rigid contacts to allocate.

    Resolution order:

    1. If provided, use this value.
    2. Else if ``model.rigid_contact_max > 0``, use the model value.
    3. Else estimate automatically from model shape and pair metadata.

    Defaults to ``None`` (auto-estimate, same as Newton's default).
    """

    max_triangle_pairs: int = 1_000_000
    """Maximum number of triangle pairs allocated by narrow phase for mesh and heightfield collisions.

    Increase this when scenes with large/complex meshes or heightfields report
    triangle-pair overflow warnings.

    Defaults to ``1_000_000`` (same as Newton's default).
    """

    soft_contact_max: int | None = None
    """Maximum number of soft contacts to allocate.

    If None, computed as ``shape_count * particle_count``.

    Defaults to ``None`` (auto-compute, same as Newton's default).
    """

    soft_contact_gap: float = 0.01
    """Detection-only distance [m] added to the particle radius for soft contact generation.

    Defaults to ``0.01`` (same as Newton's default).
    """

    soft_contact_margin: float | None = None
    """Deprecated alias for :attr:`soft_contact_gap`.

    Accepted for backward compatibility with legacy configs and translated to
    ``soft_contact_gap`` by :meth:`to_pipeline_args`.
    """

    include_static_kinematic_pairs: bool | None = None
    """Whether to generate contacts for static-kinematic and kinematic-kinematic pairs.

    ``None`` preserves Newton's effective default (``True``) without clobbering
    solver-specific defaults (such as Steel's ``False``); on Newton 1.9+ where omitting
    the parameter warns, ``True`` is forwarded explicitly.
    """

    deterministic: Any | None = None
    """Optional determinism mode for the collision pipeline.

    Accepts ``bool``, ``"not_guaranteed"`` / ``"run_to_run"`` / ``"gpu_to_gpu"``,
    or :class:`warp.DeterministicMode`. :meth:`resolved_deterministic_mode` preserves
    the full enum (distinguishing ``RUN_TO_RUN`` from ``GPU_TO_GPU``); managers merge
    it with global determinism via :func:`merge_collision_deterministic` to keep the
    strongest requested guarantee. ``None`` inherits the manager or Newton default.
    """

    enable_rigid_soft_full_surface_contact: bool = False
    """Whether to generate soft contacts against full-surface-capable rigid colliders.

    When ``True``, Newton adds edge and triangle-interior soft contacts (in addition to the
    per-vertex particle contacts) so rigid features that pass between soft vertices are caught.
    Analytic shapes (boxes, capsules, spheres) are full-surface-capable without an SDF; any
    participating mesh/convex collider must carry a volume SDF.

    Defaults to ``False`` (same as Newton's default).
    """

    requires_grad: bool | None = None
    """Whether to enable gradient computation for collision.

    If ``None``, uses ``model.requires_grad``.

    Defaults to ``None`` (same as Newton's default).
    """

    sdf_hydroelastic_config: HydroelasticSDFCfg | None = None
    """Configuration for SDF-based hydroelastic collision handling.

    If ``None``, hydroelastic contacts are disabled.
    If set, enables hydroelastic contacts with the specified parameters.

    Defaults to ``None`` (hydroelastic disabled, same as Newton's default).
    """

    def resolved_deterministic_mode(self) -> Any | None:
        """Return ``None`` when unset, else the normalized ``wp.DeterministicMode`` (or ``bool``)."""
        if self.deterministic is None:
            return None
        return _coerce_collision_deterministic_mode(self.deterministic)

    def to_pipeline_args(self) -> dict[str, Any]:
        """Build keyword arguments for :class:`newton.CollisionPipeline`.

        Converts this configuration into the dict expected by
        ``CollisionPipeline.__init__``, handling nested config conversion
        (e.g. :class:`HydroelasticSDFCfg` → ``HydroelasticSDF.Config``),
        translating legacy ``soft_contact_margin`` to ``soft_contact_gap``,
        forwarding ``margin_contact_area`` when supported by the active runtime,
        normalizing ``deterministic`` for ``CollisionPipeline``, and preserving
        ``include_static_kinematic_pairs`` compatibility.

        Returns:
            Keyword arguments suitable for ``CollisionPipeline(model, **args)``.
        """
        from newton import CollisionPipeline
        from newton.geometry import HydroelasticSDF

        init_params = inspect.signature(CollisionPipeline.__init__).parameters
        cfg_dict = to_dict(self)

        legacy_margin = cfg_dict.pop("soft_contact_margin", None)
        soft_gap = cfg_dict.pop("soft_contact_gap", None)
        if legacy_margin is not None:
            if (
                soft_gap is not None
                and float(soft_gap) != 0.01
                and float(soft_gap) != float(legacy_margin)
            ):
                raise ValueError(
                    "Specify only one of soft_contact_gap or deprecated soft_contact_margin."
                )
            warnings.warn(
                "NewtonCollisionPipelineCfg.soft_contact_margin is deprecated; use soft_contact_gap instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            soft_gap = float(legacy_margin)
        resolved_gap = 0.01 if soft_gap is None else float(soft_gap)
        if "soft_contact_gap" in init_params:
            cfg_dict["soft_contact_gap"] = resolved_gap
        elif "soft_contact_margin" in init_params:
            cfg_dict["soft_contact_margin"] = resolved_gap

        raw_sk_pairs = cfg_dict.pop("include_static_kinematic_pairs", None)
        if "include_static_kinematic_pairs" in init_params:
            if raw_sk_pairs is not None:
                cfg_dict["include_static_kinematic_pairs"] = bool(raw_sk_pairs)
            elif init_params["include_static_kinematic_pairs"].default is None:
                cfg_dict["include_static_kinematic_pairs"] = True

        cfg_dict.pop("deterministic", None)
        if self.deterministic is not None:
            cfg_dict["deterministic"] = _coerce_collision_deterministic_bool(self.deterministic)

        hydro_cfg = cfg_dict.pop("sdf_hydroelastic_config", None)
        if hydro_cfg is not None:
            if isinstance(hydro_cfg, Mapping):
                hydro_kwargs = dict(hydro_cfg)
                hydro_params = inspect.signature(HydroelasticSDF.Config.__init__).parameters
                supports_margin_area = "margin_contact_area" in hydro_params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in hydro_params.values()
                )
                legacy_area = hydro_kwargs.get("margin_contact_area")
                if "margin_contact_area" in hydro_kwargs:
                    if legacy_area is None:
                        hydro_kwargs.pop("margin_contact_area", None)
                    elif supports_margin_area:
                        warnings.warn(
                            "HydroelasticSDFCfg.margin_contact_area is deprecated and removed in Newton 1.9; "
                            "forwarding to the active 1.8 runtime.",
                            DeprecationWarning,
                            stacklevel=2,
                        )
                    else:
                        hydro_kwargs.pop("margin_contact_area", None)
                        warnings.warn(
                            "HydroelasticSDFCfg.margin_contact_area is not supported by this Newton runtime; ignoring.",
                            DeprecationWarning,
                            stacklevel=2,
                        )
                cfg_dict["sdf_hydroelastic_config"] = HydroelasticSDF.Config(**hydro_kwargs)
            else:
                cfg_dict["sdf_hydroelastic_config"] = hydro_cfg
        return cfg_dict
