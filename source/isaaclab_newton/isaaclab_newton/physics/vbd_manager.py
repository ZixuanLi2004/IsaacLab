# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""VBD Newton manager."""

from __future__ import annotations

import inspect
import logging
import warnings
from collections.abc import Mapping

from newton import Model, ModelBuilder
from newton.solvers import SolverVBD

from .newton_manager import NewtonManager
from .vbd_manager_cfg import VBDSolverCfg

logger = logging.getLogger(__name__)

_LEGACY_VBD_AVBD_KEYS: tuple[str, ...] = (
    "rigid_avbd_beta",
    "rigid_avbd_linear_beta",
    "rigid_avbd_angular_beta",
    "rigid_contact_hard",
    "rigid_contact_k_start",
    "rigid_joint_linear_k_start",
    "rigid_joint_angular_k_start",
)


class NewtonVBDManager(NewtonManager):
    """Newton manager specialization for the VBD solver."""

    @classmethod
    def _prepare_builder_for_finalize(cls, builder: ModelBuilder) -> None:
        """Color the completed builder before allocating the model."""
        builder.color(balance_colors=False)

    @classmethod
    def _resolve_solver_kwargs(cls, solver_cfg: VBDSolverCfg) -> dict:
        """Build Newton 1.8 / 1.9 compatible keyword arguments for :class:`SolverVBD`.

        - Omits ``rigid_compliant_alm`` when ``None`` or ``True`` so Newton 1.8 never
          raises ``TypeError`` on ``None`` and Newton 1.9 emits zero deprecation warning.
        - Rejects ``rigid_compliant_alm=False`` cleanly (legacy AVBD path removed in 1.9).
        - Strips removed legacy AVBD penalty-seed arguments while warning on non-default values.
        - Maps ``particle_conservative_bound_relaxation`` -> ``dat_conservative_bound_relaxation``
          when supported.
        """
        kwargs = cls._filter_solver_kwargs(SolverVBD, solver_cfg)
        valid_vbd_params = inspect.signature(SolverVBD.__init__).parameters

        def _raw_cfg_get(key: str):
            if isinstance(solver_cfg, Mapping):
                return solver_cfg.get(key)
            return getattr(solver_cfg, key, None)

        alm_flag = kwargs.pop("rigid_compliant_alm", None)
        if alm_flag is None:
            alm_flag = _raw_cfg_get("rigid_compliant_alm")
        if alm_flag is False:
            raise ValueError(
                "SolverVBD rigid_compliant_alm=False (legacy AVBD path) is unsupported and removed in Newton 1.9; "
                "omit rigid_compliant_alm to use compliant ALM."
            )
        if alm_flag is not None and alm_flag is not True:
            raise ValueError(f"rigid_compliant_alm must be True or None, got {alm_flag!r}.")

        try:
            default_cfg = None if isinstance(solver_cfg, Mapping) else type(solver_cfg)()
        except Exception:
            default_cfg = None

        for legacy_key in _LEGACY_VBD_AVBD_KEYS:
            raw_val = kwargs.pop(legacy_key, None)
            if raw_val is None:
                raw_val = _raw_cfg_get(legacy_key)
            if raw_val is None:
                continue
            default_val = getattr(default_cfg, legacy_key, None) if default_cfg is not None else None
            is_legacy_default = (
                legacy_key == "rigid_contact_k_start"
                and default_val == 100.0
                and raw_val == 100.0
            )
            if not is_legacy_default:
                logger.warning(
                    "SolverVBD legacy AVBD argument %s=%r is removed in Newton 1.9 and ignored.",
                    legacy_key,
                    raw_val,
                )
                warnings.warn(
                    f"SolverVBD legacy AVBD argument {legacy_key}={raw_val!r} is removed in Newton 1.9 and ignored.",
                    DeprecationWarning,
                    stacklevel=2,
                )

        legacy_relax = kwargs.pop("particle_conservative_bound_relaxation", None)
        if legacy_relax is None:
            legacy_relax = _raw_cfg_get("particle_conservative_bound_relaxation")
        if legacy_relax is not None:
            if "dat_conservative_bound_relaxation" in valid_vbd_params:
                existing_dat = kwargs.get("dat_conservative_bound_relaxation")
                default_dat = (
                    getattr(default_cfg, "dat_conservative_bound_relaxation", None)
                    if default_cfg is not None
                    else None
                )
                if existing_dat is None or (default_dat is not None and existing_dat == default_dat):
                    kwargs["dat_conservative_bound_relaxation"] = legacy_relax
                elif existing_dat != legacy_relax:
                    logger.warning(
                        "Both particle_conservative_bound_relaxation=%r and "
                        "dat_conservative_bound_relaxation=%r were set; keeping dat_conservative_bound_relaxation.",
                        legacy_relax,
                        existing_dat,
                    )
                warnings.warn(
                    "SolverVBD particle_conservative_bound_relaxation is deprecated; "
                    "use dat_conservative_bound_relaxation instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            else:
                logger.warning(
                    "SolverVBD particle_conservative_bound_relaxation=%r is unsupported "
                    "by this Newton runtime and ignored.",
                    legacy_relax,
                )

        return kwargs

    @classmethod
    def _create_solver(cls, model: Model, solver_cfg: VBDSolverCfg) -> SolverVBD:
        """Construct the configured VBD solver."""
        return SolverVBD(model, **cls._resolve_solver_kwargs(solver_cfg))

    @classmethod
    def _build_solver(cls, model: Model, solver_cfg: VBDSolverCfg) -> None:
        """Construct VBD and configure its base-manager state."""
        NewtonManager._solver = cls._create_solver(model, solver_cfg)
        NewtonManager._use_single_state = False
        NewtonManager._needs_collision_pipeline = True
        NewtonManager._supports_rigid_body_force_input = not solver_cfg.integrate_with_external_rigid_solver

    @classmethod
    def _simulate_physics_only(cls) -> None:
        """Rebuild the VBD particle BVH before stepping physics."""
        if cls.backend.model.particle_count > 0 and hasattr(cls._solver, "rebuild_bvh"):
            cls._solver.rebuild_bvh(cls.backend.state_0)
        super()._simulate_physics_only()
