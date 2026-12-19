# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Stable Isaac Lab bindings for explicitly indexed Newton articulations.

Strided selections still alias Newton memory. Indexed selections keep stable dense
buffers for Lab kernels and publish writes through the original, complete model.
"""

from __future__ import annotations

from functools import wraps
from inspect import Parameter, signature
from typing import Any

import warp as wp

from isaaclab.utils.warp.index_kernel import IndexKernelDispatcher

from isaaclab_newton.physics import NewtonManager as SimulationManager

from .joint_property_contracts import validate_joint_friction_write


def _resolve_articulation_view_cls(view_cls=None):
    if view_cls is not None:
        return view_cls
    from newton.selection import ArticulationView

    return ArticulationView


def supports_non_homogeneous_view(view_cls=None) -> bool:
    """Return whether *view_cls* accepts ``homogeneous=...`` in ``__init__``."""
    cls = _resolve_articulation_view_cls(view_cls)
    try:
        params = signature(cls.__init__).parameters
    except (TypeError, ValueError):
        return False
    if "homogeneous" in params:
        return True
    return any(param.kind is Parameter.VAR_KEYWORD for param in params.values())


def create_articulation_view(model, pattern, *, homogeneous: bool = False, view_cls=None, **kwargs):
    """Construct an ``ArticulationView`` with dual-compatible ``homogeneous`` probing.

    Works against both installed Newton 1.8 ``site-packages`` and workspace Newton 1.9+,
    as well as legacy or mock view classes that only expose ``allow_partial_layouts``
    or omit ``homogeneous``.
    """
    cls = _resolve_articulation_view_cls(view_cls)
    call_kwargs = dict(kwargs)
    try:
        params = signature(cls.__init__).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_var_kw = any(param.kind is Parameter.VAR_KEYWORD for param in params.values())
    if "homogeneous" in params or accepts_var_kw:
        call_kwargs["homogeneous"] = homogeneous
    elif not homogeneous and "allow_partial_layouts" in params:
        call_kwargs["allow_partial_layouts"] = True
    return cls(model, pattern, **call_kwargs)


def view_uses_explicit_indices(view) -> bool:
    """Return True if *view* addresses any built-in, custom, or root layout via explicit indices."""
    if bool(getattr(view, "uses_explicit_model_indices", False)):
        return True
    frequency_layouts = getattr(view, "frequency_layouts", None) or {}
    if any(
        layout is not None and bool(getattr(layout, "uses_explicit_model_indices", False))
        for layout in frequency_layouts.values()
    ):
        return True
    root_layouts = getattr(view, "_root_layouts", None) or ()
    return any(
        layout is not None and bool(getattr(layout, "uses_explicit_model_indices", False))
        for layout in root_layouts
    )


@wp.kernel(enable_backward=False)
def _select_rows(ids: wp.array(dtype=Any), mask: wp.array(dtype=wp.bool)):
    mask[wp.int32(ids[wp.tid()])] = True


_SELECT_ROWS = IndexKernelDispatcher(_select_rows, ("ids",))


@wp.kernel(enable_backward=False)
def _gather_gravity(
    source: wp.array(dtype=wp.vec3),
    worlds: wp.array(dtype=int),
    target: wp.array(dtype=wp.vec3),
):
    row = wp.tid()
    world = worlds[row]
    if world < 0:
        world = source.shape[0] - 1
    target[row] = source[world]


class IndexedBindings:
    """Track the full native selection arrays underlying Lab's sliced aliases."""

    def __init__(
        self,
        view,
        *,
        model=None,
        state_getter=None,
        state_1_getter=None,
        control_getter=None,
    ):
        self.view = view
        self._managed = model is None and state_getter is None and control_getter is None
        self.model = SimulationManager.get_model() if model is None else model
        self._state_getter = state_getter
        self._state_1_getter = state_1_getter
        self._control_getter = control_getter
        if view.model is not self.model:
            raise RuntimeError("Newton articulation model changed; rebuild the articulation view before rebinding.")
        self.count_per_world = int(getattr(view, "count_per_world", 1))
        if self.count_per_world != 1:
            raise ValueError(
                "Isaac Lab articulations require exactly one selected articulation per world "
                f"(got count_per_world={self.count_per_world})."
            )
        self.enabled = (
            bool(getattr(view, "is_sparse", False))
            or getattr(view, "world_count", self.model.world_count) != self.model.world_count
            or view_uses_explicit_indices(view)
        )
        self.entries = {}
        self.writing = False
        self.row_mask = wp.zeros(view.count, dtype=wp.bool, device=view.device) if self.enabled else None

    def _get_model(self):
        return SimulationManager.get_model() if self._managed else self.model

    def _get_state_0(self):
        if self._state_getter is not None:
            return self._state_getter()
        return SimulationManager.get_state_0() if self._managed else None

    def _get_state_1(self):
        if self._state_1_getter is not None:
            return self._state_1_getter()
        return SimulationManager.get_state_1() if self._managed else None

    def _get_control(self):
        if self._control_getter is not None:
            return self._control_getter()
        return SimulationManager.get_control() if self._managed else None

    def _source(self, kind):
        current_model = self._get_model()
        if current_model is not self.model:
            raise RuntimeError("Newton articulation model changed; rebuild the articulation view before rebinding.")
        return {
            "model": self._get_model,
            "state": self._get_state_0,
            "control": self._get_control,
        }[kind]()

    def is_root_available(self) -> bool:
        """Return whether the bound view exposes root transforms/velocities."""
        if getattr(self.view, "_root_unavailable_reason", None) is not None:
            return False
        root_layouts = getattr(self.view, "_root_layouts", None)
        if root_layouts is not None and any(layout is None for layout in root_layouts):
            return False
        return True

    def is_attribute_available(self, name: str, source=None) -> bool:
        """Return whether attribute *name* has an available layout on this view."""
        freq_name = ":".join(name.split(".")) if "." in name else name
        freq_source = self.model if source is None else source
        get_freq = getattr(freq_source, "get_attribute_frequency", None)
        if not callable(get_freq):
            get_freq = getattr(self.model, "get_attribute_frequency", None)
        if not callable(get_freq):
            return False
        try:
            freq = get_freq(freq_name)
        except Exception:
            return False
        unavailable = getattr(self.view, "_unavailable_reasons", None) or {}
        if freq in unavailable:
            return False
        layouts = getattr(self.view, "frequency_layouts", None) or {}
        return layouts.get(freq) is not None

    def _bind(self, key, source, getter, setter):
        values = getter(source)
        if self.enabled and values is not None:
            # A sparse, multi-articulation, or explicit-index layout can return
            # copies or native aliases depending on frequency. Own every dense
            # binding so state swaps never copy into an inactive native State
            # and copy-backed getters always flush back through the setter.
            values = wp.clone(values)
            control = self._get_control()
            kind = (
                "model"
                if source is self.model
                else "control"
                if (control is not None and source is control)
                else "state"
            )
            self.entries[key] = (values, kind, getter, setter)
            if kind == "state" and (other_state := self._get_state_1()) is not None:
                getter(other_state)
        return values

    def get_attribute(self, name, source):
        return self._bind(
            name,
            source,
            lambda src: self.view.get_attribute(name, src),
            lambda dst, values, mask: self.view.set_attribute(name, dst, values, mask),
        )

    def get_root_transforms(self, source):
        if self.view.is_floating_base is False:
            source = self.model
        return self._bind("root_pose", source, self.view.get_root_transforms, self.view.set_root_transforms)

    def get_root_velocities(self, source):
        return self._bind("root_velocity", source, self.view.get_root_velocities, self.view.set_root_velocities)

    def get_link_transforms(self, source):
        return self.get_attribute("body_q", source)

    def get_link_velocities(self, source):
        return self.get_attribute("body_qd", source)

    def get_dof_positions(self, source):
        return self.get_attribute("joint_q", source)

    def get_dof_velocities(self, source):
        return self.get_attribute("joint_qd", source)

    def refresh(self, *keys):
        if not self.enabled or self.writing:
            return
        for key in keys or self.entries:
            if key not in self.entries:
                continue
            bound, kind, getter, _ = self.entries[key]
            src = self._source(kind)
            if src is None:
                continue
            current = getter(src)
            # Newton alternates State objects inside a decimation loop. Keep Lab's
            # aliases pinned even when the native getter uses a different cache entry.
            if current is not None and current.ptr != bound.ptr:
                wp.copy(bound, current)

    def flush(self, *keys, mask=None):
        if not self.enabled:
            return
        for key in keys:
            if key in self.entries:
                bound, kind, _, setter = self.entries[key]
                src = self._source(kind)
                if src is not None:
                    setter(src, bound, mask)

    def refresh_gravity(self, target):
        if self.enabled:
            world_ids = getattr(self.view, "world_ids", None)
            if world_ids is None:
                world_ids = wp.array(list(range(self.view.world_count)), dtype=int, device=self.view.device)
            wp.launch(
                _gather_gravity,
                dim=self.view.count,
                inputs=[self._source("model").gravity, world_ids],
                outputs=[target],
                device=self.view.device,
            )


def indexed_write(*keys):
    """Gather before a native Lab writer and scatter its selected rows on success."""

    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            # Capability rejection must precede gather/refresh as well as the
            # native writer: failed parameter updates leave staging unchanged.
            if "joint_friction" in keys:
                selection = {key: kwargs[key] for key in ("joint_ids", "env_ids", "joint_mask", "env_mask")
                             if key in kwargs}
                for key in ("joint_friction_coeff", "joint_dynamic_friction_coeff"):
                    value = kwargs.get(key)
                    if value is not None:
                        validate_joint_friction_write(
                            self, SimulationManager._solver, value,
                            masked=method.__name__.endswith("_mask"), **selection,
                        )
            bindings = self.data._indexed_bindings
            if bindings.writing:
                return method(self, *args, **kwargs)
            # Reject unsafe selectors before the writer can touch either its
            # dense staging buffers or native arrays. Mask validation reads
            # metadata only and remains safe inside a captured step.
            env_ids, env_mask = self._validate_env_selection(
                env_ids=kwargs.get("env_ids"), env_mask=kwargs.get("env_mask")
            )
            if "env_ids" in kwargs:
                kwargs["env_ids"] = env_ids
            if "env_mask" in kwargs:
                kwargs["env_mask"] = env_mask
            if not bindings.enabled:
                return method(self, *args, **kwargs)
            if "root_pose" in keys and not self.root_view.is_floating_base:
                from newton import ModelFlags

                SimulationManager.assert_notify_model_changed_graphable(ModelFlags.JOINT_PROPERTIES)
            # Writers may read related inertia, root frames or joint properties.
            bindings.refresh()
            self.data._gather_joint_coordinates()
            bindings.writing = True
            try:
                result = method(self, *args, **kwargs)
                mask = kwargs.get("env_mask")
                if mask is None and kwargs.get("env_ids") is not None:
                    ids = self._resolve_env_ids(kwargs["env_ids"])
                    mask = bindings.row_mask
                    mask.zero_()
                    wp.launch(
                        _SELECT_ROWS.select(ids),
                        dim=ids.shape[0],
                        inputs=[ids],
                        outputs=[mask],
                        device=self.device,
                    )
                bindings.flush(*keys, mask=mask)
                # Fixed-root writes notify the solver synchronously in the native
                # implementation; repeat after scatter so it sees the new transform.
                if "root_pose" in keys and not self.root_view.is_floating_base:
                    from newton import ModelFlags

                    if SimulationManager._notify_solvers():
                        SimulationManager.notify_model_changed(ModelFlags.JOINT_PROPERTIES)
                return result
            finally:
                bindings.writing = False

        return wrapped

    return decorate
