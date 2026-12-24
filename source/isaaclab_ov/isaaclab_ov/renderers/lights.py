# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime UsdLux light attribute writes for OVRTX-owned scenes (Legacy and OVStage)."""

from __future__ import annotations

import logging
import os
import weakref
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp

# Prevent ovrtx from aborting or loading a conflicting libusd if pxr was imported first.
os.environ.setdefault("OVRTX_SKIP_USD_CHECK", "1")

try:
    import ovstage
except ImportError:  # pragma: no cover - optional runtime dependency
    ovstage = None  # type: ignore[assignment]

try:
    from ovrtx import BindingFlag, DataAccess, PrimMode, Semantic
except ImportError:  # pragma: no cover - optional runtime dependency
    BindingFlag = DataAccess = PrimMode = Semantic = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from .ovrtx_renderer import OVRTXRenderer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LightAttrSchema:
    """Static layout and binding metadata for one hot-updatable light attribute."""

    kind: str
    """Logical kind: ``"float32"``, ``"color3f"``, ``"bool"``, or ``"xform"``."""
    legacy_dtype: str | None
    """Legacy ``ovrtx.Renderer.bind_attribute`` dtype string, or ``None`` for semantic xform bindings."""
    legacy_shape: tuple[int, ...] | None
    """Per-prim trailing shape passed to legacy ``bind_attribute``, or ``None`` for scalar/xform."""
    trailing_shape: tuple[int, ...]
    """Expected trailing dimensions beyond the leading prim axis ``(N, *trailing_shape)``."""
    torch_dtype: torch.dtype
    """Persistent PyTorch buffer dtype."""
    np_dtype: Any
    """Corresponding NumPy dtype."""
    is_bool: bool = False
    """Whether the attribute stores boolean values."""
    is_xform: bool = False
    """Whether the attribute is ``omni:xform`` (4x4 row-vector float64 world transform)."""


_FLOAT_SCALAR = LightAttrSchema(
    kind="float32",
    legacy_dtype="float32",
    legacy_shape=None,
    trailing_shape=(),
    torch_dtype=torch.float32,
    np_dtype=np.float32,
)
_COLOR_VEC3 = LightAttrSchema(
    kind="color3f",
    legacy_dtype="float32",
    legacy_shape=(3,),
    trailing_shape=(3,),
    torch_dtype=torch.float32,
    np_dtype=np.float32,
)
_BOOL_SCALAR = LightAttrSchema(
    kind="bool",
    legacy_dtype="bool",
    legacy_shape=None,
    trailing_shape=(),
    torch_dtype=torch.bool,
    np_dtype=np.bool_,
    is_bool=True,
)
_XFORM_MAT44 = LightAttrSchema(
    kind="xform",
    legacy_dtype=None,
    legacy_shape=None,
    trailing_shape=(4, 4),
    torch_dtype=torch.float64,
    np_dtype=np.float64,
    is_xform=True,
)

LIGHT_ATTRIBUTE_SCHEMAS: Mapping[str, LightAttrSchema] = MappingProxyType(
    {
        "inputs:intensity": _FLOAT_SCALAR,
        "inputs:exposure": _FLOAT_SCALAR,
        "inputs:color": _COLOR_VEC3,
        "inputs:angle": _FLOAT_SCALAR,
        "inputs:diffuse": _FLOAT_SCALAR,
        "inputs:colorTemperature": _FLOAT_SCALAR,
        "inputs:width": _FLOAT_SCALAR,
        "inputs:height": _FLOAT_SCALAR,
        "inputs:radius": _FLOAT_SCALAR,
        "inputs:length": _FLOAT_SCALAR,
        "inputs:normalize": _BOOL_SCALAR,
        "inputs:shaping:cone:angle": _FLOAT_SCALAR,
        "inputs:shaping:cone:softness": _FLOAT_SCALAR,
        "inputs:shaping:focus": _FLOAT_SCALAR,
        "inputs:treatAsLine": _BOOL_SCALAR,
        "visibleInPrimaryRay": _BOOL_SCALAR,
        "omni:xform": _XFORM_MAT44,
    }
)

# Verified hot-updatable (light_type -> attribute names) supported on BOTH Legacy and OVStage
# in ovrtx 0.5.1 (plus DiskLight shaping/radius entries enabled for Phase 1 GPU verification).
# Universally rejected SILENT_NOOP / API_ERROR attributes (inputs:specular,
# inputs:enableColorTemperature, inputs:shadow:enable, RectLight/inputs:shaping:focus,
# SphereLight/inputs:treatAsPoint) are intentionally excluded.
COMMON_LIGHT_ATTRIBUTE_WHITELIST: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "DistantLight": frozenset(
            {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:angle",
                "inputs:diffuse",
                "inputs:colorTemperature",
                "omni:xform",
            }
        ),
        "RectLight": frozenset(
            {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:diffuse",
                "inputs:colorTemperature",
                "inputs:width",
                "inputs:height",
                "inputs:normalize",
                "inputs:shaping:cone:angle",
                "inputs:shaping:cone:softness",
                "omni:xform",
            }
        ),
        "SphereLight": frozenset(
            {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:diffuse",
                "inputs:colorTemperature",
                "inputs:radius",
                "inputs:normalize",
                "inputs:shaping:cone:angle",
                "inputs:shaping:cone:softness",
                "inputs:shaping:focus",
                "omni:xform",
            }
        ),
        "CylinderLight": frozenset(
            {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:diffuse",
                "inputs:colorTemperature",
                "inputs:radius",
                "inputs:length",
                "inputs:normalize",
                "omni:xform",
            }
        ),
        "DiskLight": frozenset(
            {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:diffuse",
                "inputs:colorTemperature",
                "inputs:radius",
                "inputs:normalize",
                "inputs:shaping:cone:angle",
                "inputs:shaping:cone:softness",
                "inputs:shaping:focus",
                "omni:xform",
            }
        ),
        "DomeLight": frozenset(
            {
                "inputs:intensity",
                "inputs:exposure",
                "inputs:color",
                "inputs:diffuse",
                "inputs:colorTemperature",
                "omni:xform",
            }
        ),
    }
)

# Verified OVStage-only hot-updatable attributes (Legacy bind_attribute raises API_ERROR).
OVSTAGE_ONLY_LIGHT_ATTRIBUTES: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "CylinderLight": frozenset({"inputs:treatAsLine"}),
        "DomeLight": frozenset({"visibleInPrimaryRay"}),
    }
)

SUPPORTED_LIGHT_TYPES: frozenset[str] = frozenset(COMMON_LIGHT_ATTRIBUTE_WHITELIST.keys())

# Known SILENT_NOOP / API_ERROR pairs explicitly rejected with diagnostic explanations.
_REJECTED_GLOBAL_REASONS: Mapping[str, str] = MappingProxyType(
    {
        "inputs:specular": "SILENT_NOOP during OVRTX runtime hot-update",
        "inputs:enableColorTemperature": (
            "SILENT_NOOP during OVRTX runtime hot-update (must be authored at stage build time)"
        ),
        "inputs:shadow:enable": "SILENT_NOOP in OVRTX RTPT and runtime hot-update",
    }
)
_REJECTED_PAIR_REASONS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("RectLight", "inputs:shaping:focus"): "SILENT_NOOP on RectLight in OVRTX 0.5.1",
        ("SphereLight", "inputs:treatAsPoint"): (
            "Legacy API_ERROR and OVStage SILENT_NOOP on SphereLight in OVRTX 0.5.1"
        ),
    }
)


def is_supported_light_attribute(
    light_type: str,
    attribute_name: str,
    *,
    use_ovstage: bool = False,
) -> bool:
    """Return whether ``(light_type, attribute_name)`` is whitelisted for runtime hot-update."""
    if light_type not in COMMON_LIGHT_ATTRIBUTE_WHITELIST:
        return False
    if attribute_name in COMMON_LIGHT_ATTRIBUTE_WHITELIST[light_type]:
        return True
    if use_ovstage and attribute_name in OVSTAGE_ONLY_LIGHT_ATTRIBUTES.get(light_type, ()):
        return True
    return False


def validate_light_attribute(
    light_type: str,
    attribute_name: str,
    *,
    use_ovstage: bool | None = None,
) -> LightAttrSchema:
    """Validate ``(light_type, attribute_name)`` against the OVRTX hot-update whitelist.

    Args:
        light_type: Canonical USD light type name (e.g., ``"DistantLight"``).
        attribute_name: USD / OVRTX attribute name (e.g., ``"inputs:intensity"``, ``"omni:xform"``).
        use_ovstage: When ``False``, rejects OVStage-only attributes (e.g., ``DomeLight/visibleInPrimaryRay``,
            ``CylinderLight/inputs:treatAsLine``). When ``True``, permits common and OVStage-only
            attributes. When ``None``, permits any attribute valid on at least one OVRTX backend mode.

    Returns:
        The matching :class:`LightAttrSchema`.

    Raises:
        ValueError: If ``light_type`` or ``(light_type, attribute_name)`` is unsupported.
    """
    if light_type not in COMMON_LIGHT_ATTRIBUTE_WHITELIST:
        raise ValueError(
            f"Unsupported OVRTX light_type {light_type!r}. "
            f"Expected one of {sorted(COMMON_LIGHT_ATTRIBUTE_WHITELIST)}."
        )
    if attribute_name in _REJECTED_GLOBAL_REASONS:
        raise ValueError(
            f"OVRTX light attribute {attribute_name!r} on {light_type!r} is rejected: "
            f"{_REJECTED_GLOBAL_REASONS[attribute_name]}."
        )
    if (light_type, attribute_name) in _REJECTED_PAIR_REASONS:
        raise ValueError(
            f"OVRTX light attribute {attribute_name!r} on {light_type!r} is rejected: "
            f"{_REJECTED_PAIR_REASONS[(light_type, attribute_name)]}."
        )
    if attribute_name in COMMON_LIGHT_ATTRIBUTE_WHITELIST[light_type]:
        return LIGHT_ATTRIBUTE_SCHEMAS[attribute_name]
    if attribute_name in OVSTAGE_ONLY_LIGHT_ATTRIBUTES.get(light_type, ()):
        if use_ovstage is False:
            raise ValueError(
                f"OVRTX light attribute {attribute_name!r} on {light_type!r} requires OVStage "
                "(Legacy bind_attribute raises API_ERROR)."
            )
        return LIGHT_ATTRIBUTE_SCHEMAS[attribute_name]
    raise ValueError(
        f"Unsupported OVRTX light attribute {attribute_name!r} for {light_type!r}. "
        f"Allowed common attributes: {sorted(COMMON_LIGHT_ATTRIBUTE_WHITELIST[light_type])}."
    )


@dataclass(frozen=True)
class LightBindingSpec:
    """Compiled binding specification for one homogeneous group of OVRTX light prims."""

    key: str
    """Unique caller-defined identifier used to address this binding in :meth:`OVRTXLightWriter.update`."""
    light_type: str
    """Canonical USD light type (e.g., ``"DistantLight"``, ``"RectLight"``, ``"SphereLight"``, ``"DiskLight"``)."""
    prim_paths: tuple[str, ...]
    """Ordered absolute light prim paths in the detached OVRTX stage (length ``N >= 1``)."""
    attribute_name: str
    """Whitelisted USD/OVRTX attribute name (e.g., ``"inputs:intensity"``, ``"inputs:color"``, ``"omni:xform"``)."""

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"LightBindingSpec.key must be a non-empty string, got {self.key!r}.")
        normalized_paths = tuple(str(path) for path in self.prim_paths)
        if not normalized_paths or any(not path.startswith("/") for path in normalized_paths):
            raise ValueError(
                f"LightBindingSpec {self.key!r} requires a non-empty sequence of absolute prim paths, "
                f"got {normalized_paths!r}."
            )
        object.__setattr__(self, "prim_paths", normalized_paths)
        validate_light_attribute(self.light_type, self.attribute_name, use_ovstage=None)


def _xform_tensor_from_numpy(xforms: np.ndarray) -> Any:
    from isaaclab_ov.stage import xform_tensor_from_numpy

    return xform_tensor_from_numpy(xforms)


def _xform_tensor_from_warp(xforms: wp.array) -> Any:
    from isaaclab_ov.stage import xform_tensor_from_warp

    return xform_tensor_from_warp(xforms)


class OVRTXLightWriter:
    """Compile OVRTX UsdLux attribute bindings once and publish dirty light buffers.

    Supports both Legacy (``bind_attribute(..., PrimMode.EXISTING_ONLY, flags=BindingFlag.OPTIMIZE)``
    + ``write_async``) and OVStage (``stage.query_from_path_list`` + ``stage.write_attribute``)
    paths without degrading ``async_rendering`` pipelining.

    Buffers reside persistently on ``renderer._device`` and accept updates from either CPU NumPy
    arrays (e.g., IPC worker payloads) or CUDA/CPU PyTorch tensors. ``omni:resetXformStack = True``
    is authored **strictly** on prims that have an explicit ``omni:xform`` binding so ancestor
    transforms on non-repositioned lights (such as room descendant lights) remain untouched.
    """

    def __init__(self, renderer: OVRTXRenderer, specs: Sequence[LightBindingSpec]) -> None:
        if not getattr(renderer, "_initialized_scene", False):
            raise RuntimeError("OVRTX must ingest its detached scene before light writes are compiled.")

        use_ovstage = bool(getattr(renderer, "_use_ovstage", False))
        validated: list[tuple[LightBindingSpec, LightAttrSchema]] = []
        seen_keys: set[str] = set()
        for spec in specs:
            if not isinstance(spec, LightBindingSpec):
                raise TypeError(f"Expected LightBindingSpec, got {type(spec).__name__}.")
            if spec.key in seen_keys:
                raise ValueError(f"Duplicate LightBindingSpec key: {spec.key!r}.")
            schema = validate_light_attribute(spec.light_type, spec.attribute_name, use_ovstage=use_ovstage)
            seen_keys.add(spec.key)
            validated.append((spec, schema))

        self._renderer_ref = weakref.ref(renderer)
        self._use_ovstage = use_ovstage
        self._device = str(getattr(renderer, "_device", "cuda:0"))
        self._torch_device = torch.device(self._device)
        self._is_cuda = self._torch_device.type == "cuda"
        self._event: wp.Event | None = wp.Event(device=self._device) if self._is_cuda else None
        self._producer_stream: wp.Stream | None = None
        self._specs: dict[str, LightBindingSpec] = {}
        self._schemas: dict[str, LightAttrSchema] = {}
        self._buffers: dict[str, torch.Tensor] = {}
        self._host_bool_buffers: dict[str, np.ndarray] = {}
        self._xform_warp_views: dict[str, wp.array] = {}
        self._dirty_keys: set[str] = set()
        self._initialized_keys: set[str] = set()
        self._operations: tuple[Any, ...] = ()
        self._pending_keepalive: tuple[Any, ...] = ()
        self._addresses: list[tuple[str, Any, Any | None, str, LightAttrSchema]] = []
        self._closed = False

        # Allocate persistent buffers before mutating backend state.
        for spec, schema in validated:
            count = len(spec.prim_paths)
            if schema.is_xform:
                buf = (
                    torch.eye(4, dtype=torch.float64, device=self._torch_device)
                    .unsqueeze(0)
                    .repeat(count, 1, 1)
                    .contiguous()
                )
            else:
                buf = torch.zeros((count, *schema.trailing_shape), dtype=schema.torch_dtype, device=self._torch_device)
            self._specs[spec.key] = spec
            self._schemas[spec.key] = schema
            self._buffers[spec.key] = buf
            if schema.is_bool and use_ovstage:
                self._host_bool_buffers[spec.key] = np.zeros(count, dtype=np.bool_)
            if schema.is_xform and use_ovstage and self._is_cuda:
                self._xform_warp_views[spec.key] = wp.from_torch(buf, dtype=wp.mat44d)

        # Author omni:resetXformStack = True ONLY on prims with an explicit omni:xform binding.
        xform_prim_paths: list[str] = []
        seen_xform_paths: set[str] = set()
        for spec, schema in validated:
            if not schema.is_xform:
                continue
            for path in spec.prim_paths:
                if path not in seen_xform_paths:
                    seen_xform_paths.add(path)
                    xform_prim_paths.append(path)

        try:
            if xform_prim_paths:
                self._author_reset_xform_stack(renderer, xform_prim_paths)

            for spec, schema in validated:
                prim_paths = list(spec.prim_paths)
                if use_ovstage:
                    path_list = renderer.backend.paths.create_path_list_from_strings(prim_paths)
                    try:
                        address = renderer.backend.stage.query_from_path_list(path_list)
                    except Exception:
                        renderer.backend.paths.destroy_path_list(path_list)
                        raise
                else:
                    path_list = None
                    if schema.is_xform:
                        address = renderer.backend.renderer.bind_attribute(
                            prim_paths=prim_paths,
                            attribute_name=spec.attribute_name,
                            semantic=Semantic.XFORM_MAT4x4,
                            prim_mode=PrimMode.EXISTING_ONLY,
                            flags=BindingFlag.OPTIMIZE,
                        )
                    else:
                        bind_kwargs: dict[str, Any] = {
                            "prim_paths": prim_paths,
                            "attribute_name": spec.attribute_name,
                            "dtype": schema.legacy_dtype,
                            "prim_mode": PrimMode.EXISTING_ONLY,
                            "flags": BindingFlag.OPTIMIZE,
                        }
                        if schema.legacy_shape is not None:
                            bind_kwargs["shape"] = schema.legacy_shape
                        address = renderer.backend.renderer.bind_attribute(**bind_kwargs)
                    if address is None:
                        raise RuntimeError(
                            f"OVRTX bind_attribute returned None for {spec.key!r} ({spec.attribute_name!r})."
                        )
                self._addresses.append((spec.key, address, path_list, spec.attribute_name, schema))
        except Exception:
            self._release_backend_addresses(renderer)
            self._buffers.clear()
            self._host_bool_buffers.clear()
            self._xform_warp_views.clear()
            self._initialized_keys.clear()
            self._event = None
            raise

        register = getattr(renderer, "register_light_writer", None)
        if callable(register):
            register(self)

    @staticmethod
    def _author_reset_xform_stack(renderer: OVRTXRenderer, prim_paths: list[str]) -> None:
        reset_flags = np.full(len(prim_paths), True, dtype=np.bool_)
        if renderer._use_ovstage:
            path_list = renderer.backend.paths.create_path_list_from_strings(prim_paths)
            try:
                with renderer.backend.stage.query_from_path_list(path_list) as query:
                    renderer.backend.stage.write_attribute(
                        query,
                        "omni:resetXformStack",
                        ordinal=renderer._current_ordinal,
                        tensors=reset_flags,
                        is_array=False,
                    ).wait()
            finally:
                renderer.backend.paths.destroy_path_list(path_list)
        else:
            renderer.backend.renderer.write_attribute(
                prim_paths=prim_paths,
                attribute_name="omni:resetXformStack",
                tensor=reset_flags,
            )

    @property
    def specs(self) -> Mapping[str, LightBindingSpec]:
        """Read-only view of compiled light binding specs keyed by ``spec.key``."""
        return MappingProxyType(self._specs)

    @property
    def buffers(self) -> Mapping[str, torch.Tensor]:
        """Read-only view of persistent device buffers keyed by ``spec.key``."""
        return MappingProxyType(self._buffers)

    @property
    def dirty_keys(self) -> frozenset[str]:
        """Keys queued for the next :meth:`publish` call."""
        return frozenset(self._dirty_keys)

    @property
    def closed(self) -> bool:
        """Whether this writer has been closed."""
        return self._closed

    def _coerce_value(
        self,
        key: str,
        value: np.ndarray | torch.Tensor,
        expected_count: int,
    ) -> tuple[torch.Tensor, np.ndarray | None]:
        schema = self._schemas[key]
        expected_shape = (expected_count, *schema.trailing_shape)
        if isinstance(value, torch.Tensor):
            tensor = value.detach()
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"OVRTX light binding {key!r} expects shape {expected_shape}, got {tuple(tensor.shape)}."
                )
            if schema.is_bool:
                if tensor.dtype != torch.bool:
                    raise TypeError(f"OVRTX light binding {key!r} requires bool tensor, got {tensor.dtype}.")
            else:
                if tensor.dtype == torch.bool or not tensor.is_floating_point():
                    raise TypeError(
                        f"OVRTX light binding {key!r} requires floating-point tensor, got {tensor.dtype}."
                    )
                if tensor.dtype != schema.torch_dtype:
                    tensor = tensor.to(dtype=schema.torch_dtype)
            if tensor.device != self._torch_device:
                tensor = tensor.to(device=self._torch_device, non_blocking=False)
            tensor = tensor.contiguous()
            host_bool = None
            if schema.is_bool and self._use_ovstage:
                host_bool = np.ascontiguousarray(value.detach().to(device="cpu", dtype=torch.bool).numpy())
            return tensor, host_bool

        array = np.asarray(value)
        if array.shape != expected_shape:
            raise ValueError(f"OVRTX light binding {key!r} expects shape {expected_shape}, got {array.shape}.")
        if schema.is_bool:
            if array.dtype != np.bool_:
                raise TypeError(f"OVRTX light binding {key!r} requires bool array, got {array.dtype}.")
            array = np.ascontiguousarray(array, dtype=np.bool_)
            tensor = torch.from_numpy(array).to(device=self._torch_device)
            return tensor, array if self._use_ovstage else None

        if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"OVRTX light binding {key!r} requires floating-point array, got {array.dtype}.")
        array = np.ascontiguousarray(array, dtype=schema.np_dtype)
        if not np.isfinite(array).all():
            raise ValueError(f"OVRTX light binding {key!r} contains non-finite values.")
        tensor = torch.from_numpy(array).to(device=self._torch_device)
        return tensor, None

    def update(
        self,
        values_by_key: Mapping[str, np.ndarray | torch.Tensor],
        *,
        indices: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Copy CPU NumPy or CUDA/CPU Torch light values into persistent device buffers and mark dirty.

        Args:
            values_by_key: Mapping from ``LightBindingSpec.key`` to replacement values.
            indices: Optional 1-D integer indices selecting a subset of prims to update. When
                ``None``, every prim in each key's binding is updated.
        """
        if self._closed:
            raise RuntimeError("Cannot update a closed OVRTXLightWriter.")
        if self._operations:
            self.drain()
        if not values_by_key:
            return

        for key in values_by_key:
            if key not in self._buffers:
                raise KeyError(f"Unknown OVRTX light binding key: {key!r}.")

        idx_torch: torch.Tensor | None = None
        idx_np: np.ndarray | None = None
        if indices is not None:
            uninitialized = [key for key in values_by_key if key not in self._initialized_keys]
            idx_check: torch.Tensor | None = None
            idx_raw: torch.Tensor | None = None
            if isinstance(indices, torch.Tensor):
                idx_raw = indices.detach().reshape(-1)
                if idx_raw.dtype == torch.bool or idx_raw.is_floating_point() or idx_raw.is_complex():
                    raise TypeError(f"Light update indices must be integers, got {idx_raw.dtype}.")
                expected_count = int(idx_raw.numel())
                if expected_count == 0:
                    return
                if idx_raw.device.type == "cpu":
                    idx_check = idx_raw
                else:
                    idx_torch = idx_raw.to(device=self._torch_device, dtype=torch.long)
                    idx_check = idx_torch
                min_idx = int(idx_check.min().item())
                max_idx = int(idx_check.max().item())
            else:
                if (
                    not isinstance(indices, np.ndarray | str | bytes)
                    and isinstance(indices, Sequence)
                    and len(indices) == 0
                ):
                    return
                idx_np = np.asarray(indices)
                if idx_np.dtype == np.bool_ or not np.issubdtype(idx_np.dtype, np.integer):
                    raise TypeError(f"Light update indices must be integers, got {idx_np.dtype}.")
                idx_np = np.ascontiguousarray(idx_np.reshape(-1), dtype=np.int64)
                expected_count = int(idx_np.size)
                if expected_count == 0:
                    return
                min_idx = int(idx_np.min())
                max_idx = int(idx_np.max())

            for key in values_by_key:
                limit = len(self._specs[key].prim_paths)
                if min_idx < 0 or max_idx >= limit:
                    raise IndexError(
                        f"Light update indices out of range [0, {limit}) for key {key!r} "
                        f"(got min={min_idx}, max={max_idx})."
                    )
            if uninitialized:
                unique_count = (
                    int(np.unique(idx_np).size)
                    if idx_np is not None
                    else int(torch.unique(idx_check).numel())
                )
                for key in uninitialized:
                    limit = len(self._specs[key].prim_paths)
                    if unique_count != limit:
                        raise RuntimeError(
                            f"OVRTX light binding {key!r} requires full-batch initialization "
                            f"(all {limit} prims) before partial indexed updates "
                            f"(got {unique_count} unique index/indices)."
                        )

            if idx_torch is None:
                if idx_np is not None:
                    idx_torch = torch.from_numpy(idx_np).to(device=self._torch_device)
                else:
                    assert idx_raw is not None
                    idx_torch = idx_raw.to(device=self._torch_device, dtype=torch.long)
            if idx_np is None and self._use_ovstage and any(self._schemas[k].is_bool for k in values_by_key):
                assert idx_check is not None
                idx_np = idx_check.to(device="cpu", dtype=torch.long).numpy()
        else:
            expected_count = -1

        def _apply_copies() -> None:
            prepared: list[tuple[str, torch.Tensor, np.ndarray | None]] = []
            for key, raw_value in values_by_key.items():
                count = len(self._specs[key].prim_paths) if idx_torch is None else expected_count
                prepared.append((key, *self._coerce_value(key, raw_value, count)))
            for key, tensor, host_bool in prepared:
                dst = self._buffers[key]
                if idx_torch is None:
                    dst.copy_(tensor)
                    if host_bool is not None:
                        self._host_bool_buffers[key][:] = host_bool
                else:
                    dst.index_copy_(0, idx_torch, tensor)
                    if host_bool is not None and idx_np is not None:
                        self._host_bool_buffers[key][idx_np] = host_bool
                self._dirty_keys.add(key)

        if self._is_cuda:
            torch_stream = torch.cuda.current_stream(self._torch_device)
            wp_stream = wp.stream_from_torch(torch_stream)
            with wp.ScopedStream(wp_stream):
                _apply_copies()
                assert self._event is not None
                wp.record_event(self._event)
            self._producer_stream = wp_stream
        else:
            _apply_copies()
        self._initialized_keys.update(values_by_key.keys())

    def mark_dirty(self, keys: Iterable[str] | None = None) -> None:
        """Mark bound keys dirty after direct in-place edits to :attr:`buffers`."""
        if self._closed:
            raise RuntimeError("Cannot mark a closed OVRTXLightWriter dirty.")
        selected = tuple(self._buffers.keys()) if keys is None else tuple(keys)
        for key in selected:
            if key not in self._buffers:
                raise KeyError(f"Unknown OVRTX light binding key: {key!r}.")
        if not selected:
            return
        if self._is_cuda:
            torch_stream = torch.cuda.current_stream(self._torch_device)
            wp_stream = wp.stream_from_torch(torch_stream)
            with wp.ScopedStream(wp_stream):
                for key in selected:
                    if self._schemas[key].is_bool and self._use_ovstage:
                        self._host_bool_buffers[key][:] = (
                            self._buffers[key].detach().to(device="cpu", dtype=torch.bool).numpy()
                        )
                assert self._event is not None
                wp.record_event(self._event)
            self._producer_stream = wp_stream
        else:
            for key in selected:
                if self._schemas[key].is_bool and self._use_ovstage:
                    self._host_bool_buffers[key][:] = self._buffers[key].numpy()
        self._dirty_keys.update(selected)
        self._initialized_keys.update(selected)

    def __call__(self, keys: Iterable[str] | None = None) -> None:
        """Alias for :meth:`mark_dirty`, mirroring :class:`OVRTXVisualMaterialWriter`."""
        self.mark_dirty(keys)

    def publish(self) -> None:
        """Submit dirty persistent light buffers to OVRTX after ordering their producer stream."""
        if self._closed or not self._dirty_keys:
            return
        if self._operations:
            self.drain()
        renderer = self._renderer_ref()
        if renderer is None or not getattr(renderer, "_initialized_scene", False):
            raise RuntimeError("OVRTX renderer is no longer active for light writes.")

        dirty = self._dirty_keys
        operations: list[Any] = []
        keepalive: list[Any] = []
        event_handle = self._event.cuda_event if self._event is not None else None
        if self._is_cuda:
            stream = self._producer_stream or wp.get_stream(self._device)
            stream_handle = stream.cuda_stream or 1
        else:
            stream_handle = 0

        try:
            for key, address, _path_list, attribute_name, schema in self._addresses:
                if key not in dirty:
                    continue
                if renderer._use_ovstage:
                    write_kwargs: dict[str, Any] = {
                        "ordinal": renderer._current_ordinal,
                        "is_array": False,
                    }
                    if schema.is_xform:
                        if self._is_cuda:
                            dl_tensor = _xform_tensor_from_warp(self._xform_warp_views[key])
                            write_kwargs["cuda_event"] = event_handle
                        else:
                            dl_tensor = _xform_tensor_from_numpy(self._buffers[key].numpy())
                        keepalive.append(dl_tensor)
                        write_kwargs["tensors"] = dl_tensor
                        write_kwargs["semantic"] = ovstage.AttributeSemantic.MATRIX
                    elif schema.is_bool:
                        # Author booleans from a synchronized host np.bool_ buffer matching
                        # OVRTXRenderer's omni:resetXformStack writes and avoiding CUDA kDLBool ambiguity.
                        write_kwargs["tensors"] = self._host_bool_buffers[key]
                    else:
                        write_kwargs["tensors"] = self._buffers[key]
                        if event_handle is not None:
                            write_kwargs["cuda_event"] = event_handle
                    operation = renderer.backend.stage.write_attribute(address, attribute_name, **write_kwargs)
                else:
                    if self._is_cuda:
                        operation = address.write_async(
                            self._buffers[key],
                            data_access=DataAccess.ASYNC,
                            cuda_event=event_handle,
                            cuda_stream=stream_handle,
                        )
                    else:
                        operation = address.write_async(
                            self._buffers[key],
                            data_access=DataAccess.ASYNC,
                        )
                operations.append(operation)
        finally:
            self._operations = tuple(operations)
            self._pending_keepalive = tuple(keepalive)
        dirty.clear()

    def drain(self) -> None:
        """Complete every submitted light write before buffers may be mutated or released."""
        operations, self._operations = self._operations, ()
        try:
            errors = []
            for operation in operations:
                try:
                    operation.wait()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError(f"{len(errors)} OVRTX light write(s) failed to complete") from errors[0]
        finally:
            self._pending_keepalive = ()

    def _release_backend_addresses(self, renderer: OVRTXRenderer) -> None:
        backend = getattr(renderer, "backend", None)
        use_ovstage = bool(getattr(renderer, "_use_ovstage", False))
        try:
            for _key, address, path_list, _attribute_name, _schema in self._addresses:
                if use_ovstage:
                    stage = getattr(backend, "stage", None) if backend is not None else None
                    paths = getattr(backend, "paths", None) if backend is not None else None
                    if address is not None and stage is not None:
                        try:
                            stage.release_query(address).wait()
                        except Exception as exc:
                            if "destroyed" not in str(exc).lower():
                                logger.warning("Error releasing OVRTX light query: %s", exc)
                    if path_list is not None and paths is not None:
                        try:
                            paths.destroy_path_list(path_list)
                        except Exception as exc:
                            if "destroyed" not in str(exc).lower():
                                logger.warning("Error destroying OVRTX light path list: %s", exc)
                else:
                    native_renderer = getattr(backend, "renderer", None) if backend is not None else None
                    if address is not None and native_renderer is not None:
                        try:
                            address.unbind()
                        except Exception as exc:
                            if "destroyed" not in str(exc).lower():
                                logger.warning("Error unbinding OVRTX light attribute: %s", exc)
        finally:
            self._addresses.clear()

    def close(self) -> None:
        """Drain pending writes and release every compiled backend address. Safe to call repeatedly."""
        if self._closed:
            return
        try:
            self.drain()
        finally:
            self._closed = True
            renderer = self._renderer_ref()
            if renderer is not None:
                drain_renders = getattr(renderer, "drain_pending_renders", None)
                if callable(drain_renders):
                    for error in drain_renders():
                        logger.warning("Error draining in-flight render before light release: %s", error)
                self._release_backend_addresses(renderer)
                current_ref = getattr(renderer, "_light_writer_ref", None)
                if current_ref is not None and current_ref() is self:
                    renderer._light_writer_ref = None
            self._dirty_keys.clear()
            self._initialized_keys.clear()
            self._buffers.clear()
            self._host_bool_buffers.clear()
            self._xform_warp_views.clear()
            self._pending_keepalive = ()
            self._producer_stream = None
            self._event = None
