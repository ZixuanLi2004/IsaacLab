# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing the core framework."""

import glob
import importlib.metadata
import importlib.util
import json
import os
import sys
import warnings


def _deprioritize_prebundle_paths():
    """Move Isaac Sim ``pip_prebundle`` and known conflicting extension directories to the end of ``sys.path``.

    Isaac Sim's ``setup_python_env.sh`` injects ``pip_prebundle`` directories
    onto ``PYTHONPATH``.  These contain older copies of packages like torch,
    warp, and nvidia-cudnn that shadow the versions installed by Isaac Lab,
    causing CUDA runtime errors.

    Additionally, certain Isaac Sim kit extensions (such as ``omni.warp.core``)
    bundle their own copies of Python packages that conflict with pip-installed
    versions.  When loaded by the extension system these paths can appear on
    ``sys.path`` before ``site-packages``, leading to version mismatches.

    Rather than removing these paths entirely (which would break packages like
    ``sympy`` that only exist in the prebundle), this function moves them to
    the **end** of ``sys.path`` so that pip-installed packages in
    ``site-packages`` take priority.

    The ``PYTHONPATH`` environment variable is also rewritten so that child
    processes inherit the corrected ordering.
    """

    # Extension directory fragments that are known to ship Python packages
    # which conflict with Isaac Lab's pip-installed versions.
    conflicting_fragments = (
        "pip_prebundle",
        "omni.warp.core",
        "omni.isaac.ml_archive",
        "omni.isaac.core_archive",
        "omni.kit.pip_archive",
        "isaacsim.pip.newton",
    )

    def should_demote(path: str) -> bool:
        normalized = path.replace("\\", "/").lower()
        return any(fragment in normalized for fragment in conflicting_fragments)

    def demote(paths: list[str]) -> tuple[list[str], list[str]]:
        """Split paths into the ones to keep in place and the ones to move to the end."""
        return [p for p in paths if not should_demote(p)], [p for p in paths if should_demote(p)]

    clean, demoted = demote(sys.path)
    if not demoted:
        return

    # Rebuild sys.path: originals first, then demoted at the very end.
    sys.path[:] = clean + demoted

    # Rewrite PYTHONPATH with the same ordering for subprocesses.
    if "PYTHONPATH" in os.environ:
        env_clean, env_demoted = demote(os.environ["PYTHONPATH"].split(os.pathsep))
        os.environ["PYTHONPATH"] = os.pathsep.join(env_clean + env_demoted)


_USD_SCHEMA_SUBDIRS = ("", "plugins", "resources", "schemas", "usd")
_BUNDLED_SCHEMA_PATH_MARKERS = (
    "/omni.usd.schema.newton",
    "/omni.usd.schema.mujoco",
    "/isaacsim.pip.newton/pip_prebundle",
)


def _norm_schema_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _is_bundled_schema_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lower()
    return any(marker in normalized for marker in _BUNDLED_SCHEMA_PATH_MARKERS)


def _spec_package_roots(package_name: str) -> list[str]:
    """Return filesystem root directories for *package_name* without importing it."""
    try:
        spec = importlib.util.find_spec(package_name)
    except (ImportError, ValueError):
        return []
    if spec is None:
        return []
    roots: list[str] = []
    if spec.origin is not None:
        roots.append(os.path.dirname(os.path.abspath(spec.origin)))
    if spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            if loc:
                abs_loc = os.path.abspath(str(loc))
                if abs_loc not in roots:
                    roots.append(abs_loc)
    return roots


def _find_pluginfo_dir(root_dir: str, *, max_depth: int = 3) -> str | None:
    """Locate the directory containing ``plugInfo.json`` under *root_dir*."""
    if not root_dir or not os.path.isdir(root_dir):
        return None
    for subdir in _USD_SCHEMA_SUBDIRS:
        candidate = os.path.join(root_dir, subdir) if subdir else root_dir
        if os.path.isfile(os.path.join(candidate, "plugInfo.json")):
            return os.path.abspath(candidate)

    # Shallow depth-limited DFS fallback for versioned or nested schema layouts (e.g. newton-usd-schemas 0.9+
    # or omni.usd.schema.mujoco 2.0+ extension trees).
    root_abs = os.path.abspath(root_dir)
    base_depth = root_abs.rstrip(os.sep).count(os.sep)
    for current, dirnames, filenames in os.walk(root_abs):
        depth = current.rstrip(os.sep).count(os.sep) - base_depth
        if "plugInfo.json" in filenames:
            return current
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = sorted(d for d in dirnames if not d.startswith((".", "__pycache__")))
    return None


def _load_pluginfo_json(filepath: str) -> dict | None:
    """Parse an OpenUSD ``plugInfo.json`` file (tolerating ``#`` comment lines)."""
    try:
        with open(filepath, encoding="utf-8") as handle:
            raw_lines = handle.readlines()
    except OSError:
        return None
    cleaned = "".join(line for line in raw_lines if not line.lstrip().startswith("#"))
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _collect_pluginfo_plugin_names(pluginfo_dir: str) -> tuple[str, ...]:
    """Collect declared OpenUSD plugin names from ``plugInfo.json`` and its ``Includes``."""
    names: list[str] = []
    seen_names: set[str] = set()
    visited_files: set[str] = set()

    def _visit(filepath: str) -> None:
        norm_file = _norm_schema_path(filepath)
        if norm_file in visited_files or not os.path.isfile(filepath):
            return
        visited_files.add(norm_file)
        data = _load_pluginfo_json(filepath)
        if not data:
            return
        plugins = data.get("Plugins")
        if isinstance(plugins, list):
            for entry in plugins:
                if isinstance(entry, dict):
                    name = entry.get("Name")
                    if isinstance(name, str) and name and name not in seen_names:
                        seen_names.add(name)
                        names.append(name)
        includes = data.get("Includes")
        if isinstance(includes, list):
            base_dir = os.path.dirname(filepath)
            for pattern in includes:
                if not isinstance(pattern, str) or not pattern:
                    continue
                matched = sorted(glob.glob(os.path.join(base_dir, pattern)))
                for match in matched:
                    if os.path.isdir(match):
                        nested = os.path.join(match, "plugInfo.json")
                        if os.path.isfile(nested):
                            _visit(nested)
                    elif os.path.isfile(match):
                        _visit(match)

    _visit(os.path.join(pluginfo_dir, "plugInfo.json"))
    return tuple(names)


def _isaac_sim_roots() -> list[str]:
    """Return candidate Isaac Sim root directories without importing ``isaacsim``."""
    roots: list[str] = []
    seen: set[str] = set()
    isaac_path = os.environ.get("ISAAC_PATH")
    if isaac_path and os.path.isdir(isaac_path):
        norm = _norm_schema_path(isaac_path)
        seen.add(norm)
        roots.append(os.path.abspath(isaac_path))
    for pkg_root in _spec_package_roots("isaacsim"):
        if os.path.isdir(pkg_root):
            norm = _norm_schema_path(pkg_root)
            if norm not in seen:
                seen.add(norm)
                roots.append(pkg_root)
    return roots


def _find_isaac_sim_ext_pluginfo_dir(ext_name: str) -> str | None:
    """Find ``plugInfo.json`` inside an Isaac Sim extension (versioned or unversioned)."""
    prefix = f"{ext_name}-"
    for root in _isaac_sim_roots():
        for ext_container in ("exts", "extscache", "extsPhysics"):
            container_dir = os.path.join(root, ext_container)
            if not os.path.isdir(container_dir):
                continue
            candidates: list[str] = []
            exact = os.path.join(container_dir, ext_name)
            if os.path.isdir(exact):
                candidates.append(exact)
            try:
                versioned = sorted(
                    (
                        os.path.join(container_dir, entry)
                        for entry in os.listdir(container_dir)
                        if entry.startswith(prefix) and os.path.isdir(os.path.join(container_dir, entry))
                    ),
                    reverse=True,
                )
            except OSError:
                versioned = []
            candidates.extend(versioned)
            for candidate in candidates:
                found = _find_pluginfo_dir(candidate)
                if found is not None:
                    return found
    return None


def _register_plugins_in_loaded_pxr(plugin_dir: str, plugin_names: tuple[str, ...]) -> bool:
    """Register *plugin_dir* with ``pxr.Plug.Registry`` when ``pxr`` is already imported.

    Never imports ``pxr`` when it is not already in ``sys.modules``. Skips registration
    when every plugin declared by *plugin_dir* is already registered (e.g. loaded by Kit's
    ``omni.usd.schema.mujoco`` 2.0 extension), preventing duplicate-plugin errors, and warns
    if registration fails so missing schemas never disappear silently.
    """
    if "pxr" not in sys.modules:
        return True
    try:
        from pxr import Plug
    except Exception as exc:
        warnings.warn(
            f"pxr is already loaded in sys.modules, but pxr.Plug could not be imported while "
            f"registering USD schema plugin directory '{plugin_dir}': {exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        return False

    registry = Plug.Registry()
    if plugin_names:
        missing = [name for name in plugin_names if registry.GetPluginWithName(name) is None]
        if not missing:
            return True
    else:
        missing = []

    try:
        registry.RegisterPlugins([plugin_dir])
    except Exception as exc:
        warnings.warn(
            f"Failed to register OpenUSD schema plugin directory '{plugin_dir}' "
            f"(plugins={plugin_names or ('<unknown>',)}): {exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        return False

    if plugin_names:
        still_missing = [name for name in plugin_names if registry.GetPluginWithName(name) is None]
        if still_missing:
            warnings.warn(
                f"OpenUSD schema plugins {still_missing} from '{plugin_dir}' remain unregistered after "
                "Plug.Registry().RegisterPlugins(). Ensure `import isaaclab` runs before OpenUSD builds "
                "its schema registry or add the plugin directory to PXR_PLUGINPATH_NAME before launch.",
                RuntimeWarning,
                stacklevel=3,
            )
            return False
    return True


def _expose_usd_schema_dir(plugin_dir: str, *, prepend: bool = False, is_bundled: bool = False) -> bool:
    """Expose *plugin_dir* on ``PXR_PLUGINPATH_NAME`` and register it if ``pxr`` is already loaded."""
    if not plugin_dir or not os.path.isfile(os.path.join(plugin_dir, "plugInfo.json")):
        return False
    plugin_dir = os.path.abspath(plugin_dir)
    norm_target = _norm_schema_path(plugin_dir)
    plugin_names = _collect_pluginfo_plugin_names(plugin_dir)
    plugin_name_set = set(plugin_names)

    raw_entries = [entry for entry in os.environ.get("PXR_PLUGINPATH_NAME", "").split(os.pathsep) if entry]
    deduped_entries: list[str] = []
    seen_norm: set[str] = set()
    superseded_by: str | None = None
    target_already_present = False

    for entry in raw_entries:
        norm_entry = _norm_schema_path(entry)
        if norm_entry in seen_norm:
            continue
        if norm_entry == norm_target:
            target_already_present = True
            seen_norm.add(norm_entry)
            if not prepend:
                deduped_entries.append(entry)
            continue

        if plugin_name_set and os.path.isfile(os.path.join(entry, "plugInfo.json")):
            existing_names = set(_collect_pluginfo_plugin_names(entry))
            if existing_names & plugin_name_set:
                if not is_bundled and _is_bundled_schema_path(entry):
                    # Pip-installed schema supersedes Isaac Sim's bundled copy; drop the shadowed
                    # entry so OpenUSD does not hit a duplicate plugin registration error.
                    continue
                if plugin_name_set.issubset(existing_names) and superseded_by is None:
                    superseded_by = entry

        seen_norm.add(norm_entry)
        deduped_entries.append(entry)

    active_dir = superseded_by if superseded_by is not None else plugin_dir
    if superseded_by is None:
        if prepend:
            deduped_entries.insert(0, plugin_dir)
        elif not target_already_present:
            deduped_entries.append(plugin_dir)

    os.environ["PXR_PLUGINPATH_NAME"] = os.pathsep.join(deduped_entries)
    return _register_plugins_in_loaded_pxr(active_dir, plugin_names)


def _expose_mujoco_usd_schemas() -> bool:
    """Put the MuJoCo USD schemas on OpenUSD's plugin search path (and register if ``pxr`` is loaded).

    Supports both ``mujoco-usd-converter`` (pip package and Isaac Sim prebundle) and
    ``omni.usd.schema.mujoco`` (1.x and 2.0+) across Kit-less and Kit-present import orders.
    Deduplicates overlapping ``mjcPhysics`` plugin paths and avoids re-registering when Kit has
    already loaded ``omni.usd.schema.mujoco``.
    """
    for pkg_root in _spec_package_roots("mujoco_usd_converter"):
        plugins = _find_pluginfo_dir(pkg_root)
        if plugins is not None:
            return _expose_usd_schema_dir(plugins, prepend=False, is_bundled=False)

    # Source / pip Isaac Sim exposes the converter prebundle or omni.usd.schema.mujoco (1.x / 2.0+).
    for root in _isaac_sim_roots():
        prebundle = os.path.join(
            root,
            "exts",
            "isaacsim.pip.newton",
            "pip_prebundle",
            "mujoco_usd_converter",
        )
        plugins = _find_pluginfo_dir(prebundle)
        if plugins is not None:
            return _expose_usd_schema_dir(plugins, prepend=False, is_bundled=True)

    ext_plugins = _find_isaac_sim_ext_pluginfo_dir("omni.usd.schema.mujoco")
    if ext_plugins is not None:
        return _expose_usd_schema_dir(ext_plugins, prepend=False, is_bundled=True)

    return False


def _expose_newton_usd_schemas() -> bool:
    """Put Newton's codeless USD schemas on OpenUSD's plugin search path (and register if ``pxr`` is loaded).

    Supports ``newton-usd-schemas`` 0.6 and 0.9+ (root, nested ``plugins/`` / ``resources/`` /
    ``schemas/`` / ``usd/``, and namespace package layouts) without eagerly importing
    ``newton_usd_schemas`` or ``pxr``. Falls back to Isaac Sim's bundled
    ``omni.usd.schema.newton`` when the pip package is absent.
    """
    # TODO: Replace this wheel-layout probe with the host-safe discovery from
    # https://github.com/newton-physics/newton-usd-schemas/issues/90.
    for pkg_root in _spec_package_roots("newton_usd_schemas"):
        plugins = _find_pluginfo_dir(pkg_root)
        if plugins is not None:
            # Prefer the project requirement over older copies bundled by Isaac Sim.
            return _expose_usd_schema_dir(plugins, prepend=True, is_bundled=False)

    ext_plugins = _find_isaac_sim_ext_pluginfo_dir("omni.usd.schema.newton")
    if ext_plugins is not None:
        return _expose_usd_schema_dir(ext_plugins, prepend=False, is_bundled=True)

    return False


def ensure_usd_schemas_registered() -> dict[str, bool]:
    """Ensure both MuJoCo and Newton USD schema plugins are exposed and registered.

    Safe to call in both Kit-less (before ``pxr`` is imported) and Kit-present (after
    ``AppLauncher`` / ``SimulationApp`` loads ``pxr``) processes.
    """
    return {
        "mujoco": _expose_mujoco_usd_schemas(),
        "newton": _expose_newton_usd_schemas(),
    }


_deprioritize_prebundle_paths()
ensure_usd_schemas_registered()


try:
    __version__ = importlib.metadata.version("isaaclab")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"


# TODO(myurasov-nv): bootstrap_kernel() is ported from the internal GitLab wheel builder
# for backwards compatibility. It is not called currently, but may be needed if Isaac Sim
# requires explicit kernel bootstrapping before use. Remove once confirmed unnecessary.
def bootstrap_kernel():
    """Import Isaac Sim so it can initialize its kernel when available."""
    isaaclab_path = os.path.dirname(os.path.abspath(os.path.realpath(__file__)))
    if importlib.util.find_spec("isaacsim") is not None:
        import isaacsim  # noqa: F401

        if importlib.util.find_spec("carb") is not None:
            import carb

            carb.log_info(f"Isaac Lab path: {isaaclab_path}")


def main():
    """Run the ``isaaclab`` command through its compatibility dispatcher."""
    from .__main__ import main as _main

    sys.exit(_main())
