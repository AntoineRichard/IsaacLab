# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Process-wide setup and construction of the native OvPhysX runtime used by :class:`~isaaclab_ov.backend.OvBackend`."""

from __future__ import annotations

import importlib.util
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager

from ..ovstage_compat import require_legacy_ovstage_for_ovphysx

require_legacy_ovstage_for_ovphysx()

import ovphysx
import ovstage
from ovphysx.types import CompiledStageCacheMode, GlobalConfigKey

from pxr import Plug

from isaaclab_ov.backend import OvBackend, OvBackendCfg

from .ovphysx_backend_cfg import DEFAULT_COOKED_COLLIDER_CACHE_DIR, OvPhysxBackendCfg
from .schemas import physx_schema_paths

__all__ = ["OvPhysxBackend", "create_physx"]

_physx_schemas_registered = False


@contextmanager
def _compiled_stage_cache_for_attach(disable: bool) -> Iterator[None]:
    """Scope the runtime's process-wide cache mode to attach submission."""
    if not disable:
        yield
        return
    # OvPhysX captures the cache mode at submission during the synchronous simulation reset.
    key = GlobalConfigKey.COMPILED_STAGE_CACHE
    previous = CompiledStageCacheMode(ovphysx.get_global_config(key))
    ovphysx.set_global_config(key, CompiledStageCacheMode.DISABLED)
    try:
        yield
    finally:
        ovphysx.set_global_config(key, previous)


def create_physx(cfg: OvPhysxBackendCfg) -> ovphysx.PhysX:
    """Construct one native OvPhysX runtime without attaching a stage; process settings are shared.

    Args:
        cfg: Native runtime configuration.
    """
    ovphysx.bootstrap()
    # Process-wide and frozen once a native instance exists; the SDK then rejects any write, even an equal one.
    requested = cfg.ovd_recording_capable
    if requested is not None and requested != ovphysx.get_global_config(GlobalConfigKey.OVD_RECORDING_CAPABLE):
        ovphysx.set_global_config(GlobalConfigKey.OVD_RECORDING_CAPABLE, requested)
    is_gpu = cfg.device.startswith("cuda:")
    cache_dir = cfg.cooked_collider_cache_dir
    if cache_dir == DEFAULT_COOKED_COLLIDER_CACHE_DIR:
        cache_dir = _prepare_default_cache_dir(cache_dir)
    # Startup settings cannot go through PhysXConfig: reapplying them fails while any
    # stage is attached, even when their values have not changed.
    _apply_startup_config("NUM_THREADS", 8)
    if cache_dir is not None:
        _apply_startup_config("COOKED_COLLIDER_CACHE_DIRECTORY", cache_dir)
    # These Carbonite settings are process-wide, so CPU and CUDA backends share them;
    # each stage still selects its own CPU or GPU dynamics.
    carbonite_overrides = {
        "/physics/physxDispatcher": True,
        "/physics/updateToUsd": False,
        "/physics/updateVelocitiesToUsd": False,
        "/physics/updateParticlesToUsd": False,
        "/physics/suppressReadback": True,
        "/physics/suppressFabricUpdate": True,
        "/ovphysx/clone/useEnvIds": cfg.use_environment_ids,
    }
    # CPU scenes select CPU dynamics through their scene attributes (see _set_scene_dynamics_device).
    # OVPhysX's process-wide CPU-only mode is irreversible and would block later CUDA scenes.
    return ovphysx.PhysX(
        config=ovphysx.PhysXConfig(carbonite_overrides=carbonite_overrides),
        active_cuda_gpus=cfg.device.removeprefix("cuda:") if is_gpu else None,
    )


def OvPhysxBackend(cfg: OvPhysxBackendCfg, *, scene: OvBackend | None = None) -> OvBackend:  # noqa: N802
    """Deprecated constructor: physics is part of :class:`~isaaclab_ov.backend.OvBackend`.

    Args:
        cfg: Native runtime configuration.
        scene: Backend whose stage physics attaches to, or ``None`` to create one.
    """
    if scene is None:
        return OvBackend(OvBackendCfg(physics=cfg))
    scene.start_physics(cfg)
    return scene


def _apply_startup_config(name: str, value: int | str) -> None:
    """Apply a startup-only ``ovphysx.GlobalConfigKey`` setting unless an equivalent value is already set."""
    key = getattr(ovphysx.GlobalConfigKey, name)
    current = ovphysx.get_global_config(key)
    if isinstance(value, str) and current is not None:
        if os.path.realpath(str(current)) == os.path.realpath(value):
            return
    elif current == value:
        return
    try:
        ovphysx.set_global_config(key, value)
    except RuntimeError as exc:
        raise RuntimeError(
            f"OvPhysX process setting {name} is already {current!r}; an existing runtime prevents changing it"
            f" to {value!r}. Use the same value for every backend in this process."
        ) from exc


def _prepare_default_cache_dir(cache_dir: str) -> str:
    """Create the default cooked-collider cache directory and refuse one this user does not own.

    The default sits in the shared temporary directory, so any local user can pre-create the path;
    OVPhysX follows a symlink there and writes through it. A directory the caller configured is
    their own choice and is passed through untouched.

    Args:
        cache_dir: Default cache directory to create or validate.

    Returns:
        The validated directory.

    Raises:
        RuntimeError: If the path exists as a symlink, a non-directory, or another user's directory.
    """
    try:
        os.makedirs(cache_dir, mode=0o700)
        return cache_dir
    except FileExistsError:
        pass
    entry = os.lstat(cache_dir)
    if stat.S_ISLNK(entry.st_mode):
        raise RuntimeError(f"OVPhysX cache directory '{cache_dir}' is a symlink; refusing to write through it.")
    if not stat.S_ISDIR(entry.st_mode):
        raise RuntimeError(f"OVPhysX cache directory '{cache_dir}' exists and is not a directory.")
    if hasattr(os, "getuid") and entry.st_uid != os.getuid():
        raise RuntimeError(f"OVPhysX cache directory '{cache_dir}' is owned by another user; refusing to use it.")
    return cache_dir


def ensure_physx_schemas_registered() -> None:
    """Register process-wide USD schemas before either host or native population."""
    global _physx_schemas_registered
    if _physx_schemas_registered:
        return
    schema_paths = physx_schema_paths()
    ovstage.population.register_usd_schemas([str(path) for path in schema_paths])
    # Locate the required schema package without importing it into the host USD registry.
    ovstage.population.register_usd_schemas(os.path.dirname(importlib.util.find_spec("newton_usd_schemas").origin))
    registry = Plug.Registry()
    registered_names = {plugin.name.casefold() for plugin in registry.GetAllPlugins()}
    # The wheel documents ``<module>/resources`` as its stable layout and its
    # bundled plugin names match those module directory names case-insensitively.
    schema_paths = [str(path) for path in schema_paths if path.parent.name.casefold() not in registered_names]
    if schema_paths:
        registry.RegisterPlugins(schema_paths)
    _physx_schemas_registered = True
