# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""One OV scene: a detached OVStage and, once started, the OvPhysX runtime attached to it.

``ovstage`` is a hard dependency of ``isaaclab_ov``; ``ovphysx`` is imported only when physics starts.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import ovstage

from pxr import Sdf, Usd

from isaaclab.sim import BackendCfg
from isaaclab.utils import configclass

from . import ovstage_compat as _ovstage_compat

# Helpers are read through the module so one patch point covers the stage and this backend.
from . import stage as _stage
from .physics.ovphysx_backend_cfg import OvPhysxBackendCfg

if TYPE_CHECKING:
    from isaaclab.scene_data.deformable_discovery import DeformableStageEntry

    from .physics.ovphysx_scene_data import OvPhysxSceneDataBackend

__all__ = ["OvBackend", "OvBackendCfg"]


@configclass
class OvBackendCfg(BackendCfg):
    """Configuration of one OV scene: its stage, its populated domains, and optionally its physics runtime."""

    class_type: type[OvBackend] | str = "{DIR}.backend:OvBackend"
    scene_key: BackendCfg | int | None = None
    """None selects the simulation scene; isolated consumers use their configuration or instance identity."""
    population_domains: int = _ovstage_compat.rendering_domain()
    """Native USD domains to populate, independent of the physics population API."""
    populate_physics: bool = False
    """Include physics data for an OvPhysX runtime started later with :meth:`OvBackend.start_physics`."""
    defer_render_copies: bool = False
    """Populate physics originals first, completing render copies only after native physics bindings exist."""
    physics: OvPhysxBackendCfg | None = None
    """OvPhysX runtime started with the stage; ``None`` creates a stage only."""


class OvBackend:
    """One OV scene: a detached stage, its paths, and the OvPhysX runtime attached to it, if any.

    Renderers borrow the stage through :attr:`resources`. A backend whose physics never starts is a
    render-only scene. Each physics runtime needs its own backend and serialized native calls.
    """

    def __init__(self, cfg: OvBackendCfg):
        """Create the stage, and the OvPhysX runtime when the configuration declares one.

        Args:
            cfg: Scene identity, USD domains to populate, and optional physics runtime settings.
        """
        self.cfg = cfg
        self.clone_copies: list[tuple[str, list[str]]] = []
        self.clone_env_paths: list[str] = []
        self.population_env_paths: list[str] = []
        self.clone_positions: np.ndarray | None = None
        self._deferred_render_copies: list[tuple[str, list[str]]] | None = None
        self._render_copy_error: Exception | None = None
        self.resources = contextlib.ExitStack()
        """Release borrowers before paths and stage, in reverse registration order."""
        self.physx: Any = None
        """Native OvPhysX runtime, or ``None`` before :meth:`start_physics` and after :meth:`close_physics`."""
        self.device: str | None = None
        self.attached = False
        """Whether the runtime holds the stage; set once an attach is submitted, even if it then fails."""
        self.rigid_body_view: Any = None
        self.scene_data: OvPhysxSceneDataBackend | None = None
        """Publication of this stage's poses and geometry; :meth:`step` and :meth:`forward` mark it stale."""
        self.kinematics_dirty = False
        self.is_ready = False
        self.gravity: dict[str, tuple[float, float, float]] = {}
        """Last successfully applied gravity [m/s^2], keyed by physics scene path."""
        self._gravity_retry: set[str] = set()
        """Physics scenes whose last gravity update failed and may be partially applied."""
        self.reset()
        if cfg.physics is not None:
            try:
                self.start_physics(cfg.physics)
            except Exception:
                self._release_stage()
                raise

    # ------------------------------------------------------------------
    # Stage
    # ------------------------------------------------------------------

    @property
    def render_copies_pending(self) -> bool:
        """Whether population reserved a render-copy commit that consumers have not completed."""
        return self._deferred_render_copies is not None

    def populate(self, usda: str) -> None:
        """Import the exported prototypes and apply the clone context's prepared operations.

        Population commits ordinal 1. With early physics attachment, ordinal 2 is reserved for
        deferred render copies after native physics cloning and binding acquisition. Otherwise,
        consumers may author render products and poses starting at ordinal 2.

        Args:
            usda: USD scene containing the routed prototypes and their materials.
        """
        if self.ordinal:
            return

        if self.cfg.defer_render_copies:
            self._populate_originals(usda)
            return

        # Ordinal 0 is the empty state; population and cloning form the first committed write.
        _stage.populate_stage(
            self.stage, usda, ordinal=1, domains=self.cfg.population_domains, physics=self._populates_physics
        )
        _stage.ovstage_replicate(
            self.stage, self.paths, self.clone_copies, self.clone_env_paths, self.clone_positions, ordinal=1
        )
        self.ordinal = 1
        self.commit()

    def complete_render_copies(self) -> None:
        """Seal render copies at ordinal 2 after physics cloning and binding acquisition.

        This ordinal is rendering-only and must never be passed to OVPhysX's stage-update API.
        Repeated calls after success do nothing. A failure requires a stage reset because native
        copies may already have been applied; population then rebuilds the pending copies.
        """
        if self._deferred_render_copies is None:
            return
        if self._render_copy_error is not None:
            raise RuntimeError(
                "Render-copy preparation failed; reset the stage before retrying."
            ) from self._render_copy_error
        try:
            if self.ordinal != 2:
                raise RuntimeError(f"Expected reserved render-copy ordinal 2; found {self.ordinal}.")
            _stage._apply_ovstage_copies(
                self.stage,
                self.paths,
                self._deferred_render_copies,
                self.clone_env_paths,
                self.clone_positions,
                ordinal=2,
            )
            self.commit()
        except Exception as exc:
            self._render_copy_error = exc
            raise
        self._deferred_render_copies = None

    @contextlib.contextmanager
    def query(self, prim_paths: Sequence[str]) -> Iterator[ovstage.Query]:
        """Retain a query and its path list together until the caller leaves the context.

        Args:
            prim_paths: Prim paths in the query's binding order.

        Yields:
            The query, released before its caller-owned path list.
        """
        paths = self.paths.create_path_list_from_strings(prim_paths)
        try:
            with self.stage.query_from_path_list(paths) as query:
                yield query
        finally:
            self.paths.destroy_path_list(paths)

    def commit(self) -> int:
        """Seal pending writes and return their ordinal; all consumers share the next write ordinal."""
        ordinal = self.ordinal
        self.stage.advance_write_floor(ordinal=ordinal).wait()
        self.ordinal += 1
        return ordinal

    def reset(self) -> None:
        """Recreate the native stage after all consumers detach, retaining the prepared clone operations.

        Raises:
            RuntimeError: If the physics runtime still holds the stage.
        """
        if self.attached:
            raise RuntimeError("Detach the OVPhysX runtime before resetting its stage.")
        self._release_stage()
        self.ordinal = self.next_camera_id = 0
        with contextlib.ExitStack() as resources:
            self.stage = resources.enter_context(_stage.create_ovstage("isaaclab.scene"))
            self.paths = resources.enter_context(_stage.ovstage.PathDictionary(self.stage))
            self.resources = resources.pop_all()

    # ------------------------------------------------------------------
    # Physics
    # ------------------------------------------------------------------

    def start_physics(self, cfg: OvPhysxBackendCfg) -> None:
        """Construct the OvPhysX runtime for this stage without attaching it.

        Args:
            cfg: Native runtime configuration.

        Raises:
            RuntimeError: If this backend already has a physics runtime.
        """
        if self.physx is not None:
            raise RuntimeError("This OV backend already has an OVPhysX runtime.")
        from .physics import ovphysx_backend as runtime  # noqa: PLC0415
        from .physics.ovphysx_scene_data import OvPhysxSceneDataBackend  # noqa: PLC0415

        self.physx = runtime.create_physx(cfg)
        self.device = cfg.device
        if self.scene_data is None:
            self.scene_data = OvPhysxSceneDataBackend()

    def load(
        self,
        stage_usda: str,
        *,
        deformable_entries: Sequence[DeformableStageEntry] | None = None,
        disable_compiled_stage_cache: bool = False,
    ) -> None:
        """Populate the stage and attach physics to it, replacing a previously attached scene.

        Args:
            stage_usda: Exported USD scene to populate before physics attaches.
            deformable_entries: Declared deformables for scene-data publication, captured before
                native import. ``None`` leaves scene geometry uninitialized.
            disable_compiled_stage_cache: Bypass the compiled-stage cache for this attachment.

        Raises:
            RuntimeError: If the physics runtime was never started or has closed.
        """
        if self.physx is None:
            raise RuntimeError("The OVPhysX runtime of this backend was not started or has closed.")
        from .physics import ovphysx_backend as runtime  # noqa: PLC0415

        runtime.ensure_physx_schemas_registered()
        self.is_ready = False
        self.kinematics_dirty = False
        # Cached gravity describes the outgoing stage, even if replacing it fails.
        self.gravity.clear()
        self.scene_data._clear()
        if self.attached:
            self._release_bindings()
            self.physx.wait_task(self.physx.detach_ovstage())
            self.attached = False
            self.reset()
        try:
            self.populate(stage_usda)
            with runtime._compiled_stage_cache_for_attach(disable_compiled_stage_cache):
                operation = self.physx.attach_ovstage(self.stage, read_ordinal=self.ordinal - 1)
                # Accepted attach failures can retain native ownership. Keep the stage for cleanup.
                self.attached = True
            self.physx.wait_task(operation)
        except Exception:
            if not self.attached and self.cfg.physics is not None:
                # No renderer borrows a stage this backend's own physics configuration created.
                self.reset()
            raise
        self.kinematics_dirty = True
        self.scene_data._defer_setup(self, self.device, deformable_entries)

    def warmup(self) -> None:
        """Initialize the attached stage after native cloning, before reading scene data."""
        if self.physx is None or not self.attached:
            raise RuntimeError("The OVPhysX backend has no attached stage.")
        # Pinned runtimes need explicit warmup before metadata and binding access, including on CPU.
        # Newer runtimes finish construction and DirectGPU upload in the attach and clone tasks.
        if hasattr(self.physx, "warmup"):
            self.physx.warmup()
        self.is_ready = True

    def step(self, dt: float) -> None:
        """Advance the attached stage synchronously by ``dt`` [s] and mark its publication stale."""
        if self.physx is None:
            raise RuntimeError("The OVPhysX runtime of this backend was not started or has closed.")
        self.physx.step_sync(dt=dt)
        self.is_ready = True
        self.kinematics_dirty = True
        self.forward()

    def forward(self) -> None:
        """Evaluate pending kinematics and mark the scene-data publication stale."""
        self.update_kinematics()
        self.scene_data.invalidate()

    def update_kinematics(self) -> None:
        """Evaluate dirty articulation kinematics without publishing or rendering."""
        if self.kinematics_dirty and self.is_ready:
            self.physx.update_articulations_kinematic()
            self.kinematics_dirty = False

    def set_gravity(
        self,
        gravity: tuple[float, float, float],
        *,
        physics_prim_path: str,
    ) -> None:
        """Apply a world-frame gravity vector [m/s^2] through a sealed OVStage control edit.

        A vector already applied to the scene on this stage creates no control update.

        Args:
            gravity: Three finite world-frame acceleration components [m/s^2].
            physics_prim_path: Path of a physics scene in the attached stage.

        Raises:
            RuntimeError: If physics has no attached stage.
            ValueError: If gravity does not contain three finite values, or the path holds no physics scene.
        """
        if self.physx is None or not self.attached:
            raise RuntimeError("The OVPhysX backend has no attached stage.")
        gravity_array = np.asarray(gravity, dtype=np.float32)
        if gravity_array.shape != (3,) or not np.all(np.isfinite(gravity_array)):
            raise ValueError("Gravity must contain three finite values.")
        gravity_value = tuple(float(component) for component in gravity_array)
        # Reset events may resample the same vector. Skip it unless the last update of this scene failed.
        if physics_prim_path not in self._gravity_retry and self.gravity.get(physics_prim_path) == gravity_value:
            return
        magnitude = float(np.linalg.norm(gravity_array))
        if math.isclose(magnitude, 0.0):
            direction = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
        else:
            direction = (gravity_array / magnitude).reshape(1, 3)
        # Consume only this edit, excluding pending rendering/output writes.
        self.commit()
        ordinal = self.ordinal
        with self.query([physics_prim_path]) as query:
            # OVStage creates the attributes on any path, so reject one without a physics scene before writing.
            if self.paths.intern_token("physics:gravityMagnitude") not in query.result().attributes:
                raise ValueError(f"The attached stage has no physics scene at '{physics_prim_path}'.")
            # A failed native update may apply partially, so the next request must run even if it repeats
            # the cache.
            self._gravity_retry.add(physics_prim_path)
            self.stage.write_attribute(query, "physics:gravityDirection", ordinal, direction, is_array=False).wait()
            self.stage.write_attribute(
                query, "physics:gravityMagnitude", ordinal, np.array([magnitude], dtype=np.float32), is_array=False
            ).wait()
            self.commit()
            self.physx.wait_task(self.physx.update_from_ovstage(ordinal, ordinal))
        # Publish only successful completion.
        self.gravity[physics_prim_path] = gravity_value
        self._gravity_retry.discard(physics_prim_path)

    def close_physics(self) -> None:
        """Release bindings and the OvPhysX runtime in native teardown order, keeping the stage for its borrowers."""
        self.is_ready = False
        if self.scene_data is not None:
            self.scene_data._clear()
        physx = self.physx
        if physx is None:
            self.attached = False
            self.gravity.clear()
            return

        # Destroy errors may retain native ownership and require another close.
        released = False
        try:
            try:
                self._release_bindings()
            finally:
                try:
                    physx.wait_task(physx.detach_ovstage())
                finally:
                    try:
                        physx.destroy()
                    except Exception:
                        # Keep the runtime and its stage if native teardown did not reach its terminal state.
                        try:
                            physx.handle
                        except RuntimeError:
                            released = True
                        except Exception:
                            released = False
                        raise
                    else:
                        released = True
        finally:
            if released:
                self.physx = None
                self.attached = False
                self.kinematics_dirty = False
                self.gravity.clear()

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release the physics runtime, then the borrowers, the path dictionary and the stage."""
        # A failed native teardown raises here and keeps the stage for the retry.
        self.close_physics()
        self._release_stage()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def _populates_physics(self) -> bool:
        return self.cfg.populate_physics or self.cfg.physics is not None

    def _release_bindings(self) -> None:
        """Destroy every native binding acquired from the physics runtime."""
        from .sim.views.ovphysx_view import OvPhysxView  # noqa: PLC0415

        if self.rigid_body_view is not None:
            self.rigid_body_view.destroy()
            self.rigid_body_view = None
        OvPhysxView._close_all_for(self.physx)

    def _release_stage(self) -> None:
        """Release borrowers, then the path dictionary and stage."""
        self._deferred_render_copies = None
        self._render_copy_error = None
        self.resources.close()
        self.stage = self.paths = None

    def _populate_originals(self, usda: str) -> None:
        """Populate complete physics originals and retain the remaining render copies."""
        layer = Sdf.Layer.CreateAnonymous()
        if not layer.ImportFromString(usda):
            raise ValueError("Cannot parse the original-world export for early physics attachment.")
        original_stage = Usd.Stage.Open(layer)
        _stage._author_render_settings(original_stage)
        for path in self.clone_env_paths:
            prim = original_stage.GetPrimAtPath(path)
            if not prim or prim.GetAllChildren() or prim.GetAppliedSchemas() or prim.HasAuthoredMetadata("apiSchemas"):
                continue
            if any(prop.GetName().startswith(("physics:", "physx")) for prop in prim.GetAuthoredProperties()):
                continue
            original_stage.RemovePrim(path)
        # Serialization may materialize additional assets in original-bearing worlds. Retain
        # only missing destinations, including render-only descendants of complete originals.
        copies = [
            (source, [target for target in targets if target != source and not original_stage.GetPrimAtPath(target)])
            for source, targets in self.clone_copies
        ]
        for source, targets in copies:
            if targets and not original_stage.GetPrimAtPath(source):
                raise ValueError(f"The original-world export omitted render clone source {source!r}.")
        _stage.populate_stage(
            self.stage,
            layer.ExportToString(),
            ordinal=1,
            domains=self.cfg.population_domains,
            physics=self._populates_physics,
        )
        if any(targets for _, targets in copies):
            self.stage.compute_hierarchy(
                input_ordinal=1, output_ordinal=1, model=_stage.ovstage.HierarchyComputationModel.CPU_INCREMENTAL
            )
        self.ordinal = 1
        self.commit()
        self._deferred_render_copies = copies
