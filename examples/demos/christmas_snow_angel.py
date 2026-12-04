# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Agile One S carving a snow angel in Newton implicit-MPM snow.

This seasonal demo couples an articulated Agile One S humanoid (MuJoCo-Warp)
with an implicit-MPM snow bed via Newton proxy coupling. When Newton adaptive
MPM APIs (GPU particle sleeping and bounded particle working sets) are present,
undisturbed snow sleeps on GPU while retaining its full state and constitutive
history so the carved snow-angel imprint stays permanent. On stock pinned
Newton/Warp, the demo automatically falls back to standard bounded sparse MPM
unless ``--require_adaptive_mpm`` is set.

Press ``R`` or click **Reset Snow Angel** in the Newton viewer sidebar to
restore a pristine snow bed and replay the full choreography live.

.. code-block:: bash

    uv run isaaclab demo christmas-snow-angel --robot_usd /path/to/hands_wuji.usda --visualizer newton_rtx
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import warp as wp

from isaaclab.sim.spawners import SpawnerCfg
from isaaclab.utils import configclass

# Inference-only demo: disable Warp backward codegen before any Newton kernel module imports.
# This also avoids CUDA 13.1 NVRTC LLVM verifier rejections on unused FEM backward kernels.
wp.config.enable_backward = False

logger = logging.getLogger("isaaclab.examples.demos.christmas_snow_angel")

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "christmas_snow_angel"

DEFAULT_ROBOT_CANDIDATES: tuple[Path, ...] = (
    Path.home() / "orn_assets" / "agile_usd_smooth" / "hands_wuji" / "hands_wuji.usda",
    Path.home() / "orn_assets" / "agile_usd_nomerge" / "hands_wuji" / "hands_wuji.usda",
    Path.home() / "orn_assets" / "hands_wuji" / "urdf" / "hands_wuji.urdf",
)

FPS = 60.0
PARTICLES_PER_VOXEL_AXIS = 2.0
DEFAULT_VOXEL_SIZE = 0.032
DEFAULT_SNOW_THICKNESS = 0.15
DEFAULT_BED_HALF_EXTENT = 1.38
DEFAULT_GRAINS_PER_PARTICLE = 8

ROBOT_PATTERN = r"/World/envs/env_.*/Robot"
MPM_GROUND_PATTERN = r"/World/envs/env_.*/MPMGround"
RIGID_ENTRY = "robot"
SNOW_ENTRY = "snow"

# Crisp bright snow color matching the winter palette.
SNOW_COLOR = (0.96, 0.98, 1.00)
# Snow rheology: compressible cohesive snow that carves cleanly and holds crisp imprints.
SNOW_DENSITY = 320.0

# Supine orientation (x, y, z, w): Ry(-pi/2) rotates standing +X (face) -> +Z (up) and +Z (head) -> -X.
SUPINE_ROOT_ROT: tuple[float, float, float, float] = (
    0.0,
    -math.sqrt(0.5),
    0.0,
    math.sqrt(0.5),
)

# Verified joint limits (rad) from Agile One S (hands_wuji.urdf).
AGILE_ONE_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "left_shoulder_pitch_joint": (-3.06, 2.64),
    "right_shoulder_pitch_joint": (-3.06, 2.64),
    "left_shoulder_roll_joint": (-0.43, 2.64),
    "right_shoulder_roll_joint": (-2.64, 0.43),
    "left_shoulder_yaw_joint": (-2.59, 2.59),
    "right_shoulder_yaw_joint": (-2.59, 2.59),
    "left_elbow_joint": (-0.69, 2.52),
    "right_elbow_joint": (-0.69, 2.52),
    "left_hip_pitch_joint": (-2.49, 2.84),
    "right_hip_pitch_joint": (-2.49, 2.84),
    "left_hip_roll_joint": (-0.48, 1.96),
    "right_hip_roll_joint": (-1.96, 0.48),
    "left_hip_yaw_joint": (-2.71, 2.71),
    "right_hip_yaw_joint": (-2.71, 2.71),
    "left_knee_joint": (0.0, 2.31),
    "right_knee_joint": (0.0, 2.31),
    "left_ankle_pitch_joint": (-0.83, 0.48),
    "right_ankle_pitch_joint": (-0.83, 0.48),
    "left_ankle_roll_joint": (-0.22, 0.22),
    "right_ankle_roll_joint": (-0.22, 0.22),
    "waist_yaw_joint": (-2.0, 2.0),
    "waist_roll_joint": (-0.4, 0.4),
    "waist_pitch_joint": (-0.5, 0.8),
    "head_yaw_joint": (-1.2, 1.2),
    "head_pitch_joint": (-0.5, 0.5),
}

# Supine rest pose: elbows extended (+1.50 rad straightens Agile One S forearms flat in snow).
SUPINE_REST_POSE: dict[str, float] = {
    "left_shoulder_pitch_joint": 0.0,
    "right_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.15,
    "right_shoulder_roll_joint": -0.15,
    "left_shoulder_yaw_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.50,
    "right_elbow_joint": 1.50,
    "left_hip_pitch_joint": 0.0,
    "right_hip_pitch_joint": 0.0,
    "left_hip_roll_joint": 0.06,
    "right_hip_roll_joint": -0.06,
    "left_hip_yaw_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.02,
    "right_knee_joint": 0.02,
    "left_ankle_pitch_joint": 0.10,
    "right_ankle_pitch_joint": 0.10,
    "left_ankle_roll_joint": 0.0,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "head_yaw_joint": 0.0,
    "head_pitch_joint": 0.0,
}

CAMERA_EYE = (1.68, -0.38, 2.05)
CAMERA_TARGET = (-0.16, 0.0, 0.08)

_OVERFLOW_RE = re.compile(r"requires\s+(\d+)\s+slots")


def load_logo_meshes(asset_dir: Path = ASSETS_DIR) -> dict[str, dict[str, Any]]:
    """Load watertight 3D logo meshes and visual material metadata."""
    asset_dir = Path(asset_dir)
    meta = json.loads((asset_dir / "logos.json").read_text(encoding="utf-8"))
    with np.load(asset_dir / "logos.npz") as data:
        meshes: dict[str, dict[str, Any]] = {}
        for idx, part in enumerate(meta["parts"]):
            name = part["name"]
            meshes[name] = {
                "vertices": np.asarray(data[f"vertices_{idx}"], dtype=np.float32),
                "faces": np.asarray(data[f"faces_{idx}"], dtype=np.int32),
                "color": tuple(float(c) for c in data[f"color_{idx}"]),
                "roughness": float(part.get("roughness", 0.35)),
                "metallic": float(part.get("metallic", 0.05)),
            }
    return meshes


def spawn_logo_mesh(
    prim_path: str,
    cfg: LogoMeshCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawn a visual-only 3D logo mesh without physics or collision APIs."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    stage = kwargs.get("stage")
    if stage is None:
        from isaaclab.sim.utils.stage import get_current_stage

        stage = get_current_stage()

    meshes = load_logo_meshes(cfg.asset_dir)
    if cfg.part_name not in meshes:
        raise KeyError(f"Unknown logo {cfg.part_name!r}; available: {sorted(meshes)}")
    entry = meshes[cfg.part_name]
    verts = entry["vertices"] * float(cfg.scale)
    faces = entry["faces"]

    xform = UsdGeom.Xform.Define(stage, prim_path)
    if translation is not None:
        xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, translation)))
    if orientation is not None:
        # Isaac Lab 3.0 passes orientations in (x, y, z, w) order; Gf.Quatf takes (w, Vec3f(x, y, z)).
        x, y, z, w = (float(v) for v in orientation)
        xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    if not cfg.visible:
        UsdGeom.Imageable(xform).MakeInvisible()

    mesh_prim = UsdGeom.Mesh.Define(stage, f"{prim_path}/geometry")
    mesh_prim.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in verts]))
    mesh_prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh_prim.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
    mesh_prim.CreateSubdivisionSchemeAttr("none")
    mesh_prim.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*entry["color"])]))

    mat_path = f"{prim_path}/VisualMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*entry["color"]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(entry["roughness"])
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(entry["metallic"])
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh_prim.GetPrim()).Bind(mat)

    return xform.GetPrim()


@configclass
class LogoMeshCfg(SpawnerCfg):
    """Configuration for spawning one visual-only 3D logo mesh on a USD stage."""

    func: Any = spawn_logo_mesh
    part_name: str = "IL3"
    scale: float = 12.0
    asset_dir: Path = ASSETS_DIR
    copy_from_source: bool = False


@dataclass(frozen=True)
class ChoreographyCfg:
    """Timing and amplitude parameters for the snow-angel choreography."""

    settle_s: float = 1.0
    sweep_cycles: int = 3
    sweep_period_s: float = 2.6
    hold_s: float = 2.0
    arm_roll_rest: float = 0.15
    arm_roll_peak: float = 2.45
    hip_roll_rest: float = 0.06
    hip_roll_peak: float = 0.72
    elbow_rest: float = 1.50
    elbow_peak: float = 1.42
    head_yaw_amp: float = 0.12

    @property
    def sweep_duration_s(self) -> float:
        return self.sweep_cycles * self.sweep_period_s

    @property
    def total_duration_s(self) -> float:
        return self.settle_s + self.sweep_duration_s + self.hold_s


@dataclass(frozen=True)
class ChoreographyStatus:
    """Current choreography phase and normalized progress for UI readout."""

    phase: str
    cycle_index: int
    cycle_count: int
    progress: float


def choreography_status(sim_time_s: float, cfg: ChoreographyCfg) -> ChoreographyStatus:
    """Return the active choreography phase for ``sim_time_s``."""
    t = max(0.0, float(sim_time_s))
    if t < cfg.settle_s:
        progress = t / cfg.settle_s if cfg.settle_s > 0.0 else 1.0
        return ChoreographyStatus(phase="settle", cycle_index=0, cycle_count=cfg.sweep_cycles, progress=progress)

    t_sweep = t - cfg.settle_s
    if t_sweep < cfg.sweep_duration_s:
        cycle_idx = min(int(t_sweep // cfg.sweep_period_s) + 1, cfg.sweep_cycles)
        progress = t_sweep / cfg.sweep_duration_s if cfg.sweep_duration_s > 0.0 else 1.0
        return ChoreographyStatus(phase="sweep", cycle_index=cycle_idx, cycle_count=cfg.sweep_cycles, progress=progress)

    t_hold = t_sweep - cfg.sweep_duration_s
    progress = min(1.0, t_hold / cfg.hold_s) if cfg.hold_s > 0.0 else 1.0
    return ChoreographyStatus(
        phase="hold", cycle_index=cfg.sweep_cycles, cycle_count=cfg.sweep_cycles, progress=progress
    )


def snow_angel_joint_targets(sim_time_s: float, cfg: ChoreographyCfg) -> dict[str, float]:
    """Compute C1-smooth symmetric snow-angel joint position targets (rad)."""
    targets = dict(SUPINE_REST_POSE)
    status = choreography_status(sim_time_s, cfg)
    if status.phase != "sweep":
        return targets

    t_sweep = max(0.0, float(sim_time_s) - cfg.settle_s)
    cycle_phase = (t_sweep / cfg.sweep_period_s) % 1.0
    # Raised cosine starts and ends at 0 with zero derivative for C1 transitions.
    u = 0.5 * (1.0 - math.cos(2.0 * math.pi * cycle_phase))

    arm_roll = cfg.arm_roll_rest + (cfg.arm_roll_peak - cfg.arm_roll_rest) * u
    hip_roll = cfg.hip_roll_rest + (cfg.hip_roll_peak - cfg.hip_roll_rest) * u
    elbow = cfg.elbow_rest + (cfg.elbow_peak - cfg.elbow_rest) * u

    targets["left_shoulder_roll_joint"] = arm_roll
    targets["right_shoulder_roll_joint"] = -arm_roll
    targets["left_hip_roll_joint"] = hip_roll
    targets["right_hip_roll_joint"] = -hip_roll
    targets["left_elbow_joint"] = elbow
    targets["right_elbow_joint"] = elbow
    targets["head_yaw_joint"] = cfg.head_yaw_amp * u * math.sin(math.pi * t_sweep / cfg.sweep_period_s)
    return targets


def resolve_robot_asset_path(
    *,
    robot_usd: str | None = None,
    robot_urdf: str | None = None,
    default_candidates: tuple[Path, ...] = DEFAULT_ROBOT_CANDIDATES,
) -> Path:
    """Resolve the Agile One S USD or URDF asset path, raising an actionable error if absent."""
    explicit: list[tuple[str, str]] = []
    if robot_usd:
        explicit.append(("--robot_usd", robot_usd))
    if robot_urdf:
        explicit.append(("--robot_urdf", robot_urdf))

    for flag, raw in explicit:
        candidate = Path(raw).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Agile One S asset passed via {flag} does not exist: {candidate}. "
            "Provide an existing path with --robot_usd / --robot_urdf or set AGILE_ONE_USD."
        )

    for env_key in ("AGILE_ONE_USD", "AGILE_ONE_URDF"):
        raw = os.environ.get(env_key)
        if raw:
            candidate = Path(raw).expanduser().resolve()
            if candidate.is_file():
                return candidate
            raise FileNotFoundError(
                f"Agile One S asset in {env_key} does not exist: {candidate}. "
                "Update the environment variable or pass --robot_usd / --robot_urdf."
            )

    for candidate in default_candidates:
        resolved = candidate.expanduser().resolve()
        if resolved.is_file():
            return resolved

    raise FileNotFoundError(
        "Could not locate the Agile One S robot asset (hands_wuji.usda or hands_wuji.urdf). "
        "Pass --robot_usd /path/to/hands_wuji.usda (or --robot_urdf) or set the AGILE_ONE_USD environment variable."
    )


def probe_adaptive_mpm_support(device: str, *, check_runtime: bool = False) -> tuple[bool, str]:
    """Check whether the active Newton + Warp stack supports adaptive MPM sleeping & working sets.

    Args:
        device: Target simulation device string (e.g. ``"cuda:0"``).
        check_runtime: When ``True``, also verify initialized Warp CUDA conditional-graph and mempool
            support. Leave ``False`` before ``launch_simulation`` to avoid calling ``wp.init()`` early.
    """
    if not str(device).startswith("cuda"):
        return False, "adaptive MPM requires a CUDA device"

    try:
        from newton.solvers import SolverImplicitMPM
    except Exception as exc:  # pragma: no cover - defensive import guard
        return False, f"failed to import Newton adaptive MPM APIs ({exc})"

    missing = [
        attr
        for attr in ("set_particle_sleeping", "set_particle_working_set", "particle_activity")
        if not hasattr(SolverImplicitMPM, attr)
    ]
    if missing:
        return False, f"SolverImplicitMPM is missing {', '.join(missing)} (Newton PR #5217 required)"

    if not hasattr(SolverImplicitMPM.Config, "reuse_grid_topology"):
        return False, "SolverImplicitMPM.Config is missing reuse_grid_topology"

    if not hasattr(wp, "is_conditional_graph_supported"):
        return False, "Warp conditional CUDA graph API is unavailable (Warp PR #2270 required)"

    if check_runtime:
        if not wp.is_conditional_graph_supported():
            return False, "Warp conditional CUDA graph support is unavailable (CUDA >= 12.4 required)"
        if not wp.is_mempool_enabled(device):
            return False, f"Warp CUDA mempool is disabled on {device}"

    return True, ""


def resolve_adaptive_mpm_mode(
    *,
    available: bool,
    disable_flag: bool,
    require_flag: bool,
    reason: str,
) -> bool:
    """Resolve whether adaptive MPM should be enabled given availability and CLI flags."""
    if disable_flag and require_flag:
        raise ValueError("--no_adaptive_mpm and --require_adaptive_mpm cannot both be set.")
    if disable_flag:
        return False
    if available:
        return True
    if require_flag:
        raise RuntimeError(f"Adaptive MPM was required (--require_adaptive_mpm) but is unavailable: {reason}")
    logger.warning(
        "Adaptive MPM is unavailable (%s); falling back to standard bounded sparse SolverImplicitMPM.",
        reason,
    )
    return False


@dataclass
class AdaptiveMPMStats:
    """Snapshot of particle activity counts for live HUD telemetry."""

    total: int
    awake: int
    support: int
    sleeping: int
    working_set_capacity: int | None
    adaptive_enabled: bool


class AdaptiveMPMController:
    """Manages GPU particle sleeping, bounded working-set sizing, and live snow-bed reset.

    Uses only Newton public ``set_particle_sleeping``, ``set_particle_working_set``,
    ``particle_activity``, ``check_particle_working_set_status``, and ``reset_mpm_solver_state``
    APIs—requiring zero upstream edits.
    """

    def __init__(
        self,
        *,
        backend: Any,
        mpm_solver: Any | None,
        total_particles: int,
        adaptive_enabled: bool,
        voxel_size: float = DEFAULT_VOXEL_SIZE,
        sleep_time: float = 0.45,
        velocity_threshold: float = 0.015,
        stress_threshold: float = 0.08,
        collider_lookahead: float = 0.12,
        page_size: int = 0,
        entry_name: str = SNOW_ENTRY,
    ) -> None:
        self._backend = backend
        self._solver = mpm_solver
        self._entry_name = entry_name
        self._total_particles = int(total_particles)
        self._adaptive_enabled = bool(adaptive_enabled and mpm_solver is not None)
        self._voxel_size = float(voxel_size)
        self._sleep_time = float(sleep_time)
        self._velocity_threshold = float(velocity_threshold)
        self._stress_threshold = float(stress_threshold)
        self._collider_lookahead = float(collider_lookahead)
        self._page_size = int(page_size)

        self._initial_particle_q: Any | None = None
        self.working_set_tightened: bool = False
        self.reset_count: int = 0

    @property
    def adaptive_enabled(self) -> bool:
        return self._adaptive_enabled

    def _clone_array(self, arr: Any) -> Any:
        return wp.clone(arr)

    def _reset_solver_history(self) -> None:
        from isaaclab_newton.physics.mpm_solver import reset_mpm_solver_state

        reset_mpm_solver_state(self._backend)

    def _mpm_entry_state(self) -> Any:
        """Return the MPM sub-solver state (syncing coupled entry state when using a coupler)."""
        root_solver = getattr(self._backend, "solver", None)
        if root_solver is not None and hasattr(root_solver, "entry_state"):
            if hasattr(root_solver, "sync_entry_states"):
                root_solver.sync_entry_states(self._backend.state_0)
            return root_solver.entry_state(self._entry_name)
        return self._backend.state_0

    def _round_capacity(self, capacity: int) -> int:
        cap = max(1, min(int(capacity), self._total_particles))
        if self._page_size > 0:
            max_cap = ((self._total_particles + self._page_size - 1) // self._page_size) * self._page_size
            cap = min(max_cap, ((cap + self._page_size - 1) // self._page_size) * self._page_size)
        return cap

    def attach(self) -> None:
        """Snapshot the pristine initial snow bed and enable adaptive particle sleeping."""
        state_0 = self._backend.state_0
        if state_0 is not None and getattr(state_0, "particle_q", None) is not None:
            self._initial_particle_q = self._clone_array(state_0.particle_q)

        if self._adaptive_enabled and self._solver is not None:
            self._solver.set_particle_sleeping(
                enabled=True,
                patch_size=2.0 * self._voxel_size,
                velocity_threshold=self._velocity_threshold,
                stress_threshold=self._stress_threshold,
                sleep_time=self._sleep_time,
                collider_margin=2.5 * self._voxel_size,
                collider_lookahead=self._collider_lookahead,
                planning_interval=2,
            )

    def get_stats(self) -> AdaptiveMPMStats:
        """Read current active/support/sleeping counts from the solver (host sync)."""
        total = self._total_particles
        if not self._adaptive_enabled or self._solver is None:
            return AdaptiveMPMStats(
                total=total,
                awake=total,
                support=0,
                sleeping=0,
                working_set_capacity=None,
                adaptive_enabled=False,
            )
        act_arr = self._solver.particle_activity
        if act_arr is None:
            return AdaptiveMPMStats(
                total=total,
                awake=total,
                support=0,
                sleeping=0,
                working_set_capacity=getattr(self._solver, "particle_working_set_capacity", None),
                adaptive_enabled=True,
            )
        act = act_arr.numpy()
        awake = int(np.count_nonzero(act == 2))
        support = int(np.count_nonzero(act == 1))
        sleeping = int(np.count_nonzero(act == 0))
        return AdaptiveMPMStats(
            total=total,
            awake=awake,
            support=support,
            sleeping=sleeping,
            working_set_capacity=getattr(self._solver, "particle_working_set_capacity", None),
            adaptive_enabled=True,
        )

    def maybe_tighten_working_set(
        self,
        *,
        min_capacity_fraction: float = 0.35,
        headroom_factor: float = 1.6,
    ) -> bool:
        """Shrink the bounded particle working set once outer snow has slept."""
        if not self._adaptive_enabled or self._solver is None or self.working_set_tightened:
            return False
        act_arr = self._solver.particle_activity
        if act_arr is None:
            return False

        act = act_arr.numpy()
        active_count = int(np.count_nonzero(act > 0))
        if active_count <= 0 or active_count >= int(0.85 * self._total_particles):
            return False

        desired = max(
            int(math.ceil(active_count * headroom_factor)),
            int(math.ceil(self._total_particles * min_capacity_fraction)),
        )
        capacity = self._round_capacity(desired)
        if capacity >= self._total_particles:
            return False

        self._backend.invalidate_graph()
        self._solver.set_particle_working_set(
            self._mpm_entry_state(),
            particle_capacity=capacity,
            page_size=self._page_size,
        )
        self.working_set_tightened = True
        logger.info(
            "Tightened adaptive MPM working set: %d / %d slots (active=%d, sleeping=%d).",
            capacity,
            self._total_particles,
            active_count,
            self._total_particles - active_count,
        )
        return True

    def check_and_recover_overflow(self) -> bool:
        """Check for bounded working-set overflow and expand capacity outside graph capture."""
        if not self._adaptive_enabled or self._solver is None:
            return False
        current_cap = getattr(self._solver, "particle_working_set_capacity", None)
        if current_cap is None or not hasattr(self._solver, "check_particle_working_set_status"):
            return False
        try:
            self._solver.check_particle_working_set_status()
            return False
        except RuntimeError as exc:
            match = _OVERFLOW_RE.search(str(exc))
            if match is None:
                raise
            required = int(match.group(1))
            new_cap = self._round_capacity(int(math.ceil(required * 1.35)))
            if new_cap <= current_cap:
                raise
            logger.warning(
                "Adaptive MPM working set overflow (required=%d); expanding capacity to %d / %d and recapturing.",
                required,
                new_cap,
                self._total_particles,
            )
            self._backend.invalidate_graph()
            self._solver.set_particle_working_set(
                self._mpm_entry_state(),
                particle_capacity=new_cap,
                page_size=self._page_size,
            )
            self.working_set_tightened = new_cap < self._total_particles
            return True

    def reset_snow(self) -> None:
        """Restore the pristine snow bed and clear solver history safely outside CUDA graph capture."""
        self._backend.invalidate_graph()

        if self._initial_particle_q is not None:
            for candidate in (self._backend.state_0, self._backend.state_1):
                if candidate is None:
                    continue
                if getattr(candidate, "particle_q", None) is not None:
                    candidate.particle_q.assign(self._initial_particle_q)
                if getattr(candidate, "particle_qd", None) is not None:
                    candidate.particle_qd.zero_()

        self._reset_solver_history()

        # ParticleActivity.reset() wakes all particles for the post-reset settle grace period,
        # so expand any tightened working set back to full backing capacity before stepping.
        if self._adaptive_enabled and self._solver is not None and self.working_set_tightened:
            full_cap = self._round_capacity(self._total_particles)
            self._solver.set_particle_working_set(
                self._mpm_entry_state(),
                particle_capacity=full_cap,
                page_size=self._page_size,
            )
            self.working_set_tightened = False

        self.reset_count += 1


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the snow-angel demo."""
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(
        description="Agile One S carving a snow angel in Newton adaptive implicit-MPM snow."
    )
    parser.add_argument(
        "--robot_usd",
        "--robot-usd",
        dest="robot_usd",
        type=str,
        default=None,
        help="Path to the Agile One S USD asset (hands_wuji.usda). Overrides AGILE_ONE_USD.",
    )
    parser.add_argument(
        "--robot_urdf",
        "--robot-urdf",
        dest="robot_urdf",
        type=str,
        default=None,
        help="Path to the Agile One S URDF asset (hands_wuji.urdf). Used if --robot_usd is not set.",
    )
    parser.add_argument(
        "--voxel_size",
        "--voxel-size",
        dest="voxel_size",
        type=float,
        default=DEFAULT_VOXEL_SIZE,
        help=f"MPM sparse-grid voxel size [m]. Defaults to {DEFAULT_VOXEL_SIZE:g}.",
    )
    parser.add_argument(
        "--snow_thickness",
        "--snow-thickness",
        dest="snow_thickness",
        type=float,
        default=DEFAULT_SNOW_THICKNESS,
        help=f"Snow bed thickness [m]. Defaults to {DEFAULT_SNOW_THICKNESS:g}.",
    )
    parser.add_argument(
        "--bed_half_extent",
        "--bed-half-extent",
        dest="bed_half_extent",
        type=float,
        default=DEFAULT_BED_HALF_EXTENT,
        help=f"Half-width/length of the square snow bed [m]. Defaults to {DEFAULT_BED_HALF_EXTENT:g}.",
    )
    parser.add_argument(
        "--sweep_cycles",
        "--sweep-cycles",
        dest="sweep_cycles",
        type=int,
        default=3,
        help="Number of snow-angel arm/leg sweep cycles.",
    )
    parser.add_argument(
        "--mpm_substeps",
        "--mpm-substeps",
        dest="mpm_substeps",
        type=int,
        default=4,
        help="Implicit-MPM substeps per coupled 60 Hz frame.",
    )
    parser.add_argument(
        "--grains_per_particle",
        "--grains-per-particle",
        dest="grains_per_particle",
        type=int,
        default=DEFAULT_GRAINS_PER_PARTICLE,
        help=(
            "Passive visual snow grains advected per MPM particle (0 renders raw physics particles). "
            f"Defaults to {DEFAULT_GRAINS_PER_PARTICLE}."
        ),
    )
    parser.add_argument(
        "--max_steps",
        "--max-steps",
        dest="max_steps",
        type=int,
        default=-1,
        help="Stop after this many frames; negative runs until the viewer is closed.",
    )
    parser.add_argument(
        "--no_adaptive_mpm",
        "--no-adaptive-mpm",
        dest="no_adaptive_mpm",
        action="store_true",
        help="Disable adaptive MPM particle sleeping and bounded working sets.",
    )
    parser.add_argument(
        "--require_adaptive_mpm",
        "--require-adaptive-mpm",
        dest="require_adaptive_mpm",
        action="store_true",
        help="Fail instead of falling back if adaptive MPM APIs are unavailable.",
    )
    parser.add_argument(
        "--disable_cuda_graph",
        "--disable-cuda-graph",
        dest="disable_cuda_graph",
        action="store_true",
        help="Disable Newton CUDA graph capture for debugging.",
    )
    parser.add_argument(
        "--test_resets",
        "--test-resets",
        dest="test_resets",
        type=int,
        default=0,
        help="Headless verification helper: trigger N live resets during playback.",
    )
    parser.add_argument(
        "--reset_interval_steps",
        "--reset-interval-steps",
        dest="reset_interval_steps",
        type=int,
        default=180,
        help="Step interval between automated --test-resets triggers.",
    )
    parser.add_argument(
        "--capture_dir",
        "--capture-dir",
        dest="capture_dir",
        type=str,
        default=None,
        help="Optional directory to save rendered RGB PNG frames during playback.",
    )
    parser.add_argument(
        "--capture_every",
        "--capture-every",
        dest="capture_every",
        type=int,
        default=60,
        help="Save a frame every N steps when --capture-dir is set.",
    )
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["newton_rtx"])
    return parser


@wp.kernel
def _sample_stratified_snow_grains(
    particles: wp.array[wp.vec3],
    radii: wp.array[float],
    grains: wp.array2d[wp.vec3],
):
    """Stratified low-discrepancy grain sampling inside each particle's projection sphere.

    Unlike pure uniform cube sampling, a toroidally shifted R3 quasirandom sequence avoids
    Poisson pinholes on undisturbed snow while keeping every grain inside ``||offset|| <= r``
    so waking sleeping snow produces no projection pop.
    """
    pid, k = wp.tid()
    rng = wp.rand_init(pid * 977 + 1337)
    fk = float(k + 1)
    u0 = wp.frac(wp.randf(rng) + fk * 0.8191725134)
    u1 = wp.frac(wp.randf(rng) + fk * 0.6710436067)
    u2 = wp.frac(wp.randf(rng) + fk * 0.5497004779)
    offset = wp.vec3(2.0 * u0 - 1.0, 2.0 * u1 - 1.0, 2.0 * u2 - 1.0) * (0.85 * radii[pid])
    max_r = 0.96 * radii[pid]
    norm = wp.length(offset)
    if norm > max_r and norm > 0.0:
        offset = offset * (max_r / norm)
    grains[pid, k] = particles[pid] + offset


@wp.kernel
def _gather_snow_grains(
    grains: wp.array2d[wp.vec3],
    radii: wp.array[float],
    base_color: wp.vec3,
    radius_overlap: float,
    points: wp.array[wp.vec3],
    result_radii: wp.array[float],
    widths: wp.array[float],
    colors: wp.array[wp.vec3],
):
    """Flatten per-particle passive snow grains into contiguous GPU render buffers."""
    i, j = wp.tid()
    k = grains.shape[1]
    index = i * k + j
    points[index] = grains[i, j]
    # Preserve aggregate snow volume with slight overlap so fine grains blend into soft powder.
    radius_scale = wp.pow(1.0 / float(k), 1.0 / 3.0)
    r = radius_overlap * radii[i] * radius_scale
    result_radii[index] = r
    widths[index] = 2.0 * r
    rng = wp.rand_init(index + 1337)
    shade = 0.94 + 0.06 * wp.randf(rng)
    # Subtle snow-crystal glint on a small fraction of grains.
    if wp.randf(rng) > 0.95:
        colors[index] = wp.vec3(1.0, 1.0, 1.0)
    else:
        colors[index] = wp.vec3(
            wp.min(1.0, base_color[0] * shade),
            wp.min(1.0, base_color[1] * shade),
            wp.min(1.0, base_color[2] * shade),
        )


def _create_snow_material(stage: Any, path: str) -> Any:
    """Author a powdery subsurface-scattering OmniSurface snow MDL shader with PreviewSurface fallback."""
    from pxr import Gf, Sdf, UsdShade

    import isaaclab.sim as sim_utils

    # PreviewSurface fallback for non-MDL viewers.
    preview_cfg = sim_utils.PreviewSurfaceCfg(
        diffuse_color=SNOW_COLOR,
        roughness=0.92,
        metallic=0.0,
    )
    with sim_utils.use_stage(stage):
        preview_shader = UsdShade.Shader(preview_cfg.func(path, preview_cfg))
    preview_shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.31)
    reader = UsdShade.Shader.Define(stage, f"{path}/DisplayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    preview_shader.GetInput("diffuseColor").ConnectToSource(reader.ConnectableAPI(), "result")

    material = UsdShade.Material.Get(stage, path)

    # Physically-based powdery winter snow using OVRTX's built-in OmniSurface MDL:
    # high Oren-Nayar diffuse roughness, cool icy-blue subsurface scattering so inter-grain shadows
    # glow softly like fresh snow instead of dark gray beads, and gentle ice-IOR (1.31) frost specular.
    mdl_shader = UsdShade.Shader.Define(stage, f"{path}/SnowMDL")
    mdl_shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    mdl_shader.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
    mdl_shader.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
    mdl_shader.CreateInput("diffuse_reflection_weight", Sdf.ValueTypeNames.Float).Set(1.0)
    mdl_shader.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.985, 0.992, 1.0))
    mdl_shader.CreateInput("diffuse_reflection_roughness", Sdf.ValueTypeNames.Float).Set(0.90)
    mdl_shader.CreateInput("metalness", Sdf.ValueTypeNames.Float).Set(0.0)
    mdl_shader.CreateInput("specular_reflection_weight", Sdf.ValueTypeNames.Float).Set(0.18)
    mdl_shader.CreateInput("specular_reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.97, 0.99, 1.0))
    mdl_shader.CreateInput("specular_reflection_roughness", Sdf.ValueTypeNames.Float).Set(0.28)
    mdl_shader.CreateInput("specular_reflection_ior", Sdf.ValueTypeNames.Float).Set(1.31)
    mdl_shader.CreateInput("subsurface_weight", Sdf.ValueTypeNames.Float).Set(0.72)
    mdl_shader.CreateInput("subsurface_transmission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.93, 0.97, 1.0))
    mdl_shader.CreateInput("subsurface_scattering_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.64, 0.84, 1.0))
    mdl_shader.CreateInput("subsurface_scale", Sdf.ValueTypeNames.Float).Set(0.028)
    mdl_shader.CreateInput("subsurface_anisotropy", Sdf.ValueTypeNames.Float).Set(0.40)
    mdl_shader.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).Set(0.12)
    mdl_shader.CreateInput("coat_roughness", Sdf.ValueTypeNames.Float).Set(0.10)
    mdl_shader.CreateInput("coat_ior", Sdf.ValueTypeNames.Float).Set(1.31)

    mdl_out = mdl_shader.ConnectableAPI()
    for terminal in (material.CreateSurfaceOutput, material.CreateVolumeOutput, material.CreateDisplacementOutput):
        terminal("mdl").ConnectToSource(mdl_out, "out")
    return material


class SnowGrainRenderer:
    """GPU-only gather and publication of passive upsampled snow grains for Newton GL and OVRTX."""

    def __init__(
        self,
        *,
        model: Any,
        mpm_solver: Any,
        radius_overlap: float = 1.58,
    ) -> None:
        if getattr(mpm_solver, "grains", None) is None:
            raise ValueError("SnowGrainRenderer requires an MPM solver with passive grains enabled.")
        self._model = model
        self._solver = mpm_solver
        self._radius_overlap = float(radius_overlap)
        n_particles, grains_per_particle = mpm_solver.grains.shape
        self.grains_per_particle = int(grains_per_particle)
        self.total_grains = int(n_particles * grains_per_particle)
        device = model.device
        self._points = wp.empty(self.total_grains, dtype=wp.vec3, device=device)
        self._radii = wp.empty(self.total_grains, dtype=float, device=device)
        self._widths = wp.empty(self.total_grains, dtype=float, device=device)
        self._colors = wp.empty(self.total_grains, dtype=wp.vec3, device=device)
        self.update()

    def update(self) -> None:
        """Gather the latest solver-advected snow grains into flat GPU arrays."""
        wp.launch(
            _gather_snow_grains,
            dim=self._solver.grains.shape,
            inputs=[
                self._solver.grains,
                self._model.particle_radius,
                wp.vec3(*SNOW_COLOR),
                self._radius_overlap,
                self._points,
                self._radii,
                self._widths,
                self._colors,
            ],
            device=self._model.device,
        )

    def draw_gl(self, viewer: Any) -> None:
        """Publish snow grains to Newton's OpenGL viewer on GPU."""
        self.update()
        viewer.log_points(
            "/snow_grains",
            points=self._points,
            radii=self._radii,
            colors=self._colors,
            hidden=False,
        )


def _make_snow_visualizer_cls():
    """Build a NewtonGLVisualizer subclass that publishes upsampled GPU snow grains to GL and OVRTX."""
    from builtins import ExceptionGroup

    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizer

    class _SnowAngelGLVisualizer(NewtonGLVisualizer):
        grain_renderer: SnowGrainRenderer | None = None

        def initialize(self, sim, *, cameras):
            if self._is_initialized:
                return
            super().initialize(sim, cameras=cameras)
            self._snow_queries: dict[Any, dict[str, Any]] = {}
            for renderer in self._rtx_renderers:
                renderer.geometry_callbacks[self] = self._update_snow_geometry

        def _update_state(self):
            state = super()._update_state()
            if self.grain_renderer is not None:
                self.grain_renderer.draw_gl(self._viewer)
            return state

        def _update_snow_geometry(self, renderer) -> None:
            if self.grain_renderer is None:
                return
            import ovstage
            from isaaclab_ov.stage import OVSTAGE_POINT_DTYPE
            from ovrtx import DataAccess

            from pxr import Usd, UsdGeom, UsdShade

            self.grain_renderer.update()
            queries = self._snow_queries.setdefault(renderer, {})
            errors = renderer.drain_pending_renders()
            if errors:
                raise ExceptionGroup("RTX renders failed before snow grain geometry update", errors)

            root = f"/SnowAngel_{id(self)}"
            grains_path = f"{root}/Grains"
            if not queries:
                stage = Usd.Stage.CreateInMemory()
                stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Snow").GetPrim())
                grains = UsdGeom.Points.Define(stage, "/Snow/Grains")
                grains.CreatePointsAttr(self.grain_renderer._points.numpy())
                grains.CreateWidthsAttr(self.grain_renderer._widths.numpy())
                grains.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
                grains.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(self.grain_renderer._colors.numpy())
                material = _create_snow_material(stage, "/Snow/Grains/Material")
                UsdShade.MaterialBindingAPI.Apply(grains.GetPrim()).Bind(material)
                usd = stage.GetRootLayer().ExportToString()
                renderer.geometry_resources.callback(self._snow_queries.pop, renderer, None)
                if renderer._use_ovstage:
                    reference = ovstage.population.add_usd_reference_from_string(renderer.scene.stage, usd, root)
                    renderer.geometry_resources.callback(renderer._remove_usd_reference, reference)
                    ovstage.population.apply_usd_changes(renderer.scene.stage, ordinal=renderer.scene.ordinal)
                    queries[grains_path] = renderer.geometry_resources.enter_context(
                        renderer.scene.query([grains_path])
                    )
                else:
                    reference = renderer.backend.renderer.add_usd_reference_from_string(usd, root)
                    renderer.geometry_resources.callback(renderer.backend.renderer.remove_usd, reference)
                    queries[grains_path] = None

            stream = wp.get_stream(self.grain_renderer._model.device).cuda_stream or 1
            if renderer._use_ovstage:
                renderer.scene.stage.write_attribute(
                    queries[grains_path],
                    "points",
                    ordinal=renderer.scene.ordinal,
                    tensors=[ovstage.make_dltensor(self.grain_renderer._points, dtype=OVSTAGE_POINT_DTYPE)],
                    is_array=True,
                    semantic=ovstage.AttributeSemantic.POINT,
                    cuda_stream=stream,
                ).wait()
            else:
                renderer.backend.renderer.write_array_attribute(
                    [grains_path],
                    "points",
                    [self.grain_renderer._points],
                    data_access=DataAccess.ASYNC,
                    cuda_stream=stream,
                )

    @configclass
    class _SnowAngelBackendCfg(NewtonGLBackendCfg):
        class_type: type[NewtonGLVisualizer] | str = _SnowAngelGLVisualizer

    return _SnowAngelGLVisualizer, _SnowAngelBackendCfg


def _make_mpm_solver_cfg(
    *,
    voxel_size: float,
    adaptive_enabled: bool,
    grains_per_particle: int = DEFAULT_GRAINS_PER_PARTICLE,
) -> Any:
    """Create the MPM solver config with optional adaptive topology reuse and passive render grains."""
    from isaaclab_newton.physics import MPMSolverCfg
    from isaaclab_newton.physics.mpm_solver import MPMSolver, mpm_solver_config
    from newton import StateFlags
    from newton.solvers import SolverImplicitMPM
    from warp.fem import TemporaryStore

    grains = max(0, int(grains_per_particle))
    common_kwargs: dict[str, Any] = {
        "voxel_size": voxel_size,
        "grid_type": "sparse",
        "grid_padding": 0,
        "max_active_cell_count": 1 << 16,
        "max_leaf_node_count": 1 << 13,
        "max_lower_node_count": 1 << 10,
        "max_upper_node_count": 1 << 8,
        "max_iterations": 48,
        "tolerance": 1.0e-4,
        "solver": "auto",
        "warmstart_mode": "auto",
        "transfer_scheme": "apic",
        "integration_scheme": "pic",
        "strain_basis": "P0",
        "velocity_basis": "Q1",
        "collider_basis": "Q1",
        "collider_velocity_mode": "forward",
        "air_drag": 0.4,
        "project_outside_colliders": False,
        "separate_worlds": True,
    }

    if not adaptive_enabled and grains == 0:
        return MPMSolverCfg(**common_kwargs)

    class _SnowAngelSolverImplicitMPM(SolverImplicitMPM):
        """Implicit MPM solver that advects passive snow rendering grains inside every substep."""

        def __init__(self, model, config, *, temporary_store=None):
            self.grains = None
            self._grain_previous = None
            super().__init__(model, config=config, temporary_store=temporary_store)
            if grains > 0:
                initial_state = model.state()
                self.grains = wp.empty(
                    (initial_state.particle_count, grains),
                    dtype=wp.vec3,
                    device=initial_state.particle_q.device,
                )
                self._resample_snow_grains(initial_state)
                self._grain_previous = SimpleNamespace(
                    particle_q=wp.clone(initial_state.particle_q),
                    mpm=SimpleNamespace(particle_transform=wp.clone(initial_state.mpm.particle_transform)),
                )

        def step(self, state_in, state_out, control, contacts, dt):
            if self.grains is not None:
                wp.copy(self._grain_previous.particle_q, state_in.particle_q)
                wp.copy(self._grain_previous.mpm.particle_transform, state_in.mpm.particle_transform)
            super().step(state_in, state_out, control, contacts, dt)
            if self.grains is not None:
                self.update_particle_frames(self._grain_previous, state_out, dt)
                self.update_render_grains(self._grain_previous, state_out, self.grains, dt)

        def reset(self, state, world_mask=None, flags=None):
            super().reset(state, world_mask=world_mask, flags=flags)
            if self.grains is None:
                return
            if flags is not None and not (flags & (StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD)):
                return
            self._resample_snow_grains(state)

        def _resample_snow_grains(self, state):
            wp.launch(
                _sample_stratified_snow_grains,
                dim=self.grains.shape,
                inputs=[
                    state.particle_q,
                    self._mpm_model.particle_radius,
                    self.grains,
                ],
                device=state.particle_q.device,
            )

    class _SnowAngelMPMSolver(MPMSolver):
        solver_class = _SnowAngelSolverImplicitMPM

        def build(self, model, mode, env_template):
            config = mpm_solver_config(self.cfg)
            if adaptive_enabled and hasattr(config, "reuse_grid_topology"):
                config.reuse_grid_topology = True
            return self.solver_class(model, config, temporary_store=TemporaryStore())

    return MPMSolverCfg(class_type=_SnowAngelMPMSolver, **common_kwargs)


def create_sim_cfg(args_cli: argparse.Namespace, *, adaptive_enabled: bool) -> Any:
    """Create the proxy-coupled MJWarp + Implicit-MPM simulation configuration."""
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

    import isaaclab.sim as sim_utils
    from isaaclab.visualizers import VisualizerCfg

    from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

    if not str(args_cli.device).startswith("cuda"):
        raise RuntimeError("The Newton implicit-MPM snow-angel demo requires a CUDA device.")

    grains_per_particle = max(0, int(args_cli.grains_per_particle))
    mpm_solver_cfg = _make_mpm_solver_cfg(
        voxel_size=args_cli.voxel_size,
        adaptive_enabled=adaptive_enabled,
        grains_per_particle=grains_per_particle,
    )

    solver_cfg = CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name=RIGID_ENTRY,
                solver_cfg=MJWarpSolverCfg(
                    use_mujoco_contacts=True,
                    njmax=600,
                    nconmax=400,
                ),
                bodies=[ROBOT_PATTERN, MPM_GROUND_PATTERN],
                include_static_shapes=False,
                substeps=4,
            ),
            CouplerEntryCfg(
                name=SNOW_ENTRY,
                solver_cfg=mpm_solver_cfg,
                all_particles=True,
                include_static_shapes=False,
                include_child_joints=False,
                substeps=args_cli.mpm_substeps,
                in_place=True,
            ),
        ],
        proxies=[
            CouplerProxyMappingCfg(
                source=RIGID_ENTRY,
                destination=SNOW_ENTRY,
                bodies=[ROBOT_PATTERN, MPM_GROUND_PATTERN],
                mode="staggered",
                mass_scale=1.0,
                proxy_relaxation=0.05,
                collision_pipeline=None,
            )
        ],
        iterations=1,
    )

    _, snow_backend_cfg_cls = _make_snow_visualizer_cls()
    show_raw_particles = grains_per_particle == 0
    rtx_snow_settings = {
        "omni:rtx:rtpt:spp": ("Int", 4),
        "omni:rtx:rtpt:maxBounces": ("UInt", 6),
        "omni:rtx:rtpt:extraSpecularAndTransmissiveBounces": ("UInt", 3),
    }

    return sim_utils.SimulationCfg(
        dt=1.0 / FPS,
        device=args_cli.device,
        gravity=(0.0, 0.0, -9.81),
        visualizer_cfgs=VisualizerCfg(
            backend=MultiBackendVisualizerCfg(
                newton_gl=snow_backend_cfg_cls(
                    particle_color=SNOW_COLOR,
                    show_particles=show_raw_particles,
                ),
                newton_rtx=snow_backend_cfg_cls(
                    initial_renderer="rtx",
                    particle_color=SNOW_COLOR,
                    show_particles=show_raw_particles,
                    rtx_render_settings=rtx_snow_settings,
                ),
            ),
            eye=CAMERA_EYE,
            lookat=CAMERA_TARGET,
        ),
        physics=NewtonCfg(
            solver_cfg=solver_cfg,
            num_substeps=1,
            use_cuda_graph=not args_cli.disable_cuda_graph,
        ),
    )


def create_scene_cfg(args_cli: argparse.Namespace, *, robot_path: Path) -> Any:
    """Create the declarative snow-angel scene with Agile One S, MPM snow bed, and 3D logos."""
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg

    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
    from isaaclab.utils import configclass

    voxel_size = float(args_cli.voxel_size)
    snow_thickness = float(args_cli.snow_thickness)
    half_extent = float(args_cli.bed_half_extent)
    particle_spacing = voxel_size / PARTICLES_PER_VOXEL_AXIS
    jitter_width = 0.55 * particle_spacing

    collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=particle_spacing, contact_gap=0.0),
    ]

    if robot_path.suffix.lower() == ".urdf":
        robot_spawn: Any = sim_utils.UrdfFileCfg(
            asset_path=str(robot_path),
            fix_base=False,
            merge_fixed_joints=False,
            make_instanceable=False,
            collision_props=collision_props,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
        )
    else:
        robot_spawn = sim_utils.UsdFileCfg(
            usd_path=str(robot_path),
            make_uninstanceable=True,
            collision_props=collision_props,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
        )

    # Center head (-0.42 m from pelvis) and feet (+0.78 m from pelvis) around x = 0,
    # nestled cleanly into the snow surface so arms and legs carve deep sculpted ridges.
    robot_init_pos = (-0.12, 0.0, snow_thickness + 0.025)

    # Rotate logos upright around Z (x, y, z, w) so they face CAMERA_EYE cleanly without occlusion.
    _logo_yaw = math.radians(78.0)
    logo_rot_face_cam = (0.0, 0.0, math.sin(0.5 * _logo_yaw), math.cos(0.5 * _logo_yaw))

    @configclass
    class SnowAngelSceneCfg(InteractiveSceneCfg):
        """Coupled supine Agile One S, MPM snow bed, studio lighting, and 3D branding."""

        # Matte dark winter-slate studio floor surrounding the snow bed (no checkerboard).
        backdrop_ground = AssetBaseCfg(
            prim_path="/World/PresentationGround",
            spawn=sim_utils.CuboidCfg(
                size=(24.0, 24.0, 0.04),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.07, 0.10, 0.15),
                    roughness=0.92,
                    metallic=0.02,
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.06)),
        )

        # Shared kinematic collider slab supporting both the robot and the MPM snow bed.
        mpm_ground = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/MPMGround",
            spawn=sim_utils.CuboidCfg(
                size=(2.0 * half_extent + 0.18, 2.0 * half_extent + 0.18, 0.10),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                    rigid_body_enabled=True,
                    kinematic_enabled=True,
                ),
                collision_props=collision_props,
                physics_material=UsdPhysicsRigidBodyMaterialCfg(
                    static_friction=0.85,
                    dynamic_friction=0.75,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.14, 0.19, 0.26),
                    roughness=0.85,
                    metallic=0.05,
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        )

        # Low grazing winter sunlight casts crisp cool shadows inside the carved snow-angel ridges.
        sun_light = AssetBaseCfg(
            prim_path="/World/SunLight",
            spawn=sim_utils.DistantLightCfg(
                intensity=3200.0,
                angle=0.8,
                color=(1.0, 0.95, 0.88),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.76, -0.45, 0.42, -0.21)),
        )

        # Cool wintry sky fill light to tint snow shadows icy blue.
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=950.0,
                color=(0.68, 0.80, 0.98),
            ),
        )

        # Agile One S lying supine in the snow.
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=robot_spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=robot_init_pos,
                rot=SUPINE_ROOT_ROT,
                joint_pos=dict(SUPINE_REST_POSE),
            ),
            actuators={
                "body": ImplicitActuatorCfg(
                    joint_names_expr=[
                        ".*_shoulder_.*",
                        ".*_elbow_joint",
                        ".*_hip_.*",
                        ".*_knee_joint",
                        ".*_ankle_.*",
                        "waist_.*",
                        "head_.*",
                    ],
                    stiffness=240.0,
                    damping=30.0,
                    armature=0.05,
                    joint_effort_limit=220.0,
                ),
                "wrists": ImplicitActuatorCfg(
                    joint_names_expr=[".*_wrist_.*"],
                    stiffness=40.0,
                    damping=6.0,
                    armature=0.02,
                    joint_effort_limit=40.0,
                ),
                "fingers": ImplicitActuatorCfg(
                    joint_names_expr=["l_.*", "r_.*"],
                    stiffness=2.0,
                    damping=0.3,
                    armature=0.01,
                    joint_effort_limit=2.0,
                ),
            },
        )

        # Implicit-MPM snow bed (hide raw physics spheres when passive render grains are active).
        snow_bed = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/SnowBed",
            spawn=MPMGridCfg(
                visible=int(args_cli.grains_per_particle) <= 0,
                lower=(-half_extent, -half_extent, 0.0),
                upper=(half_extent, half_extent, snow_thickness),
                voxel_size=voxel_size,
                particles_per_cell=PARTICLES_PER_VOXEL_AXIS,
                particle_placement="cell_center",
                jitter=jitter_width,
                material=MPMParticleMaterialCfg(
                    density=SNOW_DENSITY,
                    young_modulus=1.2e6,
                    poisson_ratio=0.25,
                    friction=0.55,
                    damping=0.025,
                    yield_pressure=1.2e5,
                    tensile_yield_ratio=0.15,
                    yield_stress=1.6e3,
                    hardening=6.0,
                    dilatancy=0.4,
                    viscosity=0.0,
                ),
                visual_color=SNOW_COLOR,
            ),
        )

        # Visual-only 3D Isaac Lab logo crowning the top-left head edge of the snow bed.
        logo_il3 = AssetBaseCfg(
            prim_path="/World/Logos/IL3",
            spawn=LogoMeshCfg(part_name="IL3", scale=11.5),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(-half_extent + 0.22, -0.44, snow_thickness + 0.004),
                rot=logo_rot_face_cam,
            ),
        )

        # Visual-only 3D NVIDIA Eye logo crowning the top-right head edge beside IL3.
        logo_nvidia = AssetBaseCfg(
            prim_path="/World/Logos/NVIDIAEye",
            spawn=LogoMeshCfg(part_name="NVIDIAEye", scale=10.5),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(-half_extent + 0.22, 0.48, snow_thickness + 0.004),
                rot=logo_rot_face_cam,
            ),
        )

    return SnowAngelSceneCfg(num_envs=1, env_spacing=0.0)


def _apply_robot_targets(
    robot: Any,
    target_map: dict[str, float],
    joint_lookup: dict[str, int],
    target_buf: Any,
) -> None:
    """Write joint position targets from ``target_map`` onto ``robot`` using a reusable tensor."""
    for name, val in target_map.items():
        idx = joint_lookup.get(name)
        if idx is not None:
            target_buf[:, idx] = val
    robot.actuators.target_command.set_position_index(value=target_buf, full_data=True)


def _reset_robot_supine(
    robot: Any,
    joint_lookup: dict[str, int],
    target_buf: Any,
    zero_vel_buf: Any,
) -> None:
    """Restore Agile One S root and joint state cleanly to supine rest."""
    robot.write_root_pose_to_sim_index(root_pose=robot.data.default_root_pose.torch)
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch)

    target_buf.copy_(robot.data.default_joint_pos.torch)
    for name, val in SUPINE_REST_POSE.items():
        idx = joint_lookup.get(name)
        if idx is not None:
            target_buf[:, idx] = val
    zero_vel_buf.zero_()
    robot.write_joint_position_to_sim_index(position=target_buf)
    robot.write_joint_velocity_to_sim_index(velocity=zero_vel_buf)
    robot.actuators.target_command.set_position_index(value=target_buf, full_data=True)


def _register_ui_controls(
    sim: Any,
    state_box: dict[str, Any],
) -> None:
    """Register the Snow Angel sidebar controls (Reset button + phase & active-particle telemetry)."""
    for viz in getattr(sim, "visualizers", ()):
        if not hasattr(viz, "register_ui_callback"):
            continue

        def _draw_panel(imgui: Any) -> None:
            imgui.separator()
            imgui.text("Snow Angel Controls")
            status: ChoreographyStatus = state_box["status"]
            stats: AdaptiveMPMStats = state_box["stats"]
            mode_label = "Adaptive MPM (GPU Sleeping)" if stats.adaptive_enabled else "Standard Sparse MPM"
            imgui.text(f"Mode: {mode_label}")
            imgui.text(
                f"Phase: {status.phase.upper()}  (cycle {status.cycle_index}/{status.cycle_count}, "
                f"{int(round(100.0 * status.progress))}%)"
            )
            if stats.adaptive_enabled:
                active = stats.awake + stats.support
                pct = 100.0 * active / max(1, stats.total)
                cap_str = f" | cap {stats.working_set_capacity:,}" if stats.working_set_capacity is not None else ""
                imgui.text(f"Active MPM: {active:,} / {stats.total:,} ({pct:.1f}%){cap_str}")
                imgui.text(f"Sleeping MPM: {stats.sleeping:,}")
            else:
                imgui.text(f"MPM particles: {stats.total:,}")
            grain_count = state_box.get("grain_count", 0)
            if grain_count > 0:
                imgui.text(f"Render grains: {grain_count:,} ({state_box.get('grains_per_particle', 1)}x)")

            if imgui.button("Reset Snow Angel"):
                state_box["reset_requested"] = True
            imgui.same_line()
            imgui.text("(or press R)")

        viz.register_ui_callback(_draw_panel, position="side")


def main() -> None:
    """Launch and run the Agile One S Christmas snow-angel demo."""
    from isaaclab.app import launch_simulation
    from isaaclab.app.logging_utils import configure_console_logging

    from isaaclab_tasks.utils import resolve_presets

    configure_console_logging()
    parser = build_parser()
    args_cli = parser.parse_args()

    robot_path = resolve_robot_asset_path(
        robot_usd=args_cli.robot_usd,
        robot_urdf=args_cli.robot_urdf,
    )
    if args_cli.no_adaptive_mpm:
        adaptive_enabled = resolve_adaptive_mpm_mode(
            available=False,
            disable_flag=True,
            require_flag=args_cli.require_adaptive_mpm,
            reason="",
        )
    else:
        available, reason = probe_adaptive_mpm_support(args_cli.device, check_runtime=False)
        adaptive_enabled = resolve_adaptive_mpm_mode(
            available=available,
            disable_flag=False,
            require_flag=args_cli.require_adaptive_mpm,
            reason=reason,
        )

    choreo_cfg = ChoreographyCfg(sweep_cycles=max(1, int(args_cli.sweep_cycles)))
    sim_cfg = resolve_presets(
        create_sim_cfg(args_cli, adaptive_enabled=adaptive_enabled),
        overrides={"visualizer_cfgs.backend": args_cli.visualizer},
    )
    scene_cfg = create_scene_cfg(args_cli, robot_path=robot_path)

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        import torch
        from isaaclab_newton.physics.mpm_solver import implicit_mpm_solvers

        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        if adaptive_enabled:
            rt_available, rt_reason = probe_adaptive_mpm_support(args_cli.device, check_runtime=True)
            adaptive_enabled = resolve_adaptive_mpm_mode(
                available=rt_available,
                disable_flag=False,
                require_flag=args_cli.require_adaptive_mpm,
                reason=rt_reason,
            )

        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        sim.set_camera_view(eye=CAMERA_EYE, target=CAMERA_TARGET)

        robot = scene["robot"]
        snow_bed = scene["snow_bed"]
        joint_lookup = {name: i for i, name in enumerate(robot.joint_names)}
        total_particles = int(snow_bed.num_instances * snow_bed.particles_per_object)

        target_buf = robot.data.default_joint_pos.torch.clone()
        zero_vel_buf = torch.zeros_like(robot.data.default_joint_vel.torch)

        backend = sim.physics_manager.backend
        mpm_solvers = implicit_mpm_solvers(backend.solver)
        mpm_solver = mpm_solvers[0] if mpm_solvers else None

        controller = AdaptiveMPMController(
            backend=backend,
            mpm_solver=mpm_solver,
            total_particles=total_particles,
            adaptive_enabled=adaptive_enabled,
            voxel_size=args_cli.voxel_size,
        )
        with torch.inference_mode():
            _reset_robot_supine(robot, joint_lookup, target_buf, zero_vel_buf)
            scene.write_data_to_sim()
            backend.forward()
            controller.attach()

        grain_renderer: SnowGrainRenderer | None = None
        if mpm_solver is not None and getattr(mpm_solver, "grains", None) is not None:
            grain_renderer = SnowGrainRenderer(model=backend.model, mpm_solver=mpm_solver)
            for viz in getattr(sim, "visualizers", ()):
                if hasattr(viz, "grain_renderer"):
                    viz.grain_renderer = grain_renderer

        ui_state: dict[str, Any] = {
            "status": choreography_status(0.0, choreo_cfg),
            "stats": controller.get_stats(),
            "grain_count": grain_renderer.total_grains if grain_renderer is not None else 0,
            "grains_per_particle": grain_renderer.grains_per_particle if grain_renderer is not None else 0,
            "reset_requested": False,
        }
        _register_ui_controls(sim, ui_state)

        logger.info(
            "Christmas snow-angel demo ready: robot=%s, particles=%d, render_grains=%d (%dx), "
            "voxel=%.3f m, adaptive_mpm=%s, cuda_graph=%s.",
            robot_path.name,
            total_particles,
            ui_state["grain_count"],
            ui_state["grains_per_particle"],
            args_cli.voxel_size,
            controller.adaptive_enabled,
            sim_cfg.physics.use_cuda_graph,
        )

        sim_dt = sim.get_physics_dt()
        sim_time = 0.0
        step_count = 0
        auto_resets_remaining = max(0, int(args_cli.test_resets))
        capture_dir = Path(args_cli.capture_dir).expanduser().resolve() if args_cli.capture_dir else None
        if capture_dir is not None:
            capture_dir.mkdir(parents=True, exist_ok=True)
        capture_every = max(1, int(args_cli.capture_every))

        def _perform_live_reset() -> None:
            nonlocal sim_time
            backend.invalidate_graph()
            _reset_robot_supine(robot, joint_lookup, target_buf, zero_vel_buf)
            scene.write_data_to_sim()
            backend.forward()
            controller.reset_snow()
            if grain_renderer is not None:
                grain_renderer.update()
            sim_time = 0.0
            ui_state["status"] = choreography_status(0.0, choreo_cfg)
            ui_state["stats"] = controller.get_stats()
            logger.info("Live snow-angel reset #%d complete.", controller.reset_count)

        with torch.inference_mode():
            while sim.is_running() and (args_cli.max_steps < 0 or step_count < args_cli.max_steps):
                sim_reset = sim.consume_reset_request()
                if ui_state["reset_requested"] or sim_reset:
                    ui_state["reset_requested"] = False
                    _perform_live_reset()
                elif (
                    auto_resets_remaining > 0
                    and step_count > 0
                    and step_count % max(1, int(args_cli.reset_interval_steps)) == 0
                ):
                    auto_resets_remaining -= 1
                    _perform_live_reset()

                # Once the snow bed has settled, tighten the bounded working set before sweeping.
                if (
                    controller.adaptive_enabled
                    and not controller.working_set_tightened
                    and sim_time >= choreo_cfg.settle_s * 0.85
                    and step_count % 15 == 0
                ):
                    controller.maybe_tighten_working_set()

                targets = snow_angel_joint_targets(sim_time, choreo_cfg)
                _apply_robot_targets(robot, targets, joint_lookup, target_buf)
                scene.write_data_to_sim()

                sim.step(render=False)
                controller.check_and_recover_overflow()
                scene.update(sim_dt)

                sim_time += sim_dt
                step_count += 1

                ui_state["status"] = choreography_status(sim_time, choreo_cfg)
                if step_count % 15 == 0:
                    ui_state["stats"] = controller.get_stats()

                if sim.is_rendering:
                    sim.render()

                if capture_dir is not None and (step_count == 1 or step_count % capture_every == 0):
                    for viz in getattr(sim, "visualizers", ()):
                        if hasattr(viz, "render_rgb_array"):
                            rgb = viz.render_rgb_array()
                            if rgb is not None:
                                from PIL import Image

                                out_path = capture_dir / f"frame_{step_count:04d}.png"
                                Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(out_path)
                            break

        final_stats = controller.get_stats()
        logger.info(
            "Snow-angel demo finished after %d steps (sim_time=%.2fs, resets=%d, active=%d/%d, sleeping=%d).",
            step_count,
            sim_time,
            controller.reset_count,
            final_stats.awake + final_stats.support,
            final_stats.total,
            final_stats.sleeping,
        )


if __name__ == "__main__":
    main()
