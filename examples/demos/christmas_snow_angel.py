# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Watch an Agile One S make a snow angel in Newton MPM snow.

The scene couples a PD-actuated Agile One S (MJWarp) into an elastic-plastic Newton
implicit-MPM snow bed, framed by the 3D Isaac Lab (``IL3``) and NVIDIA (``NVIDIAEye``)
logos from the snow globe demo.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

LOGO_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "christmas_snow_angel"


@dataclass
class LogoMeshCfg:
    """Visual-only spawner config for an extruded 3D logo mesh."""

    part_name: str = "IL3"
    scale: float = 10.0
    roughness: float = 0.35
    metallic: float = 0.05
    asset_dir: Path | None = None
    func: Any = None


def load_logo_meshes(asset_dir: Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Load the watertight 3D logo meshes and their approved linear RGB colors."""
    directory = Path(asset_dir) if asset_dir is not None else LOGO_ASSET_DIR
    metadata = json.loads((directory / "logos.json").read_text())
    meshes: dict[str, dict[str, np.ndarray]] = {}
    with np.load(directory / "logos.npz", allow_pickle=False) as archive:
        for index, part in enumerate(metadata["parts"]):
            meshes[part["name"]] = {
                "vertices": archive[f"vertices_{index}"].copy(),
                "faces": archive[f"faces_{index}"].copy(),
                "color": archive[f"color_{index}"].copy(),
            }
    return meshes


def spawn_logo_mesh(
    prim_path: str,
    cfg: LogoMeshCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    *,
    stage=None,
    **kwargs,
):
    """Spawn a visual-only 3D logo mesh with an authored PreviewSurface material."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()

    mesh_data = load_logo_meshes(cfg.asset_dir)[cfg.part_name]
    vertices = np.ascontiguousarray(mesh_data["vertices"] * float(cfg.scale), dtype=np.float32)
    faces = np.ascontiguousarray(mesh_data["faces"], dtype=np.int32)
    color = tuple(float(c) for c in mesh_data["color"])

    root = UsdGeom.Xform.Define(stage, prim_path)
    if translation is not None:
        root.AddTranslateOp().Set(Gf.Vec3d(*map(float, translation)))
    if orientation is not None:
        w, x, y, z = (float(v) for v in orientation)
        root.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))

    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/geometry")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color)]))

    looks_path = f"{prim_path}/Looks"
    UsdGeom.Scope.Define(stage, looks_path)
    mat_path = f"{looks_path}/LogoMaterial"
    material = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(cfg.roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(cfg.metallic))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    return root.GetPrim()


# Supine orientation (w, x, y, z): Ry(-pi/2) rotates standing +X (face) -> +Z (up) and +Z (head) -> -X.
SUPINE_ROOT_ROT: tuple[float, float, float, float] = (
    math.sqrt(0.5),
    0.0,
    -math.sqrt(0.5),
    0.0,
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


@dataclass(frozen=True)
class ChoreographyCfg:
    """Timing and amplitude parameters for the snow-angel choreography."""

    settle_s: float = 1.0
    sweep_cycles: int = 3
    sweep_period_s: float = 2.6
    hold_s: float = 2.0
    arm_roll_rest: float = 0.15
    arm_roll_peak: float = 2.35
    hip_roll_rest: float = 0.06
    hip_roll_peak: float = 0.65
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
    return ChoreographyStatus(phase="hold", cycle_index=cfg.sweep_cycles, cycle_count=cfg.sweep_cycles, progress=progress)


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
