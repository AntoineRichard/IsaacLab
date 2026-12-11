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
import shutil
import subprocess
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
DEFAULT_PARTICLES_PER_CELL = 3.0
PARTICLES_PER_VOXEL_AXIS = DEFAULT_PARTICLES_PER_CELL
DEFAULT_VOXEL_SIZE = 0.036
DEFAULT_SNOW_THICKNESS = 0.21
DEFAULT_BED_HALF_EXTENT_X = 1.06
DEFAULT_BED_HALF_EXTENT_Y = 1.26
DEFAULT_BED_HALF_EXTENT = DEFAULT_BED_HALF_EXTENT_Y
DEFAULT_RENDER_MODE = "grains"
DEFAULT_SURFACE_VOXEL_SIZE = 0.011
DEFAULT_GRAINS_PER_PARTICLE = 6
DEFAULT_COLLIDER_BASIS = "pic256"

ROBOT_PATTERN = r"/World/envs/env_.*/Robot"
MPM_GROUND_PATTERN = r"/World/envs/env_.*/MPMGround.*"
RIGID_ENTRY = "robot"
SNOW_ENTRY = "snow"

# Crisp bright snow color matching the winter palette.
SNOW_COLOR = (0.96, 0.98, 1.00)
# Snow rheology: Disney Stomakhin 2013 / Gaume 2018-inspired alpine powder mapped onto Newton's
# implicit Cam-Clay/Drucker-Prager law: light initial cohesion holds a smooth velvety snowpack,
# compression hardens Jp into crisp compacted troughs, and shear dilatancy softens displaced
# snow back toward Jp -> 1.0 so berms fracture and crumble cleanly instead of curling like butter.
SNOW_DENSITY = 280.0
SNOW_INITIAL_JP = 0.985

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

CAMERA_EYE = (1.92, -0.34, 1.72)
CAMERA_TARGET = (-0.30, 0.0, 0.28)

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
    part_name: str = "IsaacLab3"
    scale: float = 12.0
    asset_dir: Path = ASSETS_DIR
    copy_from_source: bool = False


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def snow_terrain_height(
    x: np.ndarray,
    y: np.ndarray,
    *,
    half_extent: float = DEFAULT_BED_HALF_EXTENT,
    half_extent_x: float | None = None,
    half_extent_y: float | None = None,
    snow_thickness: float = DEFAULT_SNOW_THICKNESS,
) -> np.ndarray:
    """Evaluate the continuous rolling winter terrain heightfield surrounding the MPM snow plot.

    Inside the dynamic snow plot ``(|x| < half_extent_x, |y| < half_extent_y)`` the terrain stays
    depressed below ``z = 0`` so it never protrudes through carved snow-angel imprints. Along the
    plot perimeter it rises smoothly to ``snow_thickness`` so the dynamic snow bed blends
    seamlessly into surrounding wind-sculpted snowdrifts and rolling alpine hills, while keeping
    the camera foreground corridor unobstructed.
    """
    hx = float(half_extent if half_extent_x is None else half_extent_x)
    hy = float(half_extent if half_extent_y is None else half_extent_y)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    d = np.maximum(np.abs(x_arr) - hx, np.abs(y_arr) - hy)

    # Smooth rim ramp inside the plot margin (-0.14..-0.035 m) so the terrain sits flush with
    # the settled MPM snow surface well before d = 0, hiding the perimeter seam.
    rim_blend = _smoothstep(-0.14, -0.035, d)
    base_z = -0.004 + (snow_thickness - 0.002 + 0.004) * rim_blend

    # Gentle wind-sculpted near-field snowdrifts just outside the plot.
    w_drift = _smoothstep(0.06, 1.5, d)
    drifts = (
        0.10 * np.sin(0.55 * x_arr + 0.35 * y_arr + 0.6)
        + 0.075 * np.cos(0.42 * x_arr - 0.68 * y_arr + 1.2)
        + 0.04 * np.sin(1.25 * x_arr + 1.05 * y_arr - 0.4)
        + 0.025 * np.cos(1.75 * x_arr - 1.40 * y_arr + 2.1)
    )

    # Sweeping alpine background hills outside the clearing.
    w_hill = _smoothstep(1.8, 11.5, d)
    hills = (
        1.15 * (0.5 + 0.5 * np.sin(0.14 * x_arr + 0.17 * y_arr + 0.4))
        + 0.85 * (0.5 + 0.5 * np.cos(0.18 * x_arr - 0.13 * y_arr - 0.9))
        + 0.42 * np.sin(0.30 * x_arr + 0.26 * y_arr + 1.7)
    )

    # Gentle amphitheater slope behind (-X) and flanking (+/-Y) the clearing; keep +X foreground low.
    back_rise = 0.085 * np.power(np.maximum(0.0, -x_arr - 2.0), 1.28)
    side_rise = 0.050 * np.power(np.maximum(0.0, np.abs(y_arr) - 2.4), 1.22)
    cam_corridor_suppress = 1.0 - 0.80 * _smoothstep(0.8, 3.2, x_arr) * (1.0 - _smoothstep(1.8, 5.2, np.abs(y_arr)))

    outer_relief = (w_drift * drifts + w_hill * hills + back_rise + side_rise) * cam_corridor_suppress
    # Keep the rim anchored cleanly to snow_thickness right at d = 0.
    outer_relief = outer_relief * _smoothstep(0.04, 0.55, d)
    return base_z + np.minimum(outer_relief, 6.5)


def _append_mesh_chunk(
    verts_list: list[np.ndarray],
    faces_list: list[np.ndarray],
    offset: int,
    verts: np.ndarray,
    faces: np.ndarray,
) -> int:
    verts_list.append(verts.astype(np.float32, copy=False))
    faces_list.append(faces.astype(np.int32, copy=False) + offset)
    return offset + len(verts)


def _build_pine_tree_geometry(
    cx: float,
    cy: float,
    ground_z: float,
    height: float,
    radius: float,
    seed: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Build trunk, scalloped conifer foliage tiers, and snow-laden bough caps for one spruce tree."""
    rng = np.random.default_rng(seed)
    yaw0 = float(rng.uniform(0.0, 2.0 * math.pi))
    lean_x = float(rng.uniform(-0.03, 0.03))
    lean_y = float(rng.uniform(-0.03, 0.03))

    # 1. Tapered bark trunk.
    n_trunk = 8
    trunk_h = height * 0.42
    r_bot = max(0.055, radius * 0.13)
    r_top = r_bot * 0.45
    ang = np.linspace(0.0, 2.0 * math.pi, n_trunk, endpoint=False) + yaw0
    z0 = ground_z - 0.25
    z1 = ground_z + trunk_h
    t_verts = np.zeros((2 * n_trunk, 3), dtype=np.float32)
    t_verts[:n_trunk, 0] = cx + r_bot * np.cos(ang)
    t_verts[:n_trunk, 1] = cy + r_bot * np.sin(ang)
    t_verts[:n_trunk, 2] = z0
    t_verts[n_trunk:, 0] = cx + lean_x * trunk_h + r_top * np.cos(ang)
    t_verts[n_trunk:, 1] = cy + lean_y * trunk_h + r_top * np.sin(ang)
    t_verts[n_trunk:, 2] = z1
    t_faces = []
    for i in range(n_trunk):
        ni = (i + 1) % n_trunk
        t_faces.append([i, ni, n_trunk + ni])
        t_faces.append([i, n_trunk + ni, n_trunk + i])
    trunk_mesh = (t_verts, np.asarray(t_faces, dtype=np.int32))

    # 2. Overlapping scalloped foliage tiers + matching snow caps resting on top of each tier.
    n_tiers = 6
    n_seg = 16
    n_lobes = 8
    fol_verts_list: list[np.ndarray] = []
    fol_faces_list: list[np.ndarray] = []
    fol_off = 0
    snow_verts_list: list[np.ndarray] = []
    snow_faces_list: list[np.ndarray] = []
    snow_off = 0

    for tier in range(n_tiers):
        frac = tier / float(n_tiers - 1)
        base_z = ground_z + height * (0.14 + 0.64 * frac)
        tier_h = height * (0.34 - 0.14 * frac)
        tier_r = radius * (1.0 - 0.72 * frac) * float(rng.uniform(0.92, 1.08))
        tier_yaw = yaw0 + tier * 0.65 + float(rng.uniform(-0.18, 0.18))
        bx = cx + lean_x * (base_z - ground_z)
        by = cy + lean_y * (base_z - ground_z)

        theta = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False) + tier_yaw
        scallop = 1.0 + 0.18 * np.cos(n_lobes * (theta - tier_yaw))
        rim_r = tier_r * scallop
        mid_r = tier_r * 0.52 * (1.0 + 0.10 * np.cos(n_lobes * (theta - tier_yaw)))

        # Vertices: [0]=apex, [1..n_seg]=mid ring, [n_seg+1..2*n_seg]=outer drooping rim, [2*n_seg+1]=center base
        v = np.zeros((2 * n_seg + 2, 3), dtype=np.float32)
        v[0] = [bx + lean_x * tier_h, by + lean_y * tier_h, base_z + tier_h]
        v[1 : n_seg + 1, 0] = bx + mid_r * np.cos(theta)
        v[1 : n_seg + 1, 1] = by + mid_r * np.sin(theta)
        v[1 : n_seg + 1, 2] = base_z + tier_h * 0.48
        v[n_seg + 1 : 2 * n_seg + 1, 0] = bx + rim_r * np.cos(theta)
        v[n_seg + 1 : 2 * n_seg + 1, 1] = by + rim_r * np.sin(theta)
        v[n_seg + 1 : 2 * n_seg + 1, 2] = base_z - 0.04 * tier_r * scallop
        v[2 * n_seg + 1] = [bx, by, base_z + 0.08 * tier_h]

        f = []
        for i in range(n_seg):
            ni = (i + 1) % n_seg
            m0, m1 = 1 + i, 1 + ni
            r0, r1 = n_seg + 1 + i, n_seg + 1 + ni
            f.append([0, m0, m1])
            f.append([m0, r0, r1])
            f.append([m0, r1, m1])
            # Underside closing faces so dark boughs have solid volume.
            f.append([2 * n_seg + 1, r1, r0])
        fol_off = _append_mesh_chunk(fol_verts_list, fol_faces_list, fol_off, v, np.asarray(f, dtype=np.int32))

        # Snow mantle resting over the upper slope of each bough tier.
        sv = np.zeros((2 * n_seg + 1, 3), dtype=np.float32)
        sv[0] = [v[0, 0], v[0, 1], v[0, 2] + 0.040]
        sv[1 : n_seg + 1, 0] = bx + (mid_r * 1.04) * np.cos(theta)
        sv[1 : n_seg + 1, 1] = by + (mid_r * 1.04) * np.sin(theta)
        sv[1 : n_seg + 1, 2] = base_z + tier_h * 0.51 + 0.034
        snow_rim_r = rim_r * 0.89
        sv[n_seg + 1 : 2 * n_seg + 1, 0] = bx + snow_rim_r * np.cos(theta)
        sv[n_seg + 1 : 2 * n_seg + 1, 1] = by + snow_rim_r * np.sin(theta)
        sv[n_seg + 1 : 2 * n_seg + 1, 2] = base_z + 0.07 * tier_h + 0.026 - 0.03 * tier_r * scallop

        sf = []
        for i in range(n_seg):
            ni = (i + 1) % n_seg
            m0, m1 = 1 + i, 1 + ni
            r0, r1 = n_seg + 1 + i, n_seg + 1 + ni
            sf.append([0, m0, m1])
            sf.append([m0, r0, r1])
            sf.append([m0, r1, m1])
        snow_off = _append_mesh_chunk(snow_verts_list, snow_faces_list, snow_off, sv, np.asarray(sf, dtype=np.int32))

    fol_mesh = (np.concatenate(fol_verts_list, axis=0), np.concatenate(fol_faces_list, axis=0))
    snow_mesh = (np.concatenate(snow_verts_list, axis=0), np.concatenate(snow_faces_list, axis=0))
    return trunk_mesh, fol_mesh, snow_mesh


def _build_boulder_geometry(
    cx: float,
    cy: float,
    ground_z: float,
    radii: tuple[float, float, float],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one weathered half-buried alpine granite boulder mesh."""
    rng = np.random.default_rng(seed)
    n_lat, n_lon = 7, 12
    phi = np.linspace(0.08, math.pi - 0.08, n_lat)
    theta = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    pp, tt = np.meshgrid(phi, theta, indexing="ij")
    sx = np.sin(pp) * np.cos(tt)
    sy = np.sin(pp) * np.sin(tt)
    sz = np.cos(pp)

    # Low-frequency angular faceting for natural rock contours.
    p1, p2, p3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
    disp = (
        1.0
        + 0.16 * np.sin(2.0 * tt + p1) * np.sin(pp)
        + 0.12 * np.cos(3.0 * tt - 2.0 * pp + p2)
        + 0.08 * np.sin(4.0 * pp + p3)
    )
    rx, ry, rz = radii
    pts = np.stack([cx + rx * disp * sx, cy + ry * disp * sy, ground_z + 0.15 * rz + rz * disp * sz], axis=-1)
    pts = pts.reshape(-1, 3)

    top = np.array([[cx, cy, ground_z + 0.15 * rz + rz * 1.05]], dtype=np.float64)
    bot = np.array([[cx, cy, ground_z + 0.15 * rz - rz * 0.95]], dtype=np.float64)
    verts = np.concatenate([top, pts, bot], axis=0).astype(np.float32)
    bot_idx = len(verts) - 1

    faces = []
    for j in range(n_lon):
        nj = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + nj])
    for i in range(n_lat - 1):
        for j in range(n_lon):
            nj = (j + 1) % n_lon
            a = 1 + i * n_lon + j
            b = 1 + i * n_lon + nj
            c = 1 + (i + 1) * n_lon + j
            d = 1 + (i + 1) * n_lon + nj
            faces.append([a, c, d])
            faces.append([a, d, b])
    last_row = 1 + (n_lat - 1) * n_lon
    for j in range(n_lon):
        nj = (j + 1) % n_lon
        faces.append([last_row + j, bot_idx, last_row + nj])
    return verts, np.asarray(faces, dtype=np.int32)


def _author_mesh_prim(
    stage: Any,
    prim_path: str,
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    display_color: tuple[float, float, float] | None = None,
    material: Any = None,
) -> Any:
    """Author a visual-only UsdGeom.Mesh prim with optional vertex normals and material."""
    from pxr import Gf, UsdGeom, UsdShade, Vt

    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces.reshape(-1), dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    if normals is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(normals, dtype=np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if display_color is not None:
        mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*display_color)]))
    if material is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh.GetPrim()


def spawn_snow_terrain(
    prim_path: str,
    cfg: SnowTerrainCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Spawn a visual-only rolling winter snowfield, snow-laden evergreens, and alpine rocks."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    stage = kwargs.get("stage")
    if stage is None:
        from isaaclab.sim.utils.stage import get_current_stage

        stage = get_current_stage()

    xform = UsdGeom.Xform.Define(stage, prim_path)
    if translation is not None:
        xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, translation)))
    if orientation is not None:
        x, y, z, w = (float(v) for v in orientation)
        xform.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    if not cfg.visible:
        UsdGeom.Imageable(xform).MakeInvisible()

    # Non-uniform grid: dense (~0.08 m) around the snow plot rim, stretching smoothly to terrain_extent.
    n = max(32, int(cfg.grid_resolution))
    u = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    coords = float(cfg.terrain_extent) * (0.18 * u + 0.82 * u * np.power(np.abs(u), 1.35))
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    hx = cfg.bed_half_extent if cfg.bed_half_extent_x is None else cfg.bed_half_extent_x
    hy = cfg.bed_half_extent if cfg.bed_half_extent_y is None else cfg.bed_half_extent_y
    zz = snow_terrain_height(
        xx,
        yy,
        half_extent_x=hx,
        half_extent_y=hy,
        snow_thickness=cfg.snow_thickness,
    )

    # Central-difference smooth vertex normals.
    eps = 0.04
    dz_dx = (
        snow_terrain_height(xx + eps, yy, half_extent_x=hx, half_extent_y=hy, snow_thickness=cfg.snow_thickness)
        - snow_terrain_height(xx - eps, yy, half_extent_x=hx, half_extent_y=hy, snow_thickness=cfg.snow_thickness)
    ) / (2.0 * eps)
    dz_dy = (
        snow_terrain_height(xx, yy + eps, half_extent_x=hx, half_extent_y=hy, snow_thickness=cfg.snow_thickness)
        - snow_terrain_height(xx, yy - eps, half_extent_x=hx, half_extent_y=hy, snow_thickness=cfg.snow_thickness)
    ) / (2.0 * eps)
    normals = np.stack([-dz_dx, -dz_dy, np.ones_like(zz)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)

    verts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    idx = np.arange(n * n, dtype=np.int32).reshape(n, n)
    t0 = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]], axis=-1).reshape(-1, 3)
    t1 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 3)
    faces = np.concatenate([t0, t1], axis=0)

    snow_mat = _create_snow_material(stage, f"{prim_path}/SnowMaterial")
    _author_mesh_prim(
        stage,
        f"{prim_path}/SnowGround",
        verts,
        faces,
        normals=normals.reshape(-1, 3),
        display_color=SNOW_COLOR,
        material=snow_mat,
    )

    def _simple_mat(mat_path: str, color: tuple[float, float, float], roughness: float) -> Any:
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    # Deterministic snow-laden alpine spruce treeline framing the clearing (keeping logos & camera clear).
    tree_placements = [
        # Left & right mid-field framing pines
        (-2.6, -3.1, 2.3, 0.78),
        (-0.8, -3.5, 2.0, 0.68),
        (-3.6, -4.7, 3.1, 0.98),
        (-1.6, -5.8, 2.8, 0.90),
        (-2.5, 3.2, 2.4, 0.80),
        (-0.7, 3.6, 1.9, 0.66),
        (-3.9, 4.9, 3.2, 1.02),
        (-1.4, 6.0, 2.9, 0.92),
        # Background winter forest ridge (leaving a bright snow window directly behind IsaacLab3 & NVIDIA logos)
        (-4.8, -2.5, 2.9, 0.92),
        (-5.2, 2.6, 3.0, 0.95),
        (-6.8, -4.2, 3.6, 1.12),
        (-7.4, -1.6, 3.4, 1.05),
        (-7.8, 1.5, 3.5, 1.08),
        (-6.6, 4.6, 3.7, 1.15),
        (-9.6, -6.2, 4.1, 1.25),
        (-10.4, -3.0, 4.0, 1.20),
        (-10.8, 0.2, 4.3, 1.28),
        (-10.2, 3.5, 3.9, 1.18),
        (-9.4, 6.8, 4.2, 1.26),
        (-13.5, -5.2, 4.6, 1.38),
        (-14.2, -0.8, 4.8, 1.42),
        (-13.8, 4.4, 4.5, 1.35),
    ]

    trunk_v, trunk_f, trunk_off = [], [], 0
    fol_v, fol_f, fol_off = [], [], 0
    tsnow_v, tsnow_f, tsnow_off = [], [], 0
    for idx_t, (tx, ty, th, tr) in enumerate(tree_placements):
        gz = float(
            snow_terrain_height(
                np.array(tx),
                np.array(ty),
                half_extent_x=hx,
                half_extent_y=hy,
                snow_thickness=cfg.snow_thickness,
            )
        )
        (tv, tf), (fv, ff), (sv, sf) = _build_pine_tree_geometry(tx, ty, gz, th, tr, seed=101 + idx_t * 37)
        trunk_off = _append_mesh_chunk(trunk_v, trunk_f, trunk_off, tv, tf)
        fol_off = _append_mesh_chunk(fol_v, fol_f, fol_off, fv, ff)
        tsnow_off = _append_mesh_chunk(tsnow_v, tsnow_f, tsnow_off, sv, sf)

    bark_mat = _simple_mat(f"{prim_path}/BarkMaterial", (0.14, 0.09, 0.06), roughness=0.92)
    foliage_mat = _simple_mat(f"{prim_path}/PineNeedleMaterial", (0.045, 0.115, 0.065), roughness=0.86)
    _author_mesh_prim(
        stage,
        f"{prim_path}/TreeTrunks",
        np.concatenate(trunk_v, axis=0),
        np.concatenate(trunk_f, axis=0),
        display_color=(0.14, 0.09, 0.06),
        material=bark_mat,
    )
    _author_mesh_prim(
        stage,
        f"{prim_path}/TreeFoliage",
        np.concatenate(fol_v, axis=0),
        np.concatenate(fol_f, axis=0),
        display_color=(0.045, 0.115, 0.065),
        material=foliage_mat,
    )
    _author_mesh_prim(
        stage,
        f"{prim_path}/TreeSnow",
        np.concatenate(tsnow_v, axis=0),
        np.concatenate(tsnow_f, axis=0),
        display_color=SNOW_COLOR,
        material=snow_mat,
    )

    # Half-buried weathered granite boulders nestled along the snowdrifts.
    rock_placements = [
        (-2.2, -2.15, (0.32, 0.24, 0.18)),
        (-2.9, 2.35, (0.38, 0.28, 0.22)),
        (-0.4, -2.55, (0.26, 0.22, 0.15)),
        (-0.9, 2.65, (0.30, 0.24, 0.17)),
        (-4.4, -3.5, (0.55, 0.42, 0.30)),
        (-4.8, 3.8, (0.50, 0.38, 0.28)),
        (-5.8, -0.6, (0.42, 0.34, 0.24)),
        (-6.2, 2.1, (0.48, 0.36, 0.26)),
    ]
    rock_v, rock_f, rock_off = [], [], 0
    for idx_r, (rx, ry, rdim) in enumerate(rock_placements):
        gz = float(
            snow_terrain_height(
                np.array(rx),
                np.array(ry),
                half_extent_x=hx,
                half_extent_y=hy,
                snow_thickness=cfg.snow_thickness,
            )
        )
        rv, rf = _build_boulder_geometry(rx, ry, gz, rdim, seed=503 + idx_r * 29)
        rock_off = _append_mesh_chunk(rock_v, rock_f, rock_off, rv, rf)

    rock_mat = _simple_mat(f"{prim_path}/GraniteMaterial", (0.26, 0.29, 0.33), roughness=0.88)
    rock_verts_all = np.concatenate(rock_v, axis=0)
    rock_faces_all = np.concatenate(rock_f, axis=0)
    rock_normals = np.zeros_like(rock_verts_all, dtype=np.float64)
    tri_v0 = rock_verts_all[rock_faces_all[:, 0]]
    tri_v1 = rock_verts_all[rock_faces_all[:, 1]]
    tri_v2 = rock_verts_all[rock_faces_all[:, 2]]
    fn = np.cross(tri_v1 - tri_v0, tri_v2 - tri_v0)
    for corner in range(3):
        np.add.at(rock_normals, rock_faces_all[:, corner], fn)
    rn_len = np.linalg.norm(rock_normals, axis=-1, keepdims=True)
    rock_normals = np.divide(rock_normals, np.maximum(rn_len, 1e-8))
    _author_mesh_prim(
        stage,
        f"{prim_path}/Boulders",
        rock_verts_all,
        rock_faces_all,
        normals=rock_normals.astype(np.float32),
        display_color=(0.26, 0.29, 0.33),
        material=rock_mat,
    )
    return xform.GetPrim()


@configclass
class SnowTerrainCfg(SpawnerCfg):
    """Configuration for spawning the visual-only winter alpine terrain surrounding the snow plot."""

    func: Any = spawn_snow_terrain
    bed_half_extent: float = DEFAULT_BED_HALF_EXTENT
    bed_half_extent_x: float | None = None
    bed_half_extent_y: float | None = None
    snow_thickness: float = DEFAULT_SNOW_THICKNESS
    terrain_extent: float = 34.0
    grid_resolution: int = 160
    copy_from_source: bool = False


@dataclass(frozen=True)
class ChoreographyCfg:
    """Timing and amplitude parameters for the snow-angel choreography."""

    settle_s: float = 0.25
    sweep_cycles: int = 3
    sweep_period_s: float = 2.6
    hold_s: float = 2.0
    continuous: bool = False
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
    if cfg.continuous:
        cycle_idx = int(t_sweep // cfg.sweep_period_s) + 1
        progress = (t_sweep % cfg.sweep_period_s) / cfg.sweep_period_s if cfg.sweep_period_s > 0.0 else 0.0
        return ChoreographyStatus(phase="sweep", cycle_index=cycle_idx, cycle_count=0, progress=progress)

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

    def _initialize_snow_hardening_state(self) -> None:
        """Seed particle_Jp below 1.0 so Newton Cam-Clay hardening starts with cohesive yield strength."""
        candidates = [self._backend.state_0, self._backend.state_1, self._mpm_entry_state()]
        seen: set[int] = set()
        for state in candidates:
            if state is None or id(state) in seen:
                continue
            seen.add(id(state))
            mpm_state = getattr(state, "mpm", None)
            jp = getattr(mpm_state, "particle_Jp", None)
            if jp is not None:
                jp.fill_(SNOW_INITIAL_JP)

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
        """Project any particles overlapping the robot at spawn, snapshot pristine snow, and enable sleeping."""
        if self._solver is not None and hasattr(self._solver, "project_outside"):
            mpm_state = self._mpm_entry_state()
            if mpm_state is not None:
                self._solver.project_outside(mpm_state, mpm_state, 1.0 / FPS)
                for candidate in (self._backend.state_0, self._backend.state_1):
                    if candidate is not None and getattr(candidate, "particle_q", None) is not None:
                        candidate.particle_q.assign(mpm_state.particle_q)
                if getattr(self._solver, "grains", None) is not None and hasattr(self._solver, "_resample_snow_grains"):
                    self._solver._resample_snow_grains(mpm_state)
        state_0 = self._backend.state_0
        if state_0 is not None and getattr(state_0, "particle_q", None) is not None:
            self._initial_particle_q = self._clone_array(state_0.particle_q)
        self._initialize_snow_hardening_state()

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
        headroom_factor: float = 1.85,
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

    def recover_from_overflow(self, exc: RuntimeError) -> bool:
        """Expand bounded working-set capacity if ``exc`` is an MPM working-set overflow error."""
        if not self._adaptive_enabled or self._solver is None:
            return False
        current_cap = getattr(self._solver, "particle_working_set_capacity", None)
        if current_cap is None:
            return False
        match = _OVERFLOW_RE.search(str(exc))
        if match is None:
            return False
        required = int(match.group(1))
        new_cap = self._round_capacity(int(math.ceil(required * 1.35)))
        if new_cap <= current_cap:
            return False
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
            if self.recover_from_overflow(exc):
                return True
            raise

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
        self._initialize_snow_hardening_state()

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
        "--particles_per_cell",
        "--particles-per-cell",
        "--ppc",
        dest="particles_per_cell",
        type=float,
        default=DEFAULT_PARTICLES_PER_CELL,
        help=(
            "Physics particles per voxel axis (ppc^3 per cell); higher values produce smaller, finer snow "
            f"particles. Defaults to {DEFAULT_PARTICLES_PER_CELL:g}."
        ),
    )
    parser.add_argument(
        "--collider_basis",
        "--collider-basis",
        dest="collider_basis",
        type=str,
        default=DEFAULT_COLLIDER_BASIS,
        help=f"Implicit-MPM collider basis (e.g. pic256, Q1). Defaults to {DEFAULT_COLLIDER_BASIS!r}.",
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
        default=None,
        help="Optional square snow-bed half-extent [m] overriding both X and Y extents.",
    )
    parser.add_argument(
        "--bed_half_extent_x",
        "--bed-half-extent-x",
        dest="bed_half_extent_x",
        type=float,
        default=DEFAULT_BED_HALF_EXTENT_X,
        help=f"Half-length (head-to-feet X axis) of the snow bed [m]. Defaults to {DEFAULT_BED_HALF_EXTENT_X:g}.",
    )
    parser.add_argument(
        "--bed_half_extent_y",
        "--bed-half-extent-y",
        dest="bed_half_extent_y",
        type=float,
        default=DEFAULT_BED_HALF_EXTENT_Y,
        help=f"Half-width (wingspan Y axis) of the snow bed [m]. Defaults to {DEFAULT_BED_HALF_EXTENT_Y:g}.",
    )
    parser.add_argument(
        "--sweep_cycles",
        "--sweep-cycles",
        dest="sweep_cycles",
        type=int,
        default=0,
        help="Number of snow-angel sweep cycles (0 loops continuously without stopping).",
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
        "--render_mode",
        "--render-mode",
        dest="render_mode",
        type=str,
        choices=("surface", "grains", "particles"),
        default=DEFAULT_RENDER_MODE,
        help=(
            "Snow visualization mode: 'surface' reconstructs a continuous anisotropic GPU snow mesh, "
            "'grains' advects upsampled passive snow spheres, and 'particles' renders raw MPM particles. "
            f"Defaults to '{DEFAULT_RENDER_MODE}'."
        ),
    )
    parser.add_argument(
        "--surface_voxel_size",
        "--surface-voxel-size",
        dest="surface_voxel_size",
        type=float,
        default=DEFAULT_SURFACE_VOXEL_SIZE,
        help=f"Voxel size [m] for GPU snow surface reconstruction. Defaults to {DEFAULT_SURFACE_VOXEL_SIZE:g}.",
    )
    parser.add_argument(
        "--grains_per_particle",
        "--grains-per-particle",
        dest="grains_per_particle",
        type=int,
        default=DEFAULT_GRAINS_PER_PARTICLE,
        help=(
            "Passive visual snow grains advected per MPM particle when --render_mode=grains. "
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
    parser.add_argument(
        "--video_path",
        "--video-path",
        dest="video_path",
        type=str,
        default=None,
        help="Optional MP4 file path to record via ffmpeg from the active visualizer.",
    )
    parser.add_argument(
        "--video_fps",
        "--video-fps",
        dest="video_fps",
        type=int,
        default=30,
        help="Output frame rate (FPS) when --video_path is set.",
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
    """Organic 3D-ball grain sampling inside each particle's support sphere.

    Uniform rejection-free spherical sampling avoids regular Cartesian lattice rows while
    keeping every grain inside ``||offset|| <= r`` so waking sleeping snow never pops.
    """
    pid, k = wp.tid()
    rng = wp.rand_init(pid * 2654435761 + k * 97531 + 1337)
    u = wp.randf(rng) * 2.0 - 1.0
    theta = wp.randf(rng) * 6.283185307
    rad = wp.pow(wp.randf(rng), 1.0 / 3.0) * (0.98 * radii[pid])
    s = wp.sqrt(wp.max(0.0, 1.0 - u * u))
    offset = wp.vec3(s * wp.cos(theta), s * wp.sin(theta), u) * rad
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
    """Flatten per-particle snow grains with multi-scale organic radii into GPU render buffers."""
    i, j = wp.tid()
    k = grains.shape[1]
    index = i * k + j
    points[index] = grains[i, j]
    # Multi-scale radius distribution blends fine crystals with softer overlapping puffs so
    # undisturbed powder has no uniform polka-dot pattern or dark inter-sphere pinholes.
    radius_scale = wp.pow(1.0 / float(k), 1.0 / 3.0)
    rng = wp.rand_init(index * 747796405 + 2891336453)
    size_jitter = 0.80 + 0.50 * wp.pow(wp.randf(rng), 1.2)
    r = radius_overlap * size_jitter * radii[i] * radius_scale
    result_radii[index] = r
    widths[index] = 2.0 * r
    shade = 0.96 + 0.04 * wp.randf(rng)
    # Subtle snow-crystal glint on a small fraction of grains.
    if wp.randf(rng) > 0.93:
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
    mdl_shader.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.99, 0.995, 1.0))
    mdl_shader.CreateInput("diffuse_reflection_roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    mdl_shader.CreateInput("metalness", Sdf.ValueTypeNames.Float).Set(0.0)
    mdl_shader.CreateInput("specular_reflection_weight", Sdf.ValueTypeNames.Float).Set(0.10)
    mdl_shader.CreateInput("specular_reflection_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.98, 0.995, 1.0))
    mdl_shader.CreateInput("specular_reflection_roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    mdl_shader.CreateInput("specular_reflection_ior", Sdf.ValueTypeNames.Float).Set(1.31)
    mdl_shader.CreateInput("subsurface_weight", Sdf.ValueTypeNames.Float).Set(0.88)
    mdl_shader.CreateInput("subsurface_transmission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.96, 0.985, 1.0))
    mdl_shader.CreateInput("subsurface_scattering_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.76, 0.89, 1.0))
    mdl_shader.CreateInput("subsurface_scale", Sdf.ValueTypeNames.Float).Set(0.048)
    mdl_shader.CreateInput("subsurface_anisotropy", Sdf.ValueTypeNames.Float).Set(0.50)
    mdl_shader.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).Set(0.08)
    mdl_shader.CreateInput("coat_roughness", Sdf.ValueTypeNames.Float).Set(0.12)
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
        radius_overlap: float = 1.62,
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


class SnowSurfaceRenderer:
    """GPU anisotropic particle-surface reconstruction for powdery continuous snow in GL and OVRTX."""

    def __init__(
        self,
        *,
        backend: Any,
        mpm_solver: Any,
        particle_spacing: float,
        surface_voxel_size: float = DEFAULT_SURFACE_VOXEL_SIZE,
        use_cuda_graph: bool = True,
    ) -> None:
        self._model = backend.model
        self._state = backend.state_0
        self._solver = mpm_solver
        self.surface_voxel_size = float(surface_voxel_size)
        kernel_radius = max(2.4 * float(particle_spacing), 1.5 * self.surface_voxel_size)
        self._surface = mpm_solver.create_particle_surface(
            voxel_size=self.surface_voxel_size,
            max_grid_cells=6_000_000,
            kernel_radius=kernel_radius,
            threshold=0.30,
            anisotropic=True,
            kernel_scale=0.55,
            anisotropy_ratio=6.0,
            anisotropy_scale=1.35,
            anisotropy_min_neighbors=6,
            anisotropy_binning=True,
            anisotropy_strength=0.80,
            field_smooth_iterations=0,
            mesh_smooth_iterations=0,
        )
        device = self._model.device
        self._empty_points = wp.empty(0, dtype=wp.vec3, device=device)
        self._empty_indices = wp.empty(0, dtype=wp.int32, device=device)
        self._empty_normals = wp.empty(0, dtype=wp.vec3, device=device)
        self._face_counts_buf = wp.full(512_000, 3, dtype=wp.int32, device=device)

        self._surface_mesh = None
        self._surface_graph = None
        self.points = self._empty_points
        self.indices = self._empty_indices
        self.normals = self._empty_normals
        self.face_counts = self._face_counts_buf[:0]
        self.triangle_count = 0
        self.hidden = True

        if use_cuda_graph and device.is_cuda:
            self._surface_mesh = self._extract()
            with wp.ScopedCapture(device=device) as capture:
                self._surface_mesh = self._extract()
            self._surface_graph = capture.graph
        self.update()

    def _extract(self):
        return self._solver.extract_particle_surface(
            self._state,
            self._surface,
            compute_normals=True,
        )

    def update(self) -> int:
        """Reconstruct the snow surface mesh on GPU and return its triangle count."""
        if self._surface_graph is None:
            self._surface_mesh = self._extract()
        else:
            wp.capture_launch(self._surface_graph)
        verts, indices, normals = self._surface_mesh.to_arrays()
        if verts is None or verts.shape[0] == 0 or indices is None or indices.shape[0] == 0:
            self.points = self._empty_points
            self.indices = self._empty_indices
            self.normals = self._empty_normals
            self.face_counts = self._face_counts_buf[:0]
            self.triangle_count = 0
            self.hidden = True
            return 0
        tri_count = int(indices.shape[0] // 3)
        if tri_count > self._face_counts_buf.shape[0]:
            self._face_counts_buf = wp.full(int(tri_count * 1.25), 3, dtype=wp.int32, device=self._model.device)
        self.points = verts
        self.indices = indices.view(wp.int32)
        self.normals = normals
        self.face_counts = self._face_counts_buf[:tri_count]
        self.triangle_count = tri_count
        self.hidden = False
        return tri_count

    def draw_gl(self, viewer: Any) -> None:
        """Publish the snow surface mesh to Newton's OpenGL viewer on GPU."""
        self.update()
        viewer.log_mesh(
            "/snow_surface",
            self.points,
            self.indices,
            normals=self.normals,
            hidden=self.hidden,
            backface_culling=False,
            color=SNOW_COLOR,
            roughness=0.90,
            metallic=0.0,
            dynamic=True,
        )


def _make_snow_visualizer_cls():
    """Build a NewtonGLVisualizer subclass that publishes GPU snow surfaces or grains to GL and OVRTX."""
    from builtins import ExceptionGroup

    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizer

    class _SnowAngelGLVisualizer(NewtonGLVisualizer):
        surface_renderer: SnowSurfaceRenderer | None = None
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
            if self.surface_renderer is not None:
                self.surface_renderer.draw_gl(self._viewer)
            elif self.grain_renderer is not None:
                self.grain_renderer.draw_gl(self._viewer)
            return state

        def _update_snow_geometry(self, renderer) -> None:
            if self.surface_renderer is not None:
                self._update_snow_surface_rtx(renderer)
            elif self.grain_renderer is not None:
                self._update_snow_grains_rtx(renderer)

        def _update_snow_surface_rtx(self, renderer) -> None:
            import ovstage
            from isaaclab_ov.renderers.ovrtx_renderer import points_tensor_from_warp
            from ovrtx import DataAccess, Semantic

            from pxr import Sdf, Usd, UsdGeom, UsdShade

            surf = self.surface_renderer
            assert surf is not None
            surf.update()
            queries = self._snow_queries.setdefault(renderer, {})
            errors = renderer.drain_pending_renders()
            if errors:
                raise ExceptionGroup("RTX renders failed before snow surface update", errors)

            root = f"/SnowAngelSurface_{id(self)}"
            mesh_path = f"{root}/Surface"
            if not queries:
                stage = Usd.Stage.CreateInMemory()
                stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Snow").GetPrim())
                mesh = UsdGeom.Mesh.Define(stage, "/Snow/Surface")
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("omni:scenePartition", Sdf.ValueTypeNames.Token).Set("viewer")
                mesh.CreatePointsAttr(surf.points.numpy())
                mesh.CreateNormalsAttr(surf.normals.numpy())
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mesh.CreateFaceVertexIndicesAttr(surf.indices.numpy())
                mesh.CreateFaceVertexCountsAttr(surf.face_counts.numpy())
                mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                mesh.CreateDoubleSidedAttr(True)
                material = _create_snow_material(stage, "/Snow/Surface/Material")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
                usd = stage.GetRootLayer().ExportToString()
                renderer.geometry_resources.callback(self._snow_queries.pop, renderer, None)
                if renderer._use_ovstage:
                    reference = ovstage.population.add_usd_reference_from_string(renderer.scene.stage, usd, root)
                    renderer.geometry_resources.callback(renderer._remove_usd_reference, reference)
                    ovstage.population.apply_usd_changes(renderer.scene.stage, ordinal=renderer.scene.ordinal)
                    queries[mesh_path] = renderer.geometry_resources.enter_context(renderer.scene.query([mesh_path]))
                else:
                    reference = renderer.backend.renderer.add_usd_reference_from_string(usd, root)
                    renderer.geometry_resources.callback(renderer.backend.renderer.remove_usd, reference)
                    queries[mesh_path] = None

            stream = wp.get_stream(surf._model.device).cuda_stream or 1
            attributes = {
                "points": surf.points,
                "normals": surf.normals,
                "faceVertexIndices": surf.indices,
                "faceVertexCounts": surf.face_counts,
            }
            for attr_name, values in attributes.items():
                if renderer._use_ovstage:
                    semantic = {
                        "points": ovstage.AttributeSemantic.POINT,
                        "normals": ovstage.AttributeSemantic.NORMAL,
                    }.get(attr_name, ovstage.AttributeSemantic.NONE)
                    tensor = points_tensor_from_warp(values) if attr_name in ("points", "normals") else values
                    renderer.scene.stage.write_attribute(
                        queries[mesh_path],
                        attr_name,
                        ordinal=renderer.scene.ordinal,
                        tensors=[tensor],
                        is_array=True,
                        semantic=semantic,
                        cuda_stream=stream,
                    ).wait()
                else:
                    renderer.backend.renderer.write_array_attribute(
                        [mesh_path], attr_name, [values], data_access=DataAccess.ASYNC, cuda_stream=stream
                    )
            token = "invisible" if surf.hidden else "inherited"
            if renderer._use_ovstage:
                renderer.scene.stage.write_attribute(
                    queries[mesh_path],
                    "visibility",
                    ordinal=renderer.scene.ordinal,
                    tensors=np.array([renderer.scene.paths.intern_token(token).raw_id], dtype=np.uint64),
                    is_array=False,
                    semantic=ovstage.AttributeSemantic.TOKEN_ID,
                ).wait()
            else:
                renderer.backend.renderer.write_attribute(
                    [mesh_path], "visibility", [token], semantic=Semantic.TOKEN_STRING
                )

        def _update_snow_grains_rtx(self, renderer) -> None:
            import ovstage
            from isaaclab_ov.stage import OVSTAGE_POINT_DTYPE
            from ovrtx import DataAccess

            from pxr import Usd, UsdGeom, UsdShade

            assert self.grain_renderer is not None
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


def _enable_visual_mesh_mpm_colliders(
    model: Any,
    *,
    body_substring: str = "Robot",
    collider_margin: float = 0.010,
    collider_friction: float = 0.02,
) -> tuple[int, int]:
    """Configure watertight MPM particle colliders on matching robot bodies.

    Uses the robot's built-in watertight primitive and convex collision shapes
    (``ShapeFlags.COLLIDE_SHAPES``) wherever present so non-manifold CAD visual shells
    on the ankles, wrists, and fingers never invert SDF signs or snag snow particles.
    For joint-filler links without built-in collision proxies (e.g. elbow, hip_roll,
    shoulder_roll, wrist_pitch), enables their visual mesh if closed; skips open/cosmetic
    hand shells entirely. Leaves ``ShapeFlags.COLLIDE_SHAPES`` and ``ShapeFlags.VISIBLE``
    untouched.
    """
    import newton

    flags = model.shape_flags.numpy().copy()
    types = model.shape_type.numpy()
    bodies = model.shape_body.numpy()
    margins = model.shape_margin.numpy().copy()
    mus = model.shape_material_mu.numpy().copy()

    vis_flag = int(newton.ShapeFlags.VISIBLE)
    col_flag = int(newton.ShapeFlags.COLLIDE_SHAPES)
    col_part_flag = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    mesh_type = int(newton.GeoType.MESH)

    vis_mask = (flags & vis_flag) > 0
    col_mask = (flags & col_flag) > 0

    # Bodies that already ship watertight primitive / convex collision proxies.
    bodies_with_col: set[int] = set()
    for s in range(len(flags)):
        b = int(bodies[s])
        if b >= 0 and body_substring in model.body_label[b] and col_mask[s]:
            bodies_with_col.add(b)

    # Non-watertight cosmetic / open-shell links that should never collide via raw visual CAD meshes.
    skip_vis_substrings = (
        "cover",
        "sensor_frame",
        "wrist_yaw",
        "finger",
        "thumb",
        "pinky",
        "palm",
        "ankle_pitch",
        "head_pitch",
        "mount",
    )

    enabled = 0
    disabled = 0
    for s in range(len(flags)):
        b = int(bodies[s])
        if b < 0 or body_substring not in model.body_label[b]:
            continue
        bname = model.body_label[b].split("/")[-1]
        if b in bodies_with_col:
            if col_mask[s]:
                flags[s] |= col_part_flag
                margins[s] = collider_margin
                mus[s] = collider_friction
                enabled += 1
            elif (flags[s] & col_part_flag) > 0:
                flags[s] &= ~col_part_flag
                disabled += 1
        elif any(sub in bname for sub in skip_vis_substrings):
            if (flags[s] & col_part_flag) > 0:
                flags[s] &= ~col_part_flag
                disabled += 1
        elif vis_mask[s] and int(types[s]) == mesh_type:
            flags[s] |= col_part_flag
            margins[s] = collider_margin
            mus[s] = collider_friction
            enabled += 1
        elif (flags[s] & col_part_flag) > 0:
            flags[s] &= ~col_part_flag
            disabled += 1

    model.shape_flags.assign(flags)
    model.shape_margin.assign(margins)
    model.shape_material_mu.assign(mus)
    return enabled, disabled


def _make_mpm_solver_cfg(
    *,
    voxel_size: float,
    adaptive_enabled: bool,
    grains_per_particle: int = DEFAULT_GRAINS_PER_PARTICLE,
    collider_basis: str = DEFAULT_COLLIDER_BASIS,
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
        "max_active_cell_count": 1 << 17,
        "max_leaf_node_count": 1 << 14,
        "max_lower_node_count": 1 << 10,
        "max_upper_node_count": 1 << 8,
        "max_iterations": 72,
        "tolerance": 1.0e-4,
        "solver": "auto",
        "warmstart_mode": "auto",
        "transfer_scheme": "apic",
        "integration_scheme": "pic",
        "strain_basis": "P0",
        "velocity_basis": "Q1",
        "collider_basis": collider_basis,
        "collider_normal_from_sdf_gradient": True,
        "collider_velocity_mode": "forward",
        "air_drag": 0.005,
        "critical_fraction": 0.0,
        "project_outside_colliders": False,
        "separate_worlds": True,
    }

    # Always use the custom builder subclass so visual-mesh MPM colliders and initial Jp
    # reset semantics are preserved regardless of adaptive-MPM or render-grain flags.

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
            self.project_outside(state_out, state_out, dt)
            if self.grains is not None:
                self.update_particle_frames(self._grain_previous, state_out, dt)
                self.update_render_grains(self._grain_previous, state_out, self.grains, dt)

        def reset(self, state, world_mask=None, flags=None):
            super().reset(state, world_mask=world_mask, flags=flags)
            if flags is not None and not (flags & (StateFlags.PARTICLE_Q | StateFlags.PARTICLE_QD)):
                return
            mpm_state = getattr(state, "mpm", None)
            jp = getattr(mpm_state, "particle_Jp", None)
            if jp is not None:
                jp.fill_(SNOW_INITIAL_JP)
            if self.grains is not None:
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
            enabled, disabled = _enable_visual_mesh_mpm_colliders(model)
            if enabled > 0:
                logger.info(
                    "Enabled %d visual-mesh robot colliders for MPM snow (replaced %d primitive proxies).",
                    enabled,
                    disabled,
                )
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

    render_mode = str(getattr(args_cli, "render_mode", DEFAULT_RENDER_MODE))
    grains_per_particle = max(0, int(args_cli.grains_per_particle)) if render_mode == "grains" else 0
    mpm_solver_cfg = _make_mpm_solver_cfg(
        voxel_size=args_cli.voxel_size,
        adaptive_enabled=adaptive_enabled,
        grains_per_particle=grains_per_particle,
        collider_basis=args_cli.collider_basis,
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
    show_raw_particles = render_mode == "particles"
    rtx_snow_settings = {
        "omni:rtx:rtpt:spp": ("Int", 6),
        "omni:rtx:rtpt:maxBounces": ("UInt", 12),
        "omni:rtx:rtpt:extraSpecularAndTransmissiveBounces": ("UInt", 4),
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
            load_visual_shapes=True,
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
    particles_per_cell = float(getattr(args_cli, "particles_per_cell", DEFAULT_PARTICLES_PER_CELL))
    snow_thickness = float(args_cli.snow_thickness)
    if getattr(args_cli, "bed_half_extent", None) is not None:
        half_extent_x = float(args_cli.bed_half_extent)
        half_extent_y = float(args_cli.bed_half_extent)
    else:
        half_extent_x = float(getattr(args_cli, "bed_half_extent_x", DEFAULT_BED_HALF_EXTENT_X))
        half_extent_y = float(getattr(args_cli, "bed_half_extent_y", DEFAULT_BED_HALF_EXTENT_Y))
    particle_spacing = voxel_size / particles_per_cell
    jitter_width = 1.0 * particle_spacing

    collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=particle_spacing, contact_gap=0.0),
    ]
    ground_collision_props = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        NewtonCollisionCfg(contact_margin=0.0, contact_gap=0.0),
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
    # with the lower half of the torso and limbs seated deeply into the snow bed while
    # keeping the upper profile clear so multi-cycle sweeps carve crisp wings without burial.
    robot_init_pos = (-0.08, 0.0, snow_thickness + 0.041)

    # Rotate logos upright around Z (x, y, z, w) so they face CAMERA_EYE cleanly along a shared baseline.
    _logo_yaw = math.radians(83.5)
    logo_rot_face_cam = (0.0, 0.0, math.sin(0.5 * _logo_yaw), math.cos(0.5 * _logo_yaw))
    _logo_bx, _logo_by = math.cos(_logo_yaw), math.sin(_logo_yaw)
    _logo_base_x = -half_extent_x - 0.32
    _il_x, _il_y = _logo_base_x - 0.28 * _logo_bx, -0.28 * _logo_by
    _nv_x, _nv_y = _logo_base_x + 0.78 * _logo_bx, 0.78 * _logo_by
    _il_z = (
        float(
            snow_terrain_height(
                np.array(_il_x),
                np.array(_il_y),
                half_extent_x=half_extent_x,
                half_extent_y=half_extent_y,
                snow_thickness=snow_thickness,
            )
        )
        - 0.004
    )
    _nv_z = (
        float(
            snow_terrain_height(
                np.array(_nv_x),
                np.array(_nv_y),
                half_extent_x=half_extent_x,
                half_extent_y=half_extent_y,
                snow_thickness=snow_thickness,
            )
        )
        - 0.004
    )

    @configclass
    class SnowAngelSceneCfg(InteractiveSceneCfg):
        """Coupled supine Agile One S, MPM snow bed, studio lighting, and 3D branding."""

        # Seamless rolling winter snowfield, snow-laden alpine evergreens, and boulders around the snow plot.
        winter_terrain = AssetBaseCfg(
            prim_path="/World/SnowTerrain",
            spawn=SnowTerrainCfg(
                bed_half_extent=half_extent_y,
                bed_half_extent_x=half_extent_x,
                bed_half_extent_y=half_extent_y,
                snow_thickness=snow_thickness,
            ),
        )

        # Invisible kinematic collider slab supporting both the robot and the MPM snow bed
        # (SnowGround renders the powdery OmniSurface floor beneath deep carved trenches).
        mpm_ground = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/MPMGround",
            spawn=sim_utils.CuboidCfg(
                visible=False,
                size=(2.0 * half_extent_x + 0.24, 2.0 * half_extent_y + 0.24, 0.10),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(
                    rigid_body_enabled=True,
                    kinematic_enabled=True,
                ),
                collision_props=ground_collision_props,
                physics_material=UsdPhysicsRigidBodyMaterialCfg(
                    static_friction=0.85,
                    dynamic_friction=0.75,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.95, 0.97, 1.00),
                    roughness=0.92,
                    metallic=0.0,
                ),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        )

        # Invisible perimeter snowpack curbs hidden beneath the flush SnowTerrain rim so
        # non-cohesive powdery snow stays cleanly contained inside the dynamic plot.
        mpm_curb_nx = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/MPMGroundCurbNX",
            spawn=sim_utils.CuboidCfg(
                visible=False,
                size=(0.10, 2.0 * half_extent_y + 0.24, snow_thickness + 0.06),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=ground_collision_props,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(-half_extent_x - 0.05, 0.0, 0.5 * snow_thickness)),
        )
        mpm_curb_px = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/MPMGroundCurbPX",
            spawn=sim_utils.CuboidCfg(
                visible=False,
                size=(0.10, 2.0 * half_extent_y + 0.24, snow_thickness + 0.06),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=ground_collision_props,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(half_extent_x + 0.05, 0.0, 0.5 * snow_thickness)),
        )
        mpm_curb_ny = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/MPMGroundCurbNY",
            spawn=sim_utils.CuboidCfg(
                visible=False,
                size=(2.0 * half_extent_x + 0.04, 0.10, snow_thickness + 0.06),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=ground_collision_props,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -half_extent_y - 0.05, 0.5 * snow_thickness)),
        )
        mpm_curb_py = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/MPMGroundCurbPY",
            spawn=sim_utils.CuboidCfg(
                visible=False,
                size=(2.0 * half_extent_x + 0.04, 0.10, snow_thickness + 0.06),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=ground_collision_props,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, half_extent_y + 0.05, 0.5 * snow_thickness)),
        )

        # Low grazing winter sunlight (~21 deg elevation across the snow angel) casts crisp
        # icy-blue shadows inside the carved wing and leg ridges while keeping berms bright white.
        sun_light = AssetBaseCfg(
            prim_path="/World/SunLight",
            spawn=sim_utils.DistantLightCfg(
                intensity=5200.0,
                angle=1.2,
                color=(1.0, 0.96, 0.90),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.826175, 0.491058, -0.276220, 0.000000)),
        )

        # Cool wintry sky fill light to tint snow shadows icy blue without washing out trench relief.
        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=660.0,
                color=(0.58, 0.77, 1.00),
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

        # Implicit-MPM snow bed (hide raw physics spheres when surface mesh or passive grains are active).
        snow_bed = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/SnowBed",
            spawn=MPMGridCfg(
                visible=str(getattr(args_cli, "render_mode", DEFAULT_RENDER_MODE)) == "particles",
                lower=(-half_extent_x, -half_extent_y, 0.0),
                upper=(half_extent_x, half_extent_y, snow_thickness),
                voxel_size=voxel_size,
                particles_per_cell=particles_per_cell,
                particle_placement="cell_center",
                jitter=jitter_width,
                material=MPMParticleMaterialCfg(
                    density=SNOW_DENSITY,
                    young_modulus=1.1e5,
                    poisson_ratio=0.18,
                    friction=0.50,
                    damping=0.01,
                    yield_pressure=6.5e3,
                    tensile_yield_ratio=0.06,
                    yield_stress=0.0,
                    hardening=5.5,
                    hardening_rate=1.0,
                    softening_rate=3.0,
                    dilatancy=0.50,
                    viscosity=0.0,
                ),
                visual_color=SNOW_COLOR,
            ),
        )

        # Visual-only 3D IsaacLab3 wordmark crowning the snow rim behind the robot head.
        logo_isaaclab3 = AssetBaseCfg(
            prim_path="/World/Logos/IsaacLab3",
            spawn=LogoMeshCfg(part_name="IsaacLab3", scale=9.0),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(_il_x, _il_y, _il_z),
                rot=logo_rot_face_cam,
            ),
        )

        # Visual-only 3D NVIDIA Eye logo crowning the snow rim beside IsaacLab3.
        logo_nvidia = AssetBaseCfg(
            prim_path="/World/Logos/NVIDIAEye",
            spawn=LogoMeshCfg(part_name="NVIDIAEye", scale=8.5),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(_nv_x, _nv_y, _nv_z),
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
            surface_tris = state_box.get("surface_tris", 0)
            grain_count = state_box.get("grain_count", 0)
            if surface_tris > 0:
                imgui.text(f"Snow surface: {surface_tris:,} tris")
            elif grain_count > 0:
                imgui.text(f"Render grains: {grain_count:,} ({state_box.get('grains_per_particle', 1)}x)")

            if imgui.button("Reset Snow Angel"):
                state_box["reset_requested"] = True
            imgui.same_line()
            imgui.text("(or press R)")

        viz.register_ui_callback(_draw_panel, position="side")


def _attach_snow_renderer(
    sim: Any,
    *,
    backend: Any,
    mpm_solver: Any,
    args_cli: argparse.Namespace,
) -> tuple[SnowSurfaceRenderer | None, SnowGrainRenderer | None]:
    """Instantiate and bind the requested GPU snow surface or grain renderer to active visualizers."""
    render_mode = str(getattr(args_cli, "render_mode", DEFAULT_RENDER_MODE))
    if mpm_solver is None:
        return None, None
    visualizers = getattr(sim, "visualizers", ())
    if render_mode == "surface" and visualizers:
        particle_spacing = float(args_cli.voxel_size) / float(args_cli.particles_per_cell)
        surface_renderer = SnowSurfaceRenderer(
            backend=backend,
            mpm_solver=mpm_solver,
            particle_spacing=particle_spacing,
            surface_voxel_size=float(args_cli.surface_voxel_size),
            use_cuda_graph=not args_cli.disable_cuda_graph,
        )
        for viz in visualizers:
            if hasattr(viz, "surface_renderer"):
                viz.surface_renderer = surface_renderer
        return surface_renderer, None
    if render_mode == "grains" and getattr(mpm_solver, "grains", None) is not None:
        grain_renderer = SnowGrainRenderer(model=backend.model, mpm_solver=mpm_solver)
        for viz in visualizers:
            if hasattr(viz, "grain_renderer"):
                viz.grain_renderer = grain_renderer
        return None, grain_renderer
    return None, None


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

    sweep_cycles = int(args_cli.sweep_cycles)
    choreo_cfg = ChoreographyCfg(
        sweep_cycles=max(1, sweep_cycles),
        continuous=sweep_cycles <= 0,
    )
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

        render_mode = str(getattr(args_cli, "render_mode", DEFAULT_RENDER_MODE))
        surface_renderer, grain_renderer = _attach_snow_renderer(
            sim,
            backend=backend,
            mpm_solver=mpm_solver,
            args_cli=args_cli,
        )

        ui_state: dict[str, Any] = {
            "status": choreography_status(0.0, choreo_cfg),
            "stats": controller.get_stats(),
            "surface_tris": surface_renderer.triangle_count if surface_renderer is not None else 0,
            "grain_count": grain_renderer.total_grains if grain_renderer is not None else 0,
            "grains_per_particle": grain_renderer.grains_per_particle if grain_renderer is not None else 0,
            "reset_requested": False,
        }
        _register_ui_controls(sim, ui_state)

        logger.info(
            "Christmas snow-angel demo ready: robot=%s, particles=%d, render_mode=%s, surface_tris=%d, "
            "render_grains=%d (%dx), voxel=%.3f m, adaptive_mpm=%s, cuda_graph=%s.",
            robot_path.name,
            total_particles,
            render_mode,
            ui_state["surface_tris"],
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
        video_path = Path(args_cli.video_path).expanduser().resolve() if args_cli.video_path else None
        video_fps = max(1, int(args_cli.video_fps))
        video_every = max(1, round(FPS / float(video_fps)))
        ffmpeg_proc: subprocess.Popen[bytes] | None = None
        video_frames_written = 0
        if video_path is not None:
            if shutil.which("ffmpeg") is None:
                raise RuntimeError("--video_path requires `ffmpeg` on PATH.")
            video_path.parent.mkdir(parents=True, exist_ok=True)

        def _perform_live_reset() -> None:
            nonlocal sim_time
            backend.invalidate_graph()
            _reset_robot_supine(robot, joint_lookup, target_buf, zero_vel_buf)
            scene.write_data_to_sim()
            backend.forward()
            controller.reset_snow()
            if surface_renderer is not None:
                ui_state["surface_tris"] = surface_renderer.update()
            elif grain_renderer is not None:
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

                try:
                    sim.step(render=False)
                    controller.check_and_recover_overflow()
                except RuntimeError as exc:
                    if not controller.recover_from_overflow(exc):
                        raise
                    sim.step(render=False)
                scene.update(sim_dt)

                sim_time += sim_dt
                step_count += 1

                ui_state["status"] = choreography_status(sim_time, choreo_cfg)
                if step_count % 15 == 0:
                    ui_state["stats"] = controller.get_stats()
                    if surface_renderer is not None:
                        ui_state["surface_tris"] = surface_renderer.triangle_count

                if sim.is_rendering:
                    sim.render()

                want_png = capture_dir is not None and (step_count == 1 or step_count % capture_every == 0)
                want_video = video_path is not None and (step_count == 1 or step_count % video_every == 0)
                if want_png or want_video:
                    for viz in getattr(sim, "visualizers", ()):
                        if hasattr(viz, "render_rgb_array"):
                            rgb = viz.render_rgb_array()
                            if rgb is not None:
                                frame = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
                                if want_png and capture_dir is not None:
                                    from PIL import Image

                                    out_path = capture_dir / f"frame_{step_count:04d}.png"
                                    Image.fromarray(frame).save(out_path)
                                if want_video and video_path is not None:
                                    if ffmpeg_proc is None:
                                        h, w = frame.shape[:2]
                                        ffmpeg_proc = subprocess.Popen(
                                            [
                                                "ffmpeg",
                                                "-y",
                                                "-f",
                                                "rawvideo",
                                                "-vcodec",
                                                "rawvideo",
                                                "-pix_fmt",
                                                "rgb24",
                                                "-s",
                                                f"{w}x{h}",
                                                "-r",
                                                str(video_fps),
                                                "-i",
                                                "-",
                                                "-an",
                                                "-c:v",
                                                "libx264",
                                                "-pix_fmt",
                                                "yuv420p",
                                                "-crf",
                                                "18",
                                                "-preset",
                                                "slow",
                                                "-movflags",
                                                "+faststart",
                                                str(video_path),
                                            ],
                                            stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.PIPE,
                                        )
                                    assert ffmpeg_proc.stdin is not None
                                    ffmpeg_proc.stdin.write(frame.tobytes())
                                    video_frames_written += 1
                            break

        if ffmpeg_proc is not None:
            if ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.close()
            stderr_out = ffmpeg_proc.stderr.read().decode("utf-8", errors="replace") if ffmpeg_proc.stderr else ""
            ret = ffmpeg_proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {ret}: {stderr_out[-400:]}")
            logger.info(
                "Saved %d-frame snow-angel video (%d FPS) to %s",
                video_frames_written,
                video_fps,
                video_path,
            )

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
