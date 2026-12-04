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
