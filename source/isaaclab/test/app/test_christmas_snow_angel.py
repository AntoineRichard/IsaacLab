# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the Christmas Snow Angel demo assets, choreography, and runtime helpers."""

from __future__ import annotations

import importlib.util
import sys
import json
from pathlib import Path

import numpy as np
import pytest

from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO_PATH = REPO_ROOT / "examples" / "demos" / "christmas_snow_angel.py"
LOGO_DIR = REPO_ROOT / "examples" / "assets" / "christmas_snow_angel"


def _load_demo_module():
    spec = importlib.util.spec_from_file_location("christmas_snow_angel_test_mod", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_logo_archive_integrity():
    """Extracted IL3 and NVIDIAEye meshes are watertight, finite, and keep approved colors."""
    meta_path = LOGO_DIR / "logos.json"
    archive_path = LOGO_DIR / "logos.npz"
    assert meta_path.is_file(), f"Missing logo manifest: {meta_path}"
    assert archive_path.is_file(), f"Missing logo archive: {archive_path}"

    meta = json.loads(meta_path.read_text())
    assert meta["source_artifact"] == "il3-matterhorn.glb"
    assert meta["source_sha256"] == "710b2ba3c370839e6675727935bbc9608a563362831dc122deb9c8f145d1d46b"

    parts = {part["name"]: (index, part) for index, part in enumerate(meta["parts"])}
    assert set(parts) == {"IL3", "NVIDIAEye"}

    expected_counts = {"IL3": (3270, 6528), "NVIDIAEye": (5164, 10344)}
    expected_colors = {"IL3": np.array([0.004, 0.004, 0.004]), "NVIDIAEye": np.array([0.181, 0.485, 0.0])}

    with np.load(archive_path, allow_pickle=False) as archive:
        for name, (index, part) in parts.items():
            verts = archive[f"vertices_{index}"]
            faces = archive[f"faces_{index}"]
            color = archive[f"color_{index}"]
            assert verts.shape == (expected_counts[name][0], 3)
            assert faces.shape == (expected_counts[name][1], 3)
            assert np.all(np.isfinite(verts))
            assert part["watertight"] is True
            # Recentered in XY, bottom resting at z = 0.
            assert np.allclose(0.5 * (verts[:, :2].min(axis=0) + verts[:, :2].max(axis=0)), 0.0, atol=1e-5)
            assert np.isclose(verts[:, 2].min(), 0.0, atol=1e-5)
            assert np.allclose(color, expected_colors[name], atol=1e-3)


def test_spawn_logo_mesh_is_visual_only():
    """Logo meshes author PreviewSurface visuals with zero collision or rigid-body APIs."""
    mod = _load_demo_module()
    meshes = mod.load_logo_meshes(LOGO_DIR)
    assert set(meshes) == {"IL3", "NVIDIAEye"}

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    for name in ("IL3", "NVIDIAEye"):
        prim_path = f"/World/{name}"
        cfg = mod.LogoMeshCfg(part_name=name, scale=10.0)
        prim = mod.spawn_logo_mesh(prim_path, cfg, translation=(0.0, 0.0, 0.1), stage=stage)
        assert prim.IsValid()
        mesh_prim = stage.GetPrimAtPath(f"{prim_path}/geometry")
        assert mesh_prim.IsValid()
        usd_mesh = UsdGeom.Mesh(mesh_prim)
        assert len(usd_mesh.GetPointsAttr().Get()) > 0
        assert len(usd_mesh.GetFaceVertexIndicesAttr().Get()) > 0
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not mesh_prim.HasAPI(UsdPhysics.CollisionAPI)
        binding = UsdShade.MaterialBindingAPI(mesh_prim).ComputeBoundMaterial()[0]
        assert binding.GetPrim().IsValid()
