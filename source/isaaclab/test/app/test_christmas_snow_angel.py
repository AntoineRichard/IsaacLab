# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the Christmas Snow Angel demo assets, choreography, and runtime helpers."""

from __future__ import annotations

import importlib.util
import sys
import json
import math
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


def test_supine_orientation_is_unit_quaternion_face_up():
    """Supine root quaternion must be unit-length and rotate +X (robot face) to +Z (world up)."""
    demo = _load_demo_module()
    w, x, y, z = demo.SUPINE_ROOT_ROT
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    assert math.isclose(norm, 1.0, rel_tol=1e-6)
    # Rotating local +X = (1, 0, 0) by quaternion (w, x, y, z):
    # v_rot = (1 - 2(y^2 + z^2), 2(xy + wz), 2(xz - wy))
    face_world = (
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    )
    assert math.isclose(face_world[0], 0.0, abs_tol=1e-5)
    assert math.isclose(face_world[1], 0.0, abs_tol=1e-5)
    assert math.isclose(face_world[2], 1.0, abs_tol=1e-5)


def test_choreography_phase_progression():
    """Choreography transitions cleanly through settle -> sweep -> hold."""
    demo = _load_demo_module()
    cfg = demo.ChoreographyCfg(settle_s=1.0, sweep_cycles=3, sweep_period_s=2.0, hold_s=1.5)

    assert demo.choreography_status(0.0, cfg).phase == "settle"
    assert demo.choreography_status(0.5, cfg).phase == "settle"
    assert demo.choreography_status(1.0, cfg).phase == "sweep"
    assert demo.choreography_status(4.0, cfg).phase == "sweep"
    assert demo.choreography_status(6.99, cfg).phase == "sweep"
    assert demo.choreography_status(7.0, cfg).phase == "hold"
    assert demo.choreography_status(12.0, cfg).phase == "hold"


def test_choreography_joint_symmetry_limits_and_smoothness():
    """All choreography joint targets stay within URDF limits, mirror L/R, and vary smoothly."""
    demo = _load_demo_module()
    cfg = demo.ChoreographyCfg()
    total = cfg.total_duration_s + 1.0
    dt = 0.02
    n_steps = int(total / dt)

    prev = None
    max_arm_roll = 0.0
    max_hip_roll = 0.0
    for step in range(n_steps + 1):
        t = step * dt
        targets = demo.snow_angel_joint_targets(t, cfg)
        for name, val in targets.items():
            assert math.isfinite(val), f"{name} non-finite at t={t}"
            lo, hi = demo.AGILE_ONE_JOINT_LIMITS[name]
            assert lo <= val <= hi, f"{name}={val:.3f} outside [{lo}, {hi}] at t={t:.2f}"

        # Mirror symmetry for left/right roll joints; identical sign for elbows.
        assert math.isclose(targets["left_shoulder_roll_joint"], -targets["right_shoulder_roll_joint"], abs_tol=1e-6)
        assert math.isclose(targets["left_hip_roll_joint"], -targets["right_hip_roll_joint"], abs_tol=1e-6)
        assert math.isclose(targets["left_elbow_joint"], targets["right_elbow_joint"], abs_tol=1e-6)

        max_arm_roll = max(max_arm_roll, targets["left_shoulder_roll_joint"])
        max_hip_roll = max(max_hip_roll, targets["left_hip_roll_joint"])

        if prev is not None:
            for name, val in targets.items():
                # No discontinuous jumps: max angular speed <= 5 rad/s.
                assert abs(val - prev[name]) / dt < 5.0, f"Discontinuity on {name} at t={t:.2f}"
        prev = targets

    # Reaches full snow-angel wing and leg sweeps.
    assert max_arm_roll >= 2.0
    assert max_hip_roll >= 0.55

    # Settle and hold phases stay at supine rest pose.
    rest_start = demo.snow_angel_joint_targets(0.0, cfg)
    rest_end = demo.snow_angel_joint_targets(cfg.total_duration_s + 0.5, cfg)
    for name, val in demo.SUPINE_REST_POSE.items():
        assert math.isclose(rest_start[name], val, abs_tol=1e-6)
        assert math.isclose(rest_end[name], val, abs_tol=1e-6)
