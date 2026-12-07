# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the Christmas Snow Angel demo assets, choreography, and runtime helpers."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

pytestmark = pytest.mark.kitless

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO_PATH = REPO_ROOT / "examples" / "demos" / "christmas_snow_angel.py"
ASSETS_DIR = REPO_ROOT / "examples" / "assets" / "christmas_snow_angel"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("christmas_snow_angel_demo", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_logo_archive_integrity(demo):
    """Both snow-globe logo meshes must exist, match manifest metadata, and be bottom-grounded."""
    meta = json.loads((ASSETS_DIR / "logos.json").read_text(encoding="utf-8"))
    parts_by_name = {part["name"]: part for part in meta["parts"]}
    assert set(parts_by_name) == {"IsaacLab3", "NVIDIAEye"}

    meshes = demo.load_logo_meshes(ASSETS_DIR)
    assert set(meshes) == {"IsaacLab3", "NVIDIAEye"}

    for name, part in parts_by_name.items():
        verts = meshes[name]["vertices"]
        faces = meshes[name]["faces"]
        assert verts.shape == (part["vertices"], 3)
        assert faces.shape == (part["triangles"], 3)
        assert np.isfinite(verts).all()
        assert int(faces.min()) >= 0
        assert int(faces.max()) < len(verts)
        assert abs(float(verts[:, 2].min())) < 1e-6


def test_spawn_logo_mesh_is_visual_only(demo):
    """Spawned 3D logo prims must author visual meshes with (x, y, z, w) orientation and zero physics."""
    stage = Usd.Stage.CreateInMemory()
    yaw = math.radians(60.0)
    quat_xyzw = (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))

    il3_prim = demo.spawn_logo_mesh(
        "/World/Logos/IsaacLab3",
        demo.LogoMeshCfg(part_name="IsaacLab3", scale=10.0, asset_dir=ASSETS_DIR),
        translation=(0.1, -0.2, 0.14),
        orientation=quat_xyzw,
        stage=stage,
    )
    nv_prim = demo.spawn_logo_mesh(
        "/World/Logos/NVIDIAEye",
        demo.LogoMeshCfg(part_name="NVIDIAEye", scale=10.0, asset_dir=ASSETS_DIR, visible=False),
        translation=(0.1, 0.2, 0.14),
        stage=stage,
    )

    assert il3_prim.IsValid() and nv_prim.IsValid()
    assert stage.GetPrimAtPath("/World/Logos/IsaacLab3/geometry").IsA(UsdGeom.Mesh)
    assert stage.GetPrimAtPath("/World/Logos/NVIDIAEye/geometry").IsA(UsdGeom.Mesh)

    # Verify (x, y, z, w) -> Gf.Quatf(w, (x, y, z)) conversion.
    orient_attr = il3_prim.GetAttribute("xformOp:orient")
    authored_q = orient_attr.Get()
    assert isinstance(authored_q, Gf.Quatf)
    assert math.isclose(authored_q.GetReal(), quat_xyzw[3], abs_tol=1e-6)
    imag = authored_q.GetImaginary()
    assert math.isclose(imag[2], quat_xyzw[2], abs_tol=1e-6)

    # Verify visible=False is honored.
    assert UsdGeom.Imageable(nv_prim).ComputeVisibility() == UsdGeom.Tokens.invisible

    for prim in stage.Traverse():
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.HasAPI(UsdPhysics.ArticulationRootAPI)

    for path in ("/World/Logos/IsaacLab3/geometry", "/World/Logos/NVIDIAEye/geometry"):
        binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path))
        assert binding.GetDirectBinding().GetMaterial().GetPrim().IsValid()


def test_supine_orientation_is_unit_quaternion_face_up(demo):
    """SUPINE_ROOT_ROT (x, y, z, w) must be unit-length and map +X (face) -> +Z (up) and +Z (head) -> -X."""
    x, y, z, w = demo.SUPINE_ROOT_ROT
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    assert math.isclose(norm, 1.0, rel_tol=1e-6)

    # Rotation matrix for unit quaternion (x, y, z, w).
    r = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    assert np.allclose(r @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-6)
    assert np.allclose(r @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-6)
    assert np.allclose(r @ np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), atol=1e-6)


def test_choreography_phase_progression(demo):
    """Choreography must progress monotonically through settle -> sweep cycles -> hold."""
    cfg = demo.ChoreographyCfg(settle_s=1.0, sweep_cycles=3, sweep_period_s=2.4, hold_s=2.0)

    assert demo.choreography_status(0.0, cfg).phase == "settle"
    assert demo.choreography_status(0.99, cfg).phase == "settle"

    s1 = demo.choreography_status(1.1, cfg)
    assert s1.phase == "sweep" and s1.cycle_index == 1 and s1.cycle_count == 3

    s2 = demo.choreography_status(1.0 + 2.4 + 0.5, cfg)
    assert s2.phase == "sweep" and s2.cycle_index == 2

    s3 = demo.choreography_status(1.0 + 4.8 + 0.5, cfg)
    assert s3.phase == "sweep" and s3.cycle_index == 3

    hold = demo.choreography_status(1.0 + 3 * 2.4 + 0.25, cfg)
    assert hold.phase == "hold" and hold.cycle_index == 3

    cont_cfg = demo.ChoreographyCfg(settle_s=0.25, sweep_period_s=2.4, continuous=True)
    cont_late = demo.choreography_status(0.25 + 5.5 * 2.4, cont_cfg)
    assert cont_late.phase == "sweep" and cont_late.cycle_index == 6


def test_choreography_joint_symmetry_limits_and_smoothness(demo):
    """All commanded joint targets must stay inside Agile One S limits, mirror L/R, and vary smoothly."""
    cfg = demo.ChoreographyCfg()
    dt = 1.0 / 60.0
    times = np.arange(0.0, cfg.total_duration_s + 0.5, dt)

    prev = None
    max_arm_roll = 0.0
    max_hip_roll = 0.0
    for t in times:
        targets = demo.snow_angel_joint_targets(float(t), cfg)
        for jname, (lo, hi) in demo.AGILE_ONE_JOINT_LIMITS.items():
            val = targets[jname]
            assert lo <= val <= hi, f"{jname}={val:.3f} outside [{lo}, {hi}] at t={t:.2f}s"

        assert math.isclose(targets["left_shoulder_roll_joint"], -targets["right_shoulder_roll_joint"], abs_tol=1e-6)
        assert math.isclose(targets["left_hip_roll_joint"], -targets["right_hip_roll_joint"], abs_tol=1e-6)
        assert math.isclose(targets["left_elbow_joint"], targets["right_elbow_joint"], abs_tol=1e-6)

        max_arm_roll = max(max_arm_roll, targets["left_shoulder_roll_joint"])
        max_hip_roll = max(max_hip_roll, targets["left_hip_roll_joint"])

        if prev is not None:
            for jname, val in targets.items():
                vel = abs(val - prev[jname]) / dt
                assert vel < 6.0, f"Joint {jname} speed spike {vel:.2f} rad/s at t={t:.2f}s"
        prev = targets

    assert max_arm_roll > 2.2
    assert max_hip_roll > 0.65

    hold_targets = demo.snow_angel_joint_targets(cfg.total_duration_s + 1.0, cfg)
    assert hold_targets == demo.SUPINE_REST_POSE


def test_resolve_robot_asset_path_resolution_and_missing(demo, tmp_path, monkeypatch):
    """Asset resolution must honor explicit flags, env vars, and raise a clear error when missing."""
    monkeypatch.delenv("AGILE_ONE_USD", raising=False)
    monkeypatch.delenv("AGILE_ONE_URDF", raising=False)

    with pytest.raises(FileNotFoundError, match="--robot_usd"):
        demo.resolve_robot_asset_path(
            robot_usd=str(tmp_path / "missing.usda"),
            default_candidates=(),
        )

    usd_file = tmp_path / "hands_wuji.usda"
    urdf_file = tmp_path / "hands_wuji.urdf"
    usd_file.write_text("#usda 1.0\n", encoding="utf-8")
    urdf_file.write_text("<robot name='test'/>\n", encoding="utf-8")

    monkeypatch.setenv("AGILE_ONE_USD", str(usd_file))
    assert demo.resolve_robot_asset_path(default_candidates=()) == usd_file.resolve()

    monkeypatch.delenv("AGILE_ONE_USD", raising=False)
    assert demo.resolve_robot_asset_path(robot_urdf=str(urdf_file), default_candidates=()) == urdf_file.resolve()


def test_adaptive_mpm_mode_detection_and_fallback(demo, caplog):
    """Adaptive mode must auto-enable when supported, auto-fallback with a warning, and fail on conflicts."""
    assert demo.resolve_adaptive_mpm_mode(available=True, disable_flag=False, require_flag=False, reason="") is True
    assert demo.resolve_adaptive_mpm_mode(available=True, disable_flag=True, require_flag=False, reason="") is False

    with pytest.raises(ValueError, match="cannot both be set"):
        demo.resolve_adaptive_mpm_mode(available=True, disable_flag=True, require_flag=True, reason="")

    with caplog.at_level("WARNING"):
        enabled = demo.resolve_adaptive_mpm_mode(
            available=False,
            disable_flag=False,
            require_flag=False,
            reason="Newton PR #5217 missing",
        )
    assert enabled is False
    assert "falling back" in caplog.text.lower()

    with pytest.raises(RuntimeError, match="Newton PR #5217 missing"):
        demo.resolve_adaptive_mpm_mode(
            available=False,
            disable_flag=False,
            require_flag=True,
            reason="Newton PR #5217 missing",
        )


def test_adaptive_mpm_controller_coupled_lifecycle_reset_and_fallback(demo, monkeypatch):
    """Controller must cover coupled entry sync, tightening, overflow recovery, reset, and stock fallback."""

    class _FakeArray:
        def __init__(self, data: np.ndarray):
            self.data = np.array(data, copy=True)

        def numpy(self) -> np.ndarray:
            return self.data

        def assign(self, other: _FakeArray) -> None:
            self.data[...] = other.data

        def zero_(self) -> None:
            self.data.fill(0.0)

        def fill_(self, value: float) -> None:
            self.data.fill(value)

    class _FakeState:
        def __init__(self, n: int):
            self.particle_q = _FakeArray(np.arange(n * 3, dtype=np.float32).reshape(n, 3))
            self.particle_qd = _FakeArray(np.ones((n, 3), dtype=np.float32))
            self.mpm = SimpleNamespace(particle_Jp=_FakeArray(np.ones(n, dtype=np.float32)))

    class _FakeCoupler:
        def __init__(self, mpm_state: _FakeState):
            self.mpm_state = mpm_state
            self.sync_calls = 0

        def sync_entry_states(self, _state_0: Any) -> None:
            self.sync_calls += 1

        def entry_state(self, name: str) -> _FakeState:
            assert name == demo.SNOW_ENTRY
            return self.mpm_state

    class _FakeBackend:
        def __init__(self, n: int):
            self.state_0 = _FakeState(n)
            self.state_1 = _FakeState(n)
            self.solver = _FakeCoupler(_FakeState(n))
            self.invalidate_calls = 0

        def invalidate_graph(self) -> None:
            self.invalidate_calls += 1

    class _FakeMPMSolver:
        def __init__(self, n: int):
            self.sleeping_calls: list[dict] = []
            self.working_set_calls: list[int] = []
            self.particle_working_set_capacity: int | None = None
            self.particle_activity = _FakeArray(np.zeros(n, dtype=np.int8))
            self.overflow_error: RuntimeError | None = None

        def set_particle_sleeping(self, enable: bool = True, **kwargs) -> None:
            self.sleeping_calls.append({"enable": enable, **kwargs})

        def set_particle_working_set(self, state, *, particle_capacity: int, page_size: int = 0) -> None:
            assert state is not None
            self.working_set_calls.append(particle_capacity)
            self.particle_working_set_capacity = particle_capacity

        def check_particle_working_set_status(self) -> None:
            if self.overflow_error is not None:
                err = self.overflow_error
                self.overflow_error = None
                raise err

    reset_solver_calls: list[Any] = []
    monkeypatch.setattr(demo.wp, "clone", lambda arr: _FakeArray(arr.data))
    monkeypatch.setitem(
        sys.modules,
        "isaaclab_newton.physics.mpm_solver",
        SimpleNamespace(reset_mpm_solver_state=lambda b: reset_solver_calls.append(b)),
    )

    n_particles = 10_000
    backend = _FakeBackend(n_particles)
    solver = _FakeMPMSolver(n_particles)
    initial_q = backend.state_0.particle_q.data.copy()

    ctrl = demo.AdaptiveMPMController(
        backend=backend,
        mpm_solver=solver,
        total_particles=n_particles,
        adaptive_enabled=True,
    )
    ctrl.attach()
    assert np.allclose(backend.state_0.mpm.particle_Jp.data, demo.SNOW_INITIAL_JP)
    assert np.allclose(backend.solver.mpm_state.mpm.particle_Jp.data, demo.SNOW_INITIAL_JP)
    assert len(solver.sleeping_calls) == 1
    assert solver.sleeping_calls[0]["enable"] is True
    assert ctrl.check_and_recover_overflow() is False  # no working set installed yet

    # Reset before tightening must restore particles, solver history, and initial Jp without tightening.
    backend.state_0.particle_q.data += 2.0
    backend.state_0.mpm.particle_Jp.fill_(0.55)
    backend.solver.mpm_state.mpm.particle_Jp.fill_(0.55)
    ctrl.reset_snow()
    assert np.allclose(backend.state_0.particle_q.data, initial_q)
    assert np.allclose(backend.state_0.mpm.particle_Jp.data, demo.SNOW_INITIAL_JP)
    assert np.allclose(backend.solver.mpm_state.mpm.particle_Jp.data, demo.SNOW_INITIAL_JP)
    assert solver.working_set_calls == []

    # Simulate 25% active (awake + support), 75% sleeping -> tighten through coupled entry state.
    act = np.zeros(n_particles, dtype=np.int8)
    act[:2000] = 2
    act[2000:2500] = 1
    solver.particle_activity = _FakeArray(act)

    assert ctrl.maybe_tighten_working_set() is True
    assert ctrl.working_set_tightened is True
    assert backend.solver.sync_calls >= 1
    assert 3500 <= solver.particle_working_set_capacity < n_particles

    # Overflow recovery expands capacity and invalidates CUDA graph.
    solver.overflow_error = RuntimeError("Particle working set overflow: requires 6000 slots")
    assert ctrl.check_and_recover_overflow() is True
    assert solver.particle_working_set_capacity >= 6000

    # Non-overflow RuntimeError must propagate, not be swallowed.
    solver.overflow_error = RuntimeError("unrelated CUDA failure")
    with pytest.raises(RuntimeError, match="unrelated CUDA failure"):
        ctrl.check_and_recover_overflow()

    # Post-tightening live reset restores particles, zeroes velocities, clears history, expands working set.
    backend.state_0.particle_q.data += 5.0
    ctrl.reset_snow()
    assert np.allclose(backend.state_0.particle_q.data, initial_q)
    assert np.allclose(backend.state_0.particle_qd.data, 0.0)
    assert ctrl.working_set_tightened is False
    assert solver.particle_working_set_capacity == n_particles
    assert len(reset_solver_calls) == 2

    # Stock fallback (adaptive_enabled=False): attaches snapshot, skips sleeping/tightening, resets cleanly.
    stock_backend = _FakeBackend(n_particles)
    stock_ctrl = demo.AdaptiveMPMController(
        backend=stock_backend,
        mpm_solver=None,
        total_particles=n_particles,
        adaptive_enabled=False,
    )
    stock_ctrl.attach()
    assert stock_ctrl.maybe_tighten_working_set() is False
    assert stock_ctrl.check_and_recover_overflow() is False
    stock_backend.state_0.particle_q.data += 3.0
    stock_ctrl.reset_snow()
    assert np.allclose(stock_backend.state_0.particle_q.data, initial_q)
    assert stock_ctrl.get_stats().adaptive_enabled is False


def test_snow_material_authors_omnisurface_sss_and_preview_fallback(demo):
    """Snow material must wire OmniSurface SSS MDL terminals plus PreviewSurface displayColor fallback."""
    stage = Usd.Stage.CreateInMemory()
    material = demo._create_snow_material(stage, "/Snow/Grains/Material")
    assert material.GetPrim().IsValid()

    mdl_shader = UsdShade.Shader.Get(stage, "/Snow/Grains/Material/SnowMDL")
    assert mdl_shader.GetPrim().IsValid()
    assert mdl_shader.GetSourceAsset("mdl").path == "OmniSurface.mdl"
    assert mdl_shader.GetSourceAssetSubIdentifier("mdl") == "OmniSurface"
    assert float(mdl_shader.GetInput("diffuse_reflection_roughness").Get()) >= 0.8
    assert float(mdl_shader.GetInput("subsurface_weight").Get()) > 0.5
    assert float(mdl_shader.GetInput("subsurface_scale").Get()) > 0.0
    assert math.isclose(float(mdl_shader.GetInput("specular_reflection_ior").Get()), 1.31, abs_tol=1e-4)

    for terminal in (material.GetSurfaceOutput, material.GetVolumeOutput, material.GetDisplacementOutput):
        assert terminal("mdl").HasConnectedSource()

    preview_prim = stage.GetPrimAtPath("/Snow/Grains/Material/DisplayColor")
    assert preview_prim.IsValid()
    assert UsdShade.Shader(preview_prim).GetInput("varname").Get() == "displayColor"


def test_stratified_snow_grain_sampling_and_gather(demo):
    """Stratified grain sampling stays within particle spheres and gathers overlapping snow render buffers."""
    wp = demo.wp
    n_particles, grains_per_particle = 16, 8
    rng = np.random.default_rng(7)
    centers_np = rng.uniform(-1.0, 1.0, size=(n_particles, 3)).astype(np.float32)
    radii_np = np.full(n_particles, 0.008, dtype=np.float32)

    particles = wp.array(centers_np, dtype=wp.vec3, device="cpu")
    radii = wp.array(radii_np, dtype=float, device="cpu")
    grains = wp.empty((n_particles, grains_per_particle), dtype=wp.vec3, device="cpu")

    wp.launch(
        demo._sample_stratified_snow_grains,
        dim=grains.shape,
        inputs=[particles, radii, grains],
        device="cpu",
    )
    grains_np = grains.numpy()
    offsets = grains_np - centers_np[:, None, :]
    dists = np.linalg.norm(offsets, axis=-1)
    assert np.all(dists <= radii_np[:, None] + 1e-6)

    fake_model = SimpleNamespace(device="cpu", particle_radius=radii)
    fake_solver = SimpleNamespace(grains=grains)
    renderer = demo.SnowGrainRenderer(model=fake_model, mpm_solver=fake_solver)
    assert renderer.grains_per_particle == grains_per_particle
    assert renderer.total_grains == n_particles * grains_per_particle

    pts_np = renderer._points.numpy()
    r_np = renderer._radii.numpy()
    w_np = renderer._widths.numpy()
    c_np = renderer._colors.numpy()
    assert pts_np.shape == (n_particles * grains_per_particle, 3)
    assert np.allclose(pts_np, grains_np.reshape(-1, 3))
    assert np.allclose(w_np, 2.0 * r_np)
    assert np.all(r_np > radii_np[0] * (1.0 / grains_per_particle) ** (1.0 / 3.0))
    assert np.all((c_np >= 0.0) & (c_np <= 1.0))


def test_snow_terrain_height_and_visual_only_spawner(demo):
    """Surrounding winter terrain must stay below the snow bed cavity, rise at the rim, and add zero physics."""
    half = demo.DEFAULT_BED_HALF_EXTENT
    thick = demo.DEFAULT_SNOW_THICKNESS

    # Inside the snow plot cavity, terrain stays safely below z = 0 so it never pokes through carved snow.
    assert float(demo.snow_terrain_height(0.0, 0.0, half_extent=half, snow_thickness=thick)) < 0.0
    assert float(demo.snow_terrain_height(half - 0.15, half - 0.15, half_extent=half, snow_thickness=thick)) < 0.0

    # Right outside the snow plot rim, terrain sits near snow_thickness; far background rises into alpine hills.
    rim_z = float(demo.snow_terrain_height(half + 0.05, 0.0, half_extent=half, snow_thickness=thick))
    assert thick - 0.02 <= rim_z <= thick + 0.05
    hill_z = float(demo.snow_terrain_height(-12.0, 0.0, half_extent=half, snow_thickness=thick))
    assert hill_z > thick + 1.0

    stage = Usd.Stage.CreateInMemory()
    root = demo.spawn_snow_terrain(
        "/World/SnowTerrain",
        demo.SnowTerrainCfg(bed_half_extent=half, snow_thickness=thick, grid_resolution=32),
        stage=stage,
    )
    assert root.IsValid()
    for part in ("SnowGround", "TreeTrunks", "TreeFoliage", "TreeSnow", "Boulders"):
        prim = stage.GetPrimAtPath(f"/World/SnowTerrain/{part}")
        assert prim.IsValid() and prim.IsA(UsdGeom.Mesh)

    for prim in stage.Traverse():
        assert not prim.HasAPI(UsdPhysics.CollisionAPI)
        assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not prim.HasAPI(UsdPhysics.ArticulationRootAPI)


def test_visual_mesh_mpm_colliders_and_cli_defaults(demo):
    """Watertight MPM collider policy keeps built-in proxies, fills closed joints, and skips open shells."""
    import newton

    class _Buf:
        def __init__(self, arr: np.ndarray):
            self._arr = np.array(arr, copy=True)

        def numpy(self) -> np.ndarray:
            return self._arr

        def assign(self, data: np.ndarray) -> None:
            self._arr = np.array(data, copy=True)

    vis = int(newton.ShapeFlags.VISIBLE)
    cs = int(newton.ShapeFlags.COLLIDE_SHAPES)
    cp = int(newton.ShapeFlags.COLLIDE_PARTICLES)
    mesh = int(newton.GeoType.MESH)
    box = int(newton.GeoType.BOX)

    # Shape 0: torso visual mesh (starts VIS|CP -> must disable CP because torso has built-in CS proxy)
    # Shape 1: torso primitive collider (starts CS|CP -> must stay CS|CP with updated margin & friction)
    # Shape 2: elbow joint-filler visual mesh (no CS proxy on body -> must enable CP)
    # Shape 3: wrist_yaw open visual mesh (no CS proxy, in skip list -> must disable CP)
    # Shape 4: ground box collider (non-robot -> must remain completely untouched)
    fake_model = SimpleNamespace(
        shape_flags=_Buf(np.array([vis | cp, cs | cp, vis, vis | cp, vis | cs | cp], dtype=np.int32)),
        shape_type=_Buf(np.array([mesh, box, mesh, mesh, box], dtype=np.int32)),
        shape_body=_Buf(np.array([0, 0, 1, 2, 3], dtype=np.int32)),
        shape_margin=_Buf(np.array([0.0, 0.01, 0.0, 0.0, 0.01], dtype=np.float32)),
        shape_material_mu=_Buf(np.array([0.2, 0.8, 0.5, 0.5, 0.75], dtype=np.float32)),
        body_label=[
            "/World/envs/env_0/Robot/torso_link",
            "/World/envs/env_0/Robot/left_elbow_link",
            "/World/envs/env_0/Robot/left_wrist_yaw_link",
            "/World/envs/env_0/MPMGround",
        ],
    )

    enabled, disabled = demo._enable_visual_mesh_mpm_colliders(fake_model)
    assert (enabled, disabled) == (2, 2)

    flags = fake_model.shape_flags.numpy()
    assert flags[0] == vis
    assert flags[1] == (cs | cp)
    assert flags[2] == (vis | cp)
    assert flags[3] == vis
    assert flags[4] == (vis | cs | cp)
    assert np.isclose(fake_model.shape_margin.numpy()[1], 0.006)
    assert np.isclose(fake_model.shape_margin.numpy()[2], 0.006)
    assert np.isclose(fake_model.shape_material_mu.numpy()[1], 0.02)
    assert np.isclose(fake_model.shape_material_mu.numpy()[2], 0.02)
    assert np.isclose(fake_model.shape_material_mu.numpy()[4], 0.75)

    args = demo.build_parser().parse_args([])
    assert args.render_mode == demo.DEFAULT_RENDER_MODE == "surface"
    assert np.isclose(args.surface_voxel_size, demo.DEFAULT_SURFACE_VOXEL_SIZE)
    assert args.grains_per_particle == demo.DEFAULT_GRAINS_PER_PARTICLE
    assert args.collider_basis == demo.DEFAULT_COLLIDER_BASIS
    assert args.sweep_cycles == 0
    assert args.video_path is None
    assert args.video_fps == 30
