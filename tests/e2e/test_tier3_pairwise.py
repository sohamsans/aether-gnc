"""Tier 3: Cross-feature pairwise integration E2E tests (20 tests: T3-01..T3-20)."""

from __future__ import annotations

import json
import math
import shutil
import struct
import tarfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from conftest import (
    CANONICAL_LANDING_MODES,
    compile_c99_header,
    configure_gym_env,
    quat_tilt_deg,
)


def _run_pairwise_landing(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
    body: str,
    stack_key: str,
    mode: str,
    r0: List[float],
    v0: List[float],
    wind_base: tuple = (0.0, 0.0, 0.0),
    gust_scale: float = 0.0,
    gravity_scale: float = 1.0,
    cd_scale: float = 1.0,
    prop_alpha: float = 0.55,
    q0: List[float] | None = None,
) -> Dict[str, Any]:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack(stack_key)
    ecfg = EnvConfig(
        body=body,
        gravity_scale=gravity_scale,
        wind_base_vec=wind_base,
        gust_scale=gust_scale,
        cd_scale=cd_scale,
    )
    q_init = np.array(q0 if q0 is not None else [0.02, -0.02, 0.0, 0.9996], dtype=np.float64)
    q_init = q_init / np.linalg.norm(q_init)
    st = SimState6DOF(
        r=np.array(r0, dtype=np.float64),
        v=np.array(v0, dtype=np.float64),
        q=q_init,
        omega=np.zeros(3, dtype=np.float64),
        m_prop=v.propellant_capacity_kg * prop_alpha,
        m_rcs=v.rcs_capacity_kg,
    )
    ok, rep = guidance_profiles.is_mission_feasible(v, ecfg, st, mode)
    assert ok is True, f"Pairwise config ({body}, {stack_key}, {mode}) infeasible: {rep}"

    env = gym_env_factory(body=body)
    configure_gym_env(env, v, ecfg, st, mode_id=CANONICAL_LANDING_MODES.index(mode))
    return rollout_runner(env, onnx_controller.predict, max_steps=2500)


@pytest.mark.tier3
def test_t3_01(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Moon", stack_key="lmde", mode="POWERED_PRECISION",
        r0=[40.0, -30.0, 420.0], v0=[-3.0, 2.0, -20.0],
        gravity_scale=0.85, cd_scale=1.0, prop_alpha=0.60,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 1.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["vxy_m_s"] <= 1.0
    assert out["tilt_deg"] <= 5.0
    assert out["omega_norm"] <= 0.15
    assert out["fuel_rem_kg"] > 0.0 and out["rcs_rem_kg"] > 0.0


@pytest.mark.tier3
def test_t3_02(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Mars", stack_key="lmde", mode="POWERED_PRECISION",
        r0=[35.0, -25.0, 450.0], v0=[-3.0, 2.0, -22.0],
        wind_base=(10.0, -5.0, 0.0), gust_scale=1.0, gravity_scale=1.15, cd_scale=1.35, prop_alpha=0.45,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 3.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["tilt_deg"] <= 5.0
    assert out["rcs_rem_kg"] > 0.0


@pytest.mark.tier3
def test_t3_03(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Earth", stack_key="merlin_fins", mode="HOVERSLAM",
        r0=[45.0, -30.0, 650.0], v0=[-4.0, 3.0, -45.0],
        wind_base=(12.0, 8.0, 0.0), gust_scale=1.0, gravity_scale=1.0, cd_scale=0.80, prop_alpha=0.45,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 8.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["tilt_deg"] <= 5.0
    assert out["fuel_rem_kg"] > 0.0


@pytest.mark.tier3
def test_t3_04(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Moon", stack_key="quad", mode="HOVERSLAM",
        r0=[30.0, -25.0, 550.0], v0=[-2.0, 2.0, -22.0],
        gravity_scale=1.10, cd_scale=1.0, prop_alpha=0.45,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 8.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["rcs_rem_kg"] > 0.0
    assert len(out["traj_mdot_main"]) > 10, "Expected trajectory mdot_main logging (> 10 steps)"
    assert np.any(out["traj_mdot_main"] == 0.0), "Expected zero-mdot coasting phase in HOVERSLAM"


@pytest.mark.tier3
def test_t3_05(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Titan", stack_key="rl10c_fins", mode="GLIDESLOPE_AERO",
        r0=[50.0, -35.0, 550.0], v0=[-4.0, 3.0, -30.0],
        wind_base=(-14.0, 6.0, 0.0), gust_scale=1.0, gravity_scale=0.90, cd_scale=1.50, prop_alpha=0.65,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 8.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["tilt_deg"] <= 5.0


@pytest.mark.tier3
def test_t3_06(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Earth", stack_key="quad_fins", mode="GLIDESLOPE_AERO",
        r0=[40.0, 30.0, 700.0], v0=[-4.0, -3.0, -45.0],
        wind_base=(0.0, 15.0, 0.0), gust_scale=0.5, gravity_scale=1.20, cd_scale=0.65, prop_alpha=0.55,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 8.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["omega_norm"] <= 0.15


@pytest.mark.tier3
def test_t3_07(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Europa", stack_key="lmde", mode="DIVERT_PRECISION",
        r0=[90.0, -60.0, 550.0], v0=[-5.0, 3.0, -18.0],
        gravity_scale=0.80, cd_scale=1.0, prop_alpha=0.65,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 5.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["fuel_rem_kg"] > 0.0


@pytest.mark.tier3
def test_t3_08(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Titan", stack_key="lmde", mode="POWERED_PRECISION",
        r0=[35.0, 25.0, 400.0], v0=[-3.0, -2.0, -18.0],
        wind_base=(8.0, 8.0, 0.0), gust_scale=0.5, gravity_scale=1.0, cd_scale=1.25, prop_alpha=0.55,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 5.0
    assert abs(out["vz_m_s"]) <= 1.5


@pytest.mark.tier3
def test_t3_09(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Mars", stack_key="rl10c_fins", mode="DIVERT_PRECISION",
        r0=[80.0, 50.0, 550.0], v0=[-5.0, -3.0, -25.0],
        wind_base=(-12.0, -8.0, 0.0), gust_scale=0.5, gravity_scale=0.80, cd_scale=1.40, prop_alpha=0.55,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 5.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["tilt_deg"] <= 5.0


@pytest.mark.tier3
def test_t3_10(
    gym_env_factory: Any,
    vehicle_factory: Any,
    guidance_profiles: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    out = _run_pairwise_landing(
        gym_env_factory, vehicle_factory, guidance_profiles, onnx_controller, rollout_runner,
        body="Mars", stack_key="methalox_fins", mode="HOVERSLAM",
        r0=[40.0, -25.0, 650.0], v0=[-4.0, 2.0, -35.0],
        wind_base=(15.0, 0.0, 0.0), gust_scale=0.0, gravity_scale=1.22, cd_scale=1.75, prop_alpha=0.45,
    )
    assert out["terminated"] is True
    assert out["miss_m"] <= 8.0
    assert abs(out["vz_m_s"]) <= 1.5


@pytest.mark.tier3
def test_t3_11(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.assemble(["payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "tvc_actuator_2axis", "engine_rl10c", "engine_lmde_apollo"])
    assert v.num_engines == 2
    ecfg = EnvConfig(body="Mars", wind_base_vec=(5.0, -3.0, 0.0), gust_scale=0.0)
    st = SimState6DOF(np.array([15.0, -10.0, 400.0]), np.array([-2.0, 1.5, -18.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)

    ne = gym_env_factory(body="Mars")
    configure_gym_env(ne, v, ecfg, st, mode_id=0)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, ecfg, st, 0)])

    act = np.array([0.0, 0.0, 0.35, 0.02, -0.02, 0.01], dtype=np.float32)
    act_t = torch.tensor(act[None, :], dtype=torch.float64)
    max_obs = 0.0
    max_st = 0.0
    for _ in range(100):
        onp, _, _, _, _ = ne.step(act)
        ot, _, _, _, _ = te.step(act_t)
        max_obs = max(max_obs, float(np.max(np.abs(onp - ot.detach().cpu().numpy()[0]))))
        rt, vt, qt = te.get_states()
        max_st = max(
            max_st,
            float(np.max(np.abs(ne.state.r - rt.detach().cpu().numpy()[0]))),
            float(np.max(np.abs(ne.state.v - vt.detach().cpu().numpy()[0]))),
            float(np.max(np.abs(ne.state.q - qt.detach().cpu().numpy()[0]))),
        )
    assert max_obs < 1e-4 and max_st < 1e-4


@pytest.mark.tier3
def test_t3_12(gym_env_factory: Any, vehicle_factory: Any, teacher_policy: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF, quat_to_rot_matrix
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("merlin_fins")
    ecfg = EnvConfig(body="Earth", wind_base_vec=(10.0, -5.0, 0.0), gust_scale=0.0)
    half = math.radians(135.0) * 0.5
    q = np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)
    st = SimState6DOF(np.array([40.0, 0.0, 400.0]), np.array([0.0, 0.0, -25.0]), q, np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)

    ne = gym_env_factory(body="Earth")
    obs0 = configure_gym_env(ne, v, ecfg, st, mode_id=1)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, ecfg, st, 1)])

    act = teacher_policy.predict(obs0)
    rot = quat_to_rot_matrix(q)
    tilt_inert = rot @ np.array([float(act[4]), -float(act[3]), 0.0], dtype=np.float64)
    assert float(tilt_inert[0]) < -0.02

    act_t = torch.tensor(act[None, :], dtype=torch.float64)
    max_obs = 0.0
    for _ in range(30):
        onp, _, _, _, _ = ne.step(act)
        ot, _, _, _, _ = te.step(act_t)
        max_obs = max(max_obs, float(np.max(np.abs(onp - ot.detach().cpu().numpy()[0]))))
        act = teacher_policy.predict(onp)
        act_t = torch.tensor(act[None, :], dtype=torch.float64)
    assert max_obs < 1e-4


@pytest.mark.tier3
def test_t3_13(smoke_train_session: Dict[str, Any], tmp_path: Path) -> None:
    import torch
    from ai_gnc.embedded_inference import EmbeddedFlightController
    from ai_gnc.flight_student_distill import FlightStudentMLP
    from ai_gnc.hil_serial_bridge import HILSerialBridge

    s1 = smoke_train_session["state_1"]
    s2 = smoke_train_session["state_2"]
    assert int(s2["global_steps"]) > int(s1["global_steps"])

    ctrl = EmbeddedFlightController(smoke_train_session["onnx_path"])
    c99_fn = compile_c99_header(smoke_train_session["header_path"], tmp_path / "c99_t3")

    ckpt = torch.load(smoke_train_session["ckpt_latest"], map_location="cpu", weights_only=False)
    student = FlightStudentMLP(56, 6)
    assert "student_state_dict" in ckpt or "model_state_dict" in ckpt, (
        f"Expected student_state_dict or model_state_dict in checkpoint keys: {list(ckpt.keys())}"
    )
    state_dict = ckpt["student_state_dict"] if "student_state_dict" in ckpt else ckpt["model_state_dict"]
    student.load_state_dict(state_dict)

    rng = np.random.default_rng(313)
    obs = rng.uniform(-1.0, 1.0, size=(32, 56)).astype(np.float32)
    y_onnx = ctrl.predict(obs)
    y_c99 = c99_fn(obs)
    assert float(np.max(np.abs(y_onnx - y_c99))) < 1e-5

    student.eval()
    with torch.no_grad():
        y_pt = student(torch.from_numpy(obs)).cpu().numpy()
    assert float(np.max(np.abs(y_pt - y_onnx))) < 1e-4

    fake_ser = MagicMock()
    y0 = ctrl.predict(obs[0])
    fake_ser.read.return_value = struct.pack("<6f", *y0.tolist())
    hil = HILSerialBridge(port=None)
    hil.ser = fake_ser
    y_hil = hil.step_hil(obs[0])
    assert len(fake_ser.write.call_args[0][0]) == 224
    assert float(np.max(np.abs(y_hil - y0))) < 1e-6


@pytest.mark.tier3
def test_t3_14(api_client: Any, vehicle_factory: Any, env_factory: Any) -> None:
    from core.mission_spec_solver import MissionSpecRequest, MissionSpecSolver

    res = MissionSpecSolver().solve(MissionSpecRequest(target_body="Mars", payload_mass_kg=1200.0))
    v = vehicle_factory.assemble(res.recommended_parts_list, payload_mass_kg=1200.0)
    m_wet, _, _ = v.mass_properties(1.0, 1.0)

    r_asm = api_client.post(
        "/api/vehicle/assemble",
        json={"part_ids": res.recommended_parts_list, "payload_mass_kg": 1200.0},
    )
    assert r_asm.status_code == 200
    data = r_asm.json()
    assert abs(float(data["wet_mass_kg"]) - round(m_wet, 2)) < 0.1
    assert data["actuator_mask"] == v.actuator_mask

    env = env_factory(body="Mars")
    with api_client.websocket_connect("/ws/sim") as ws:
        ws.send_json({"target_body": "Mars", "part_ids": res.recommended_parts_list, "payload_mass_kg": 1200.0})
        for _ in range(10):
            fr = ws.receive_json()
            tz = float(env.terrain_elevation(float(fr["r"][0]), float(fr["r"][1])))
            assert float(fr["r"][2]) >= tz - 0.5


@pytest.mark.tier3
def test_t3_15(api_client: Any) -> None:
    for body in ("Moon", "Mars", "Earth", "Titan"):
        with api_client.websocket_connect("/ws/sim") as ws:
            ws.send_json({"target_body": body, "part_ids": []})
            frames = [ws.receive_json() for _ in range(8)]
            assert len(frames) == 8
            assert all(math.isfinite(float(fr["r"][2])) for fr in frames)


@pytest.mark.tier3
def test_t3_16(repo_root: Path, tmp_path: Path) -> None:
    import torch
    import kaggle_bridge.sync_and_push as sp
    from ai_gnc.train_kaggle import bootstrap_kaggle_workspace

    ckpt_dir = tmp_path / "prior_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"global_steps": 4500, "obs_dim": 56, "act_dim": 6}, ckpt_dir / "ckpt_latest.pt")
    (ckpt_dir / "training_state.json").write_text(
        json.dumps({"cumulative_gpu_seconds": 12000.0, "session_count": 1, "global_steps": 4500}),
        encoding="utf-8",
    )

    stage_dir = tmp_path / "staged"
    sp.stage_dataset_bundle(
        stage_dir=stage_dir,
        dataset_slug="e2etest/aether-gnc-bundle",
        target_hours=10.2,
        session_hours=3.6,
        checkpoint_dir=ckpt_dir,
    )
    input_sub = tmp_path / "k_in" / "aether-gnc-bundle"
    shutil.copytree(stage_dir, input_sub)
    work_dir = tmp_path / "k_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    ctx = bootstrap_kaggle_workspace(input_root=input_sub.parent, work_root=work_dir)
    assert (work_dir / "_bundle" / "ai_gnc").is_dir()
    assert float(ctx["run_config"]["target_cumulative_hours"]) >= 10.2
    assert Path(ctx["prior_ckpt_latest"]).exists()


@pytest.mark.tier3
def test_t3_17(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    ecfg = EnvConfig(
        body="Mars",
        terrain_amp_m=3.0,
        terrain_seed=5,
        wind_base_vec=(8.0, -4.0, 0.0),
        wind_shear_alpha=0.20,
        cd_scale=1.5,
    )
    ne = gym_env_factory(body="Mars")
    ne.env.reset(seed=5, config=ecfg)
    tz = float(ne.env.terrain_elevation(80.0, 0.0))
    st = SimState6DOF(
        r=np.array([80.0, 0.0, tz + 1.2]),
        v=np.array([0.0, 0.0, -10.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.45,
        m_rcs=v.rcs_capacity_kg,
    )
    configure_gym_env(ne, v, ecfg, st, mode_id=0)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, ecfg, st, 0)])

    act = np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32)
    act_t = torch.tensor(act[None, :], dtype=torch.float64)
    term_np = False
    term_pt = False
    for _ in range(50):
        _, _, t_np, _, _ = ne.step(act)
        _, _, t_pt, _, _ = te.step(act_t)
        term_np = term_np or bool(t_np)
        term_pt = term_pt or bool(t_pt[0].item())
        if term_np and term_pt:
            break
    assert term_np is True and term_pt is True
    rt, _, _ = te.get_states()
    assert abs(float(ne.state.r[2]) - float(rt[0, 2].item())) < 1e-4


@pytest.mark.tier3
def test_t3_18(
    gym_env_factory: Any,
    vehicle_factory: Any,
    onnx_controller: Any,
    c99_step_fn: Any,
) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    ecfg = EnvConfig(body="Moon")
    st = SimState6DOF(
        r=np.array([30.0, -20.0, 380.0]),
        v=np.array([-2.0, 1.5, -18.0]),
        q=np.array([0.01, -0.01, 0.0, 0.9999]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.6,
        m_rcs=v.rcs_capacity_kg,
    )
    env_onnx = gym_env_factory(body="Moon")
    env_c99 = gym_env_factory(body="Moon")
    o_onnx = configure_gym_env(env_onnx, v, ecfg, st, mode_id=0)
    o_c99 = configure_gym_env(env_c99, v, ecfg, SimState6DOF(st.r.copy(), st.v.copy(), st.q.copy(), st.omega.copy(), st.m_prop, st.m_rcs), mode_id=0)

    for _ in range(300):
        o_onnx, _, t1, _, _ = env_onnx.step(onnx_controller.predict(o_onnx))
        o_c99, _, t2, _, _ = env_c99.step(c99_step_fn(o_c99))
        if t1 or t2:
            break

    r_diff = float(np.linalg.norm(env_onnx.state.r - env_c99.state.r))
    vz_diff = abs(float(env_onnx.state.v[2]) - float(env_c99.state.v[2]))
    assert r_diff < 1e-3, f"ONNX vs C99 closed-loop position diff {r_diff} m"
    assert vz_diff < 1e-3, f"ONNX vs C99 closed-loop vz diff {vz_diff} m/s"


@pytest.mark.tier3
def test_t3_19(
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    sampler = guidance_profiles.FeasibleEnvelopeSampler()
    rng = np.random.default_rng(319)
    crashes = 0
    for idx in range(50):
        body, parts, ecfg, st, mode_id, _ = sampler.sample(rng)
        v = vehicle_factory.assemble(parts, payload_mass_kg=1200.0)
        ok, rep = guidance_profiles.is_mission_feasible(v, ecfg, st, mode_id)
        assert ok is True, f"Sample {idx} failed feasibility: {rep}"
        env = gym_env_factory(body=body)
        configure_gym_env(env, v, ecfg, st, mode_id=CANONICAL_LANDING_MODES.index(mode_id))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        miss_limit = 5.0 if mode_id in ("POWERED_PRECISION", "DIVERT_PRECISION") else 8.0
        if (
            not out["terminated"]
            or out["miss_m"] > miss_limit
            or abs(out["vz_m_s"]) > 2.0
            or out["tilt_deg"] > 8.0
            or out["omega_norm"] > 0.25
        ):
            crashes += 1
    assert crashes == 0, f"Detected {crashes}/50 crashes on FeasibleEnvelopeSampler episodes"


@pytest.mark.tier3
def test_t3_20(artifacts_dir: Path, mc_suite_result: Dict[str, Any], tmp_path: Path) -> None:
    from ai_gnc.generate_mission_report import main as gen_report

    work = tmp_path / "t3_20_report"
    work.mkdir(parents=True, exist_ok=True)
    for fn in ("flight_student.onnx", "flight_controller.h"):
        shutil.copy2(artifacts_dir / fn, work / fn)
    shutil.copy2(mc_suite_result["summary_json"], work / "mc_evaluation_summary.json")

    gen_report(artifacts_dir=work)
    summary = json.loads((work / "mc_evaluation_summary.json").read_text(encoding="utf-8"))
    md = (work / "mission_viability_report.md").read_text(encoding="utf-8")
    traj_json = json.loads((work / "trajectories_summary.json").read_text(encoding="utf-8"))
    assert summary["overall_pass"] is True
    assert "56" in md and "11,102" in md
    assert int(traj_json["success_steps"]) > 10
    plots = list(work.glob("*.png")) + list(work.glob("*.gif"))
    assert len(plots) >= 2 and all(p.stat().st_size > 1024 for p in plots)
