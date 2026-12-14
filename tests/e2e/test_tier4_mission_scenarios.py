"""Tier 4: Real-world mission scenarios and production E2E acceptance gates (12 tests: T4-01..T4-12)."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from conftest import (
    CANONICAL_LANDING_MODES,
    VEHICLE_STACKS,
    configure_gym_env,
)


def _sample_mode_episodes(
    guidance_profiles: Any,
    vehicle_factory: Any,
    body: str,
    stack_keys: List[str],
    mode: str,
    n_episodes: int,
    seed_base: int,
    wind_range: tuple = (0.0, 0.0),
    cd_range: tuple = (1.0, 1.0),
    g_range: tuple = (0.95, 1.05),
) -> List[Dict[str, Any]]:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    rng = np.random.default_rng(seed_base)
    sampler = guidance_profiles.FeasibleEnvelopeSampler()
    episodes: List[Dict[str, Any]] = []

    attempts = 0
    while len(episodes) < n_episodes and attempts < n_episodes * 25:
        attempts += 1
        skey = stack_keys[len(episodes) % len(stack_keys)]
        parts = list(VEHICLE_STACKS[skey])
        target_engine = next(p for p in parts if p.startswith("engine_"))
        v = vehicle_factory.assemble(parts, payload_mass_kg=1200.0)

        # Sample from FeasibleEnvelopeSampler without swallowing exceptions
        _, s_parts, _, s_st, _, _ = sampler.sample(rng, mode=mode, body=body)
        if target_engine in s_parts:
            v_cand = vehicle_factory.assemble(s_parts, payload_mass_kg=1200.0)
            w_mag = float(rng.uniform(*wind_range)) if wind_range[1] > 0 else 0.0
            w_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            ecfg = EnvConfig(
                body=body,
                gravity_scale=float(rng.uniform(*g_range)),
                wind_base_vec=(w_mag * math.cos(w_ang), w_mag * math.sin(w_ang), 0.0),
                gust_scale=1.0 if wind_range[1] > 0 else 0.0,
                cd_scale=float(rng.uniform(*cd_range)),
            )
            ok, _ = guidance_profiles.is_mission_feasible(v_cand, ecfg, s_st, mode)
            if ok:
                episodes.append({"vehicle": v_cand, "env_config": ecfg, "init_state": s_st, "mode": mode})
                continue

        # Target-stack dispersed state gated strictly by is_mission_feasible
        tilt_rad = float(rng.uniform(0.02, 0.14))
        yaw_rad = float(rng.uniform(-math.pi, math.pi))
        ax, ay = math.cos(yaw_rad), math.sin(yaw_rad)
        q_tilt = np.array([ax * math.sin(tilt_rad * 0.5), ay * math.sin(tilt_rad * 0.5), 0.0, math.cos(tilt_rad * 0.5)])
        q_yaw = np.array([0.0, 0.0, math.sin(yaw_rad * 0.5), math.cos(yaw_rad * 0.5)])
        # Quaternion multiply q_yaw * q_tilt
        x1, y1, z1, w1 = q_yaw
        x2, y2, z2, w2 = q_tilt
        q0 = np.array([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ])
        q0 = q0 / np.linalg.norm(q0)
        prop_alpha = 0.40 if (body == "Mars" and skey == "lmde") else float(rng.uniform(0.35, 0.65))
        r0 = np.array([float(rng.uniform(-120.0, 120.0)), float(rng.uniform(-120.0, 120.0)), float(rng.uniform(350.0, 750.0))])
        v0 = np.array([float(rng.uniform(-6.0, 6.0)), float(rng.uniform(-6.0, 6.0)), float(rng.uniform(-35.0, -15.0))])
        st = SimState6DOF(r=r0, v=v0, q=q0, omega=np.zeros(3), m_prop=v.propellant_capacity_kg * prop_alpha, m_rcs=v.rcs_capacity_kg)
        w_mag = float(rng.uniform(*wind_range)) if wind_range[1] > 0 else 0.0
        w_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        ecfg = EnvConfig(
            body=body,
            gravity_scale=float(rng.uniform(*g_range)),
            wind_base_vec=(w_mag * math.cos(w_ang), w_mag * math.sin(w_ang), 0.0),
            gust_scale=1.0 if wind_range[1] > 0 else 0.0,
            cd_scale=float(rng.uniform(*cd_range)),
        )
        ok, _ = guidance_profiles.is_mission_feasible(v, ecfg, st, mode)
        if ok:
            episodes.append({"vehicle": v, "env_config": ecfg, "init_state": st, "mode": mode})

    assert len(episodes) == n_episodes, f"Only sampled {len(episodes)}/{n_episodes} feasible episodes for {body}/{mode}"
    return episodes


@pytest.mark.tier4
def test_t4_01(
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    eps = _sample_mode_episodes(
        guidance_profiles, vehicle_factory, body="Moon", stack_keys=["lmde"], mode="POWERED_PRECISION", n_episodes=25, seed_base=401
    )
    env = gym_env_factory(body="Moon")
    misses, vzs, vxys, tilts, omegas = [], [], [], [], []
    crashes = 0
    for ep in eps:
        configure_gym_env(env, ep["vehicle"], ep["env_config"], ep["init_state"], mode_id=CANONICAL_LANDING_MODES.index("POWERED_PRECISION"))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        misses.append(out["miss_m"])
        vzs.append(abs(out["vz_m_s"]))
        vxys.append(out["vxy_m_s"])
        tilts.append(out["tilt_deg"])
        omegas.append(out["omega_norm"])
        if not out["terminated"] or abs(out["vz_m_s"]) > 1.5 or out["miss_m"] > 5.0 or out["tilt_deg"] > 5.0:
            crashes += 1
    assert crashes == 0, f"Moon POWERED_PRECISION had {crashes}/25 failures"
    assert float(np.median(misses)) <= 1.0
    assert float(np.max(misses)) <= 5.0
    assert float(np.max(vzs)) <= 1.5
    assert float(np.max(vxys)) <= 1.0
    assert float(np.max(tilts)) <= 5.0
    assert float(np.max(omegas)) <= 0.15


@pytest.mark.tier4
def test_t4_02(
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    eps = _sample_mode_episodes(
        guidance_profiles,
        vehicle_factory,
        body="Earth",
        stack_keys=["merlin_fins"],
        mode="HOVERSLAM",
        n_episodes=25,
        seed_base=402,
        wind_range=(0.0, 15.0),
        cd_range=(0.65, 1.50),
    )
    env = gym_env_factory(body="Earth")
    misses, vzs, vxys, omegas = [], [], [], []
    passes = 0
    crashes = 0
    for ep in eps:
        configure_gym_env(env, ep["vehicle"], ep["env_config"], ep["init_state"], mode_id=CANONICAL_LANDING_MODES.index("HOVERSLAM"))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        misses.append(out["miss_m"])
        vzs.append(abs(out["vz_m_s"]))
        vxys.append(out["vxy_m_s"])
        omegas.append(out["omega_norm"])

        mdot = out["traj_mdot_main"]
        assert len(mdot) == out["steps"]
        lit = mdot > 1e-6
        rising = int(np.sum((~lit[:-1]) & lit[1:])) if len(lit) > 1 else 0
        no_bounce = float(out["traj_r"][-1, 2]) <= float(out["min_alt_m"]) + 0.15
        cutoff_ok = (not bool(lit[-1])) and bool(np.any(~lit))

        strict = (
            out["terminated"]
            and out["miss_m"] <= 8.0
            and abs(out["vz_m_s"]) <= 1.5
            and out["vxy_m_s"] <= 1.0
            and out["tilt_deg"] <= 5.0
            and out["omega_norm"] <= 0.15
            and rising <= 1
            and no_bounce
            and cutoff_ok
        )
        if strict:
            passes += 1
        if (
            not out["terminated"]
            or out["miss_m"] > 8.0
            or abs(out["vz_m_s"]) > 2.0
            or out["tilt_deg"] > 8.0
            or out["omega_norm"] > 0.25
        ):
            crashes += 1
    assert crashes == 0
    assert passes >= 24, f"Earth HOVERSLAM passed {passes}/25 (< 96%)"
    assert float(np.median(misses)) <= 2.0
    assert float(np.max(misses)) <= 8.0
    assert float(np.max(vzs)) <= 1.5
    assert float(np.max(vxys)) <= 1.0
    assert float(np.max(omegas)) <= 0.15


@pytest.mark.tier4
def test_t4_03(
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    eps = _sample_mode_episodes(
        guidance_profiles,
        vehicle_factory,
        body="Titan",
        stack_keys=["rl10c_fins"],
        mode="GLIDESLOPE_AERO",
        n_episodes=25,
        seed_base=403,
        wind_range=(0.0, 15.0),
        cd_range=(0.65, 1.50),
    )
    env = gym_env_factory(body="Titan")
    misses, vzs, vxys, tilts, omegas = [], [], [], [], []
    passes = 0
    crashes = 0
    for ep in eps:
        configure_gym_env(env, ep["vehicle"], ep["env_config"], ep["init_state"], mode_id=CANONICAL_LANDING_MODES.index("GLIDESLOPE_AERO"))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        misses.append(out["miss_m"])
        vzs.append(abs(out["vz_m_s"]))
        vxys.append(out["vxy_m_s"])
        tilts.append(out["tilt_deg"])
        omegas.append(out["omega_norm"])
        if (
            out["terminated"]
            and out["miss_m"] <= 8.0
            and abs(out["vz_m_s"]) <= 1.5
            and out["vxy_m_s"] <= 1.0
            and out["tilt_deg"] <= 5.0
            and out["omega_norm"] <= 0.15
        ):
            passes += 1
        if (
            not out["terminated"]
            or out["miss_m"] > 8.0
            or abs(out["vz_m_s"]) > 2.0
            or out["tilt_deg"] > 8.0
            or out["omega_norm"] > 0.25
        ):
            crashes += 1
    assert crashes == 0
    assert passes >= 24, f"Titan GLIDESLOPE_AERO passed {passes}/25 (< 96%)"
    assert float(np.median(misses)) <= 2.0
    assert float(np.max(misses)) <= 8.0
    assert float(np.max(vzs)) <= 1.5
    assert float(np.max(vxys)) <= 1.0
    assert float(np.max(tilts)) <= 5.0
    assert float(np.max(omegas)) <= 0.15


@pytest.mark.tier4
def test_t4_04(
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    eps = _sample_mode_episodes(
        guidance_profiles,
        vehicle_factory,
        body="Mars",
        stack_keys=["rl10c_fins", "lmde"],
        mode="DIVERT_PRECISION",
        n_episodes=25,
        seed_base=404,
        wind_range=(0.0, 15.0),
        cd_range=(0.65, 1.50),
    )
    env = gym_env_factory(body="Mars")
    misses, vzs, vxys, tilts, omegas = [], [], [], [], []
    passes = 0
    crashes = 0
    for ep in eps:
        configure_gym_env(env, ep["vehicle"], ep["env_config"], ep["init_state"], mode_id=CANONICAL_LANDING_MODES.index("DIVERT_PRECISION"))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        misses.append(out["miss_m"])
        vzs.append(abs(out["vz_m_s"]))
        vxys.append(out["vxy_m_s"])
        tilts.append(out["tilt_deg"])
        omegas.append(out["omega_norm"])
        assert out["rcs_rem_kg"] > 0.0
        if (
            out["terminated"]
            and out["miss_m"] <= 5.0
            and abs(out["vz_m_s"]) <= 1.5
            and out["vxy_m_s"] <= 1.0
            and out["tilt_deg"] <= 5.0
            and out["omega_norm"] <= 0.15
        ):
            passes += 1
        if (
            not out["terminated"]
            or out["miss_m"] > 5.0
            or abs(out["vz_m_s"]) > 2.0
            or out["tilt_deg"] > 8.0
            or out["omega_norm"] > 0.25
        ):
            crashes += 1
    assert crashes == 0
    assert passes >= 24, f"Mars DIVERT_PRECISION passed {passes}/25 (< 96%)"
    assert float(np.median(misses)) <= 1.0
    assert float(np.max(misses)) <= 5.0
    assert float(np.max(vzs)) <= 1.5
    assert float(np.max(vxys)) <= 1.0
    assert float(np.max(tilts)) <= 5.0
    assert float(np.max(omegas)) <= 0.15


@pytest.mark.tier4
def test_t4_05(mc_suite_result: Dict[str, Any]) -> None:
    res = mc_suite_result["result"]
    assert res["overall_pass"] is True
    ind = res["in_distribution"]
    assert float(ind["pass_rate"]) >= 0.98
    assert float(ind["crash_rate"]) == 0.0
    assert float(ind["vz_abs_max_m_s"]) <= 1.5
    assert float(ind["vxy_max_m_s"]) <= 1.0
    assert float(ind["tilt_max_deg"]) <= 5.0
    assert float(ind["omega_max_rad_s"]) <= 0.15
    for m in ("POWERED_PRECISION", "DIVERT_PRECISION"):
        assert float(ind["by_mode"][m]["miss_median_m"]) <= 1.0
        assert float(ind["by_mode"][m]["miss_p99_m"]) <= 3.0
        assert float(ind["by_mode"][m]["miss_max_m"]) <= 5.0
    for m in ("HOVERSLAM", "GLIDESLOPE_AERO"):
        assert float(ind["by_mode"][m]["miss_median_m"]) <= 2.0
        assert float(ind["by_mode"][m]["miss_p99_m"]) <= 5.0
        assert float(ind["by_mode"][m]["miss_max_m"]) <= 8.0


@pytest.mark.tier4
def test_t4_06(mc_suite_result: Dict[str, Any]) -> None:
    ood = mc_suite_result["result"]["ood"]
    assert int(ood.get("n_episodes", 40)) >= 40
    assert float(ood["pass_rate"]) >= 0.90
    assert float(ood["crash_rate"]) == 0.0
    assert float(ood["vz_abs_max_m_s"]) <= 2.0
    assert float(ood["tilt_max_deg"]) <= 8.0
    assert math.isfinite(float(ood["miss_max_m"]))


@pytest.mark.tier4
def test_t4_07(
    artifacts_dir: Path,
    onnx_controller: Any,
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    rollout_runner: Any,
) -> None:
    import torch
    from ai_gnc.flight_student_distill import FlightStudentMLP

    onnx_p = artifacts_dir / "flight_student.onnx"
    assert 0 < onnx_p.stat().st_size < 50 * 1024

    ckpt_p = artifacts_dir / "ckpt_best.pt"
    if not ckpt_p.exists():
        ckpt_p = artifacts_dir / "ckpt_latest.pt"
    assert ckpt_p.exists(), f"Missing student checkpoint for parity: {ckpt_p}"
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    student = FlightStudentMLP(56, 6)
    state_dict = ckpt.get("student_state_dict") or ckpt.get("model_state_dict") or ckpt
    student.load_state_dict(state_dict)
    student.eval()

    rng = np.random.default_rng(407)
    obs_1k = rng.uniform(-1.0, 1.0, size=(1000, 56)).astype(np.float32)
    with torch.no_grad():
        y_pt = student(torch.from_numpy(obs_1k)).cpu().numpy()
    y_onnx = onnx_controller.predict(obs_1k)
    assert float(np.max(np.abs(y_pt - y_onnx))) < 1e-4

    t0 = time.perf_counter()
    for i in range(200):
        onnx_controller.predict(obs_1k[i])
    mean_ms = ((time.perf_counter() - t0) / 200.0) * 1000.0
    assert mean_ms < 0.2

    def _pt_policy(o: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return student(torch.from_numpy(np.asarray(o, dtype=np.float32)[None, :])).cpu().numpy()[0]

    sampler = guidance_profiles.FeasibleEnvelopeSampler()
    max_r_diff = 0.0
    max_vz_diff = 0.0
    for idx in range(10):
        mode = CANONICAL_LANDING_MODES[idx % 4]
        body, parts, ecfg, st, mid, _ = sampler.sample(np.random.default_rng(1000 + idx), mode=mode)
        v = vehicle_factory.assemble(parts, payload_mass_kg=1200.0)
        env_o = gym_env_factory(body=body)
        env_p = gym_env_factory(body=body)
        from core.dynamics_6dof import SimState6DOF
        st_copy = SimState6DOF(st.r.copy(), st.v.copy(), st.q.copy(), st.omega.copy(), st.m_prop, st.m_rcs)
        configure_gym_env(env_o, v, ecfg, st, mode_id=CANONICAL_LANDING_MODES.index(mid))
        configure_gym_env(env_p, v, ecfg, st_copy, mode_id=CANONICAL_LANDING_MODES.index(mid))
        res_o = rollout_runner(env_o, onnx_controller.predict, max_steps=2500)
        res_p = rollout_runner(env_p, _pt_policy, max_steps=2500)
        max_r_diff = max(max_r_diff, float(np.linalg.norm(res_o["r_td"] - res_p["r_td"])))
        max_vz_diff = max(max_vz_diff, abs(float(res_o["vz_m_s"]) - float(res_p["vz_m_s"])))

    assert max_r_diff < 0.25, f"Closed-loop ONNX vs PyTorch r_td diff={max_r_diff} m"
    assert max_vz_diff < 0.15, f"Closed-loop ONNX vs PyTorch vz_td diff={max_vz_diff} m/s"


@pytest.mark.tier4
def test_t4_08(
    onnx_controller: Any,
    c99_step_fn: Any,
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    rollout_runner: Any,
) -> None:
    rng = np.random.default_rng(408)
    obs_1k = rng.uniform(-1.0, 1.0, size=(1000, 56)).astype(np.float32)
    y_onnx = onnx_controller.predict(obs_1k)
    y_c99 = c99_step_fn(obs_1k)
    assert float(np.max(np.abs(y_onnx - y_c99))) < 1e-5

    sampler = guidance_profiles.FeasibleEnvelopeSampler()
    max_r_diff = 0.0
    for idx in range(5):
        mode = CANONICAL_LANDING_MODES[idx % 4]
        body, parts, ecfg, st, mid, _ = sampler.sample(np.random.default_rng(2000 + idx), mode=mode)
        v = vehicle_factory.assemble(parts, payload_mass_kg=1200.0)
        env_o = gym_env_factory(body=body)
        env_c = gym_env_factory(body=body)
        from core.dynamics_6dof import SimState6DOF
        st_copy = SimState6DOF(st.r.copy(), st.v.copy(), st.q.copy(), st.omega.copy(), st.m_prop, st.m_rcs)
        configure_gym_env(env_o, v, ecfg, st, mode_id=CANONICAL_LANDING_MODES.index(mid))
        configure_gym_env(env_c, v, ecfg, st_copy, mode_id=CANONICAL_LANDING_MODES.index(mid))
        ro = rollout_runner(env_o, onnx_controller.predict, max_steps=2500)
        rc = rollout_runner(env_c, c99_step_fn, max_steps=2500)
        max_r_diff = max(max_r_diff, float(np.linalg.norm(ro["r_td"] - rc["r_td"])))
    assert max_r_diff < 1e-2, f"Closed-loop C99 vs ONNX diff={max_r_diff} m"


@pytest.mark.tier4
def test_t4_09(artifacts_dir: Path, kaggle_evidence: Dict[str, Any]) -> None:
    import torch

    st = kaggle_evidence["state"]
    assert float(st["cumulative_gpu_seconds"]) >= 36000.0
    assert "t4" in str(st.get("gpu_name", "")).lower() or "tesla" in str(st.get("gpu_name", "")).lower()
    sessions = kaggle_evidence["sessions"]
    assert len(sessions) >= 2
    prev_steps = -1
    for s in sessions:
        assert "Tesla T4" in s["log_text"] or "T4" in s["log_text"]
        gs = int(s["state"]["global_steps"])
        assert gs > prev_steps
        prev_steps = gs

    for name in ("ckpt_latest.pt", "ckpt_best.pt"):
        p = artifacts_dir / name
        assert p.exists() and 0 < p.stat().st_size < 10 * 1024 * 1024
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        assert int(ckpt["obs_dim"]) == 56 and int(ckpt["act_dim"]) == 6


@pytest.mark.tier4
def test_t4_10(api_client: Any, env_factory: Any) -> None:
    from fastapi import WebSocketDisconnect

    for body, stack_key in (("Moon", "lmde"), ("Mars", "quad_fins")):
        r_size = api_client.post("/api/mission/size", json={"target_body": body, "payload_mass_kg": 1200.0})
        assert r_size.status_code == 200
        parts = list(VEHICLE_STACKS[stack_key])
        r_asm = api_client.post("/api/vehicle/assemble", json={"part_ids": parts, "payload_mass_kg": 1200.0})
        assert r_asm.status_code == 200

        env = env_factory(body=body)
        frames: List[dict] = []
        with api_client.websocket_connect("/ws/sim") as ws:
            ws.send_json({"target_body": body, "part_ids": parts, "payload_mass_kg": 1200.0})
            while len(frames) < 2500:
                try:
                    fr = ws.receive_json()
                except WebSocketDisconnect:
                    break
                frames.append(fr)
                tz = float(env.terrain_elevation(float(fr["r"][0]), float(fr["r"][1])))
                assert float(fr["r"][2]) >= tz - 0.5
                if float(fr["r"][2]) <= tz + 0.15:
                    break
        assert len(frames) >= 10
        last = frames[-1]
        last_tz = float(env.terrain_elevation(float(last["r"][0]), float(last["r"][1])))
        assert float(last["r"][2]) <= last_tz + 0.15, (
            f"{body} /ws/sim did not reach touchdown: z={last['r'][2]}, tz={last_tz}"
        )
        miss = math.hypot(float(last["r"][0]), float(last["r"][1]))
        assert miss <= 5.0
        assert abs(float(last["v"][2])) <= 1.5
        assert float(last["fuel_pct"]) > 0.0
        assert float(last["rcs_pct"]) > 0.0


@pytest.mark.tier4
def test_t4_11(
    gym_env_factory: Any,
    vehicle_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    for body, skey, mode, z0, vz0 in (
        ("Moon", "lmde", "POWERED_PRECISION", 450.0, -20.0),
        ("Earth", "merlin_fins", "HOVERSLAM", 650.0, -45.0),
    ):
        v = vehicle_factory.canonical_stack(skey)
        st = SimState6DOF(
            r=np.array([30.0, -25.0, z0]),
            v=np.array([-2.0, 2.0, vz0]),
            q=np.array([0.02, -0.02, 0.0, 0.9996]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * 0.5,
            m_rcs=v.rcs_capacity_kg,
        )
        env = gym_env_factory(body=body)
        configure_gym_env(env, v, EnvConfig(body=body), st, mode_id=CANONICAL_LANDING_MODES.index(mode))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        assert out["terminated"] is True
        assert out["miss_m"] <= (5.0 if mode == "POWERED_PRECISION" else 8.0)
        assert abs(out["vz_m_s"]) <= 1.5

        thr = out["traj_throttle"]
        assert len(thr) > 30
        vz_series = np.abs(out["traj_v"][:, 2])
        q3 = int(0.75 * len(vz_series))

        if mode == "POWERED_PRECISION":
            assert float(np.std(np.diff(thr[5:-5]))) < 0.08
            # Genuine terminal flare: low terminal speed, strictly below descent peak & late-descent mean
            assert float(vz_series[-1]) <= 1.2
            assert float(vz_series[-1]) < float(np.max(vz_series))
            assert float(vz_series[-1]) < float(np.mean(vz_series[q3:-5]))
        else:
            # HOVERSLAM: initial coast (dm_prop == 0), single continuous suicide burn, ground cutoff, no bounce
            mdot = out["traj_mdot_main"]
            assert len(mdot) == len(thr)
            lit = mdot > 1e-6
            assert np.any(~lit[:10]), "Expected initial zero-mdot coasting phase in HOVERSLAM"
            assert np.any(lit), "Expected active suicide burn phase in HOVERSLAM"
            rising = int(np.sum((~lit[:-1]) & lit[1:]))
            assert rising == 1, f"Expected single continuous burn without re-ignition chatter, got {rising}"
            lit_idx = np.flatnonzero(lit)
            assert len(lit_idx) > 10
            assert float(np.std(np.diff(thr[lit_idx[1:-1]]))) < 0.08
            assert float(vz_series[-1]) <= 1.2
            assert float(vz_series[-1]) < float(np.max(vz_series))
            assert float(out["traj_r"][-1, 2]) <= float(out["min_alt_m"]) + 0.15
            assert not bool(lit[-1]), "Expected HOVERSLAM engine cutoff near ground (agl <= 0.20 m / vz >= -0.3)"


@pytest.mark.tier4
def test_t4_12(artifacts_dir: Path, mc_suite_result: Dict[str, Any], tmp_path: Path) -> None:
    from ai_gnc.generate_mission_report import main as gen_report

    # 1. Verify committed M5 artifacts in artifacts/
    for req_file in ("mission_viability_report.md", "mc_evaluation_summary.json", "trajectories_summary.json"):
        p = artifacts_dir / req_file
        assert p.exists(), f"Missing M5 artifact: {p}"
        assert p.stat().st_size > 50

    art_md = (artifacts_dir / "mission_viability_report.md").read_text(encoding="utf-8")
    assert "56" in art_md and "11,102" in art_md
    assert "24 -> 64" not in art_md

    art_plots = list(artifacts_dir.glob("*.png")) + list(artifacts_dir.glob("*.gif"))
    assert len(art_plots) >= 2 and all(p.stat().st_size > 1024 for p in art_plots)

    # 2. Verify live regeneration into isolated tmp_path without mutating artifacts/
    work = tmp_path / "live_report"
    work.mkdir(parents=True, exist_ok=True)
    for fn in ("flight_student.onnx", "flight_controller.h"):
        shutil.copy2(artifacts_dir / fn, work / fn)
    shutil.copy2(mc_suite_result["summary_json"], work / "mc_evaluation_summary.json")
    gen_report(artifacts_dir=work)
    assert (work / "mission_viability_report.md").exists()
    assert (work / "trajectories_summary.json").exists()
    live_plots = list(work.glob("*.png")) + list(work.glob("*.gif"))
    assert len(live_plots) >= 2
