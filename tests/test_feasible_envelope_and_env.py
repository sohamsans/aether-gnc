"""TDD tests for analytical feasibility envelope, domain sampler, and upgraded 6-DOF Gym env."""

from __future__ import annotations

import math
import numpy as np
import pytest

from ai_gnc.guidance_profiles import ALL_ENGINES, FeasibleEnvelopeSampler, build_vehicle_parts, is_mission_feasible
from ai_gnc.obs_spec import LANDING_MODES, OBS_DIM
from ai_gnc.rocket_gym_env import RocketLanding6DOFEnv
from core.dynamics_6dof import SimState6DOF, quat_to_rot_matrix
from core.environment_hazards import EnvConfig
from core.vehicle_assembler import VehicleAssembler


def _assemble_engine(engine_id: str, tank_id: str = "tank_cryo_med", with_fins: bool = False):
    parts = ["nosecone_aero", "payload_bay_std", tank_id]
    if with_fins:
        parts.append("grid_fin_ti")
    parts.append("rcs_pod_n2")
    if engine_id != "engine_cluster_quad":
        parts.append("tvc_actuator_2axis")
    parts.extend([engine_id, "landing_legs_quad"])
    return VehicleAssembler().assemble(parts)


def _nominal_state(vehicle, agl: float = 400.0, vz: float = -25.0, prop_alpha: float = 1.0, rcs_alpha: float = 1.0):
    return SimState6DOF(
        r=np.array([25.0, -20.0, agl], dtype=np.float64),
        v=np.array([-2.0, 2.0, vz], dtype=np.float64),
        q=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        omega=np.zeros(3, dtype=np.float64),
        m_prop=vehicle.propellant_capacity_kg * prop_alpha,
        m_rcs=vehicle.rcs_capacity_kg * rcs_alpha,
    )


def test_is_mission_feasible_analytical_gates() -> None:
    lmde = _assemble_engine("engine_lmde_apollo")
    rl10 = _assemble_engine("engine_rl10c")
    merlin = _assemble_engine("engine_merlin_1d")
    quad = _assemble_engine("engine_cluster_quad")
    methalox_med = _assemble_engine("engine_methalox_tvc", tank_id="tank_cryo_med")

    # 1. Wet LMDE rejected on Earth (TWR < 1.25)
    ok, rep = is_mission_feasible(lmde, EnvConfig(body="Earth"), _nominal_state(lmde), "POWERED_PRECISION")
    assert not ok, f"Expected wet LMDE on Earth infeasible, got {rep}"

    # 2. Wet LMDE on Mars: rejected at prop_alpha=1.0, accepted at prop_alpha=0.45
    ok_wet, _ = is_mission_feasible(lmde, EnvConfig(body="Mars"), _nominal_state(lmde, prop_alpha=1.0), "POWERED_PRECISION")
    ok_light, rep_light = is_mission_feasible(
        lmde, EnvConfig(body="Mars"), _nominal_state(lmde, prop_alpha=0.45), "POWERED_PRECISION"
    )
    assert not ok_wet
    assert ok_light, f"Expected LMDE Mars prop_alpha=0.45 feasible, got {rep_light}"

    # 3. GLIDESLOPE_AERO rejected on airless Moon, accepted on Earth/Mars/Titan with atmosphere
    ok_moon_aero, _ = is_mission_feasible(rl10, EnvConfig(body="Moon"), _nominal_state(rl10), "GLIDESLOPE_AERO")
    assert not ok_moon_aero

    # 4. 50 Hz velocity-quantum ceiling: Methalox on Moon at prop_alpha=0.3 fails (> 0.65 m/s per tick)
    ok_meth_moon, rep_meth = is_mission_feasible(
        methalox_med, EnvConfig(body="Moon"), _nominal_state(methalox_med, prop_alpha=0.30), "HOVERSLAM"
    )
    assert not ok_meth_moon, f"Expected Methalox Moon light HOVERSLAM rejected, got {rep_meth}"

    # 5. Powered precision passes for LMDE/RL10C on Moon
    ok_lmde_moon, _ = is_mission_feasible(lmde, EnvConfig(body="Moon"), _nominal_state(lmde), "POWERED_PRECISION")
    ok_rl10_moon, _ = is_mission_feasible(rl10, EnvConfig(body="Moon"), _nominal_state(rl10), "POWERED_PRECISION")
    assert ok_lmde_moon and ok_rl10_moon

    # 6. Hoverslam passes for Merlin/Methalox on Earth and QuadSD on Moon/Mars
    ok_merlin_earth, rep_me = is_mission_feasible(
        merlin, EnvConfig(body="Earth"), _nominal_state(merlin, agl=550.0, vz=-35.0), "HOVERSLAM"
    )
    ok_meth_earth, rep_mt = is_mission_feasible(
        methalox_med, EnvConfig(body="Earth"), _nominal_state(methalox_med, agl=550.0, vz=-35.0), "HOVERSLAM"
    )
    ok_quad_moon, rep_qm = is_mission_feasible(
        quad, EnvConfig(body="Moon"), _nominal_state(quad, agl=500.0, vz=-30.0), "HOVERSLAM"
    )
    ok_quad_mars, rep_qma = is_mission_feasible(
        quad, EnvConfig(body="Mars"), _nominal_state(quad, agl=500.0, vz=-30.0), "HOVERSLAM"
    )
    assert ok_merlin_earth, rep_me
    assert ok_meth_earth, rep_mt
    assert ok_quad_moon, rep_qm
    assert ok_quad_mars, rep_qma


def test_feasible_envelope_sampler_covers_all_modes_and_engines() -> None:
    sampler = FeasibleEnvelopeSampler()
    rng = np.random.default_rng(2026)

    seen_bodies = set()
    seen_engines = set()
    for mode in LANDING_MODES:
        for _ in range(8):
            body, parts, env_cfg, init_st, mode_id, report = sampler.sample(rng, mode=mode)
            assert report["feasible"] is True
            assert LANDING_MODES[mode_id] == mode
            vehicle = VehicleAssembler().assemble(parts)
            ok, check_rep = is_mission_feasible(vehicle, env_cfg, init_st, mode_id)
            assert ok, check_rep
            seen_bodies.add(body)
            for p in parts:
                if p.startswith("engine_"):
                    seen_engines.add(p)

    assert len(seen_bodies) >= 4
    assert len(seen_engines) >= 4


def test_env_reset_step_wind_terrain_cutoff_and_aux_isolation() -> None:
    env = RocketLanding6DOFEnv(randomize=True)
    obs, info = env.reset(seed=99)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert "mode" in info and "body" in info

    # Verify allocator.reset() zeroes TVC gimbal state on reset
    for act in env.allocator.actuators:
        if hasattr(act, "delta_p"):
            act.delta_p = 0.08
            act.delta_y = -0.08
    obs, _ = env.reset(seed=100, randomize=False)
    for act in env.allocator.actuators:
        if hasattr(act, "delta_p"):
            assert act.delta_p == 0.0 and act.delta_y == 0.0

    # Verify zero throttle floor in HOVERSLAM: commanding a[2]=-1.0 burns zero main propellant
    obs, _ = env.reset(seed=11, randomize=True, mode="HOVERSLAM")
    m_prop_before = env.state.m_prop
    obs2, rew, term, trunc, info2 = env.step(np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert obs2.shape == (OBS_DIM,)
    assert env.state.m_prop == pytest.approx(m_prop_before, abs=1e-9)
    assert np.isfinite(rew)

    # Verify step_wind advances OU gust in atmospheric env when gust_scale > 0
    env_wind = RocketLanding6DOFEnv(
        body="Earth",
        env_config=EnvConfig(body="Earth", wind_base_vec=(5.0, 0.0, 0.0), gust_scale=1.0),
    )
    env_wind.reset(seed=7)
    g0 = env_wind.env._gust_unit.copy()
    env_wind.step(np.zeros(6, dtype=np.float32))
    assert not np.allclose(env_wind.env._gust_unit, g0)

    # Verify terrain-aware termination & strict touchdown criteria
    env_terr = RocketLanding6DOFEnv(
        body="Moon",
        env_config=EnvConfig(body="Moon", terrain_amp_m=5.0, terrain_seed=4),
    )
    env_terr.reset(seed=12)
    # Place off-pad (r > 5 m) at terrain + 0.05 m -> must terminate on terrain contact!
    x_off, y_off = 30.0, 20.0
    z_terr = env_terr.env.terrain_elevation(x_off, y_off)
    env_terr.state = SimState6DOF(
        r=np.array([x_off, y_off, z_terr + 0.05], dtype=np.float64),
        v=np.array([0.0, 0.0, -0.5], dtype=np.float64),
        q=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        omega=np.zeros(3, dtype=np.float64),
        m_prop=env_terr.vehicle.propellant_capacity_kg * 0.5,
        m_rcs=env_terr.vehicle.rcs_capacity_kg * 0.5,
    )
    _, rew_crash, term_crash, _, info_crash = env_terr.step(np.array([0.0, 0.0, -1.0, 0.0, 0.0, 0.0]))
    assert term_crash is True
    assert info_crash["safe_landing"] is False
    assert rew_crash == pytest.approx(-200.0)


def test_env_preserves_explicit_mode_when_randomized() -> None:
    env = RocketLanding6DOFEnv(randomize=True, mode="HOVERSLAM")
    for s in (1, 2, 3):
        _, info = env.reset(seed=s)
        assert info["mode"] == "HOVERSLAM"


def test_feasible_envelope_sampler_mode_none_all_engines() -> None:
    sampler = FeasibleEnvelopeSampler()

    for eng in ALL_ENGINES:
        for s in range(20):
            body, parts, env_cfg, init_st, mode_id, report = sampler.sample(
                np.random.default_rng(s), mode=None, vehicle_id=eng
            )
            assert report["feasible"] is True
            vehicle = VehicleAssembler().assemble(parts)
            ok, check_rep = is_mission_feasible(vehicle, env_cfg, init_st, mode_id)
            assert ok, check_rep
            if LANDING_MODES[mode_id] == "HOVERSLAM":
                from core.environment_hazards import EnvironmentHazards

                env_h = EnvironmentHazards(config=env_cfg)
                g_eff = float(-env_h.gravity_vec(0.0)[2])
                p0 = float(env_h.pressure_pa(0.0))
                prop_a = float(np.clip(init_st.m_prop / max(vehicle.propellant_capacity_kg, 1e-6), 0.0, 1.0))
                rcs_a = float(np.clip(init_st.m_rcs / max(vehicle.rcs_capacity_kg, 1e-6), 0.0, 1.0))
                m0, _, _ = vehicle.mass_properties(prop_a, rcs_a)
                t_eff0 = max(0.0, float(vehicle.max_thrust_n) - p0 * float(getattr(vehicle, "nozzle_exit_area_m2", 0.0)))
                a_tot_min = float(vehicle.min_throttle) * t_eff0 / max(m0, 1.0)
                a_z_tot_min = a_tot_min * math.cos(math.radians(22.0))
                agl0 = float(init_st.r[2]) - float(env_h.terrain_elevation(float(init_st.r[0]), float(init_st.r[1])))
                vz0 = float(init_st.v[2])
                v_ig_gnd = math.sqrt(vz0 * vz0 + 2.0 * max(g_eff, 1e-6) * max(agl0, 0.0))
                if a_z_tot_min > 1.05 * g_eff:
                    h_ig_max = min(max(agl0, 0.0), 0.5 * (v_ig_gnd ** 2) / a_z_tot_min)
                    vz_ig = math.sqrt(vz0 * vz0 + 2.0 * max(g_eff, 1e-6) * max(0.0, agl0 - h_ig_max))
                    t_burn_ex = vz_ig / max(a_z_tot_min - g_eff, 0.5)
                    t_coast_ex = max(0.0, (vz_ig + vz0) / max(g_eff, 1e-6))
                else:
                    t_burn_ex = (vz0 + v_ig_gnd) / max(g_eff, 1e-6)
                    t_coast_ex = 0.0
                t_slew = 1.2 if bool(vehicle.actuator_mask[0]) else 1.5
                a_lat = max(a_tot_min, g_eff) * math.sin(math.radians(22.0))
                req_ex = float(np.linalg.norm(init_st.r[0:2] + init_st.v[0:2] * (t_coast_ex + 0.5 * t_burn_ex)))
                cap_slew = 0.25 * a_lat * (max(0.0, t_burn_ex - t_slew) ** 2)
                assert req_ex <= cap_slew + 1e-6, f"{eng} {body} s={s}: req_ex={req_ex:.2f} > cap_slew={cap_slew:.2f}"

    for body, eng in (("Mars", "engine_lmde_apollo"), ("Earth", "engine_cluster_quad")):
        for s in range(10):
            b_out, parts, env_cfg, init_st, mode_id, report = sampler.sample(
                np.random.default_rng(100 + s), mode=None, body=body, vehicle_id=eng
            )
            assert b_out == body
            assert eng in parts
            assert report["feasible"] is True

    with pytest.raises(ValueError):
        sampler.sample(np.random.default_rng(0), mode=None, body="Earth", vehicle_id="engine_lmde_apollo")


def test_env_reset_randomize_false_restores_default_vehicle() -> None:
    default_parts = build_vehicle_parts("engine_lmde_apollo", with_grid_fins=False)
    env = RocketLanding6DOFEnv(body="Moon", part_ids=default_parts, randomize=True)
    default_thrust = float(env.vehicle.max_thrust_n)

    env.reset(seed=5100, randomize=True, mode="HOVERSLAM")
    assert list(env.vehicle.part_ids) != default_parts

    env.reset(seed=100, randomize=False)
    assert list(env.vehicle.part_ids) == default_parts
    assert env.vehicle.max_thrust_n == pytest.approx(default_thrust)
    assert env.env.body_name == "Moon"
    has_tvc_alloc = any(a.name == "tvc_gimbal" for a in env.allocator.actuators)
    has_fin_alloc = any(a.name == "aero_grid_fins" for a in env.allocator.actuators)
    assert has_tvc_alloc == bool(env.vehicle.actuator_mask[0])
    assert has_fin_alloc == bool(env.vehicle.actuator_mask[3])


