"""Milestone 1 TDD Tests (Tasks 1.1 & 1.2): Planetary thermodynamics, wind, aero, nozzle & clamping."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from core.dynamics_6dof import Dynamics6DOF, SimState6DOF
from core.environment_hazards import EnvConfig, EnvironmentHazards
from core.vehicle_assembler import VehicleAssembler

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_celestial_bodies_thermodynamics_schema() -> None:
    with open(CONFIG_DIR / "celestial_bodies.json", "r", encoding="utf-8") as f:
        bodies = json.load(f)

    expected = {
        "Earth": (287.05, 288.15, 1.40),
        "Mars": (188.92, 210.0, 1.30),
        "Titan": (296.80, 93.7, 1.40),
        "Moon": (0.0, 100.0, 1.40),
        "Europa": (0.0, 100.0, 1.40),
    }
    for name, (r_gas, t_surf, gamma) in expected.items():
        b = bodies[name]
        assert math.isclose(float(b["gas_constant_j_kg_k"]), r_gas, rel_tol=1e-4)
        assert math.isclose(float(b["surface_temp_k"]), t_surf, rel_tol=1e-4)
        assert math.isclose(float(b["gamma"]), gamma, rel_tol=1e-4)


def test_env_config_gravity_pressure_speed_of_sound_and_reset() -> None:
    env_moon = EnvironmentHazards("Moon")
    assert isinstance(env_moon.config, EnvConfig)
    assert env_moon.config.body == "Moon"
    assert math.isclose(env_moon.pressure_pa(0.0), 0.0, abs_tol=1e-9)
    assert math.isclose(env_moon.speed_of_sound(0.0), 340.0, rel_tol=1e-6)

    # Inverse-square gravity + gravity_scale
    cfg_scaled = EnvConfig(body="Moon", gravity_scale=1.25)
    env_scaled = EnvironmentHazards(config=cfg_scaled)
    g_surf = env_scaled.gravity_vec(0.0)
    assert np.allclose(g_surf, [0.0, 0.0, -1.62 * 1.25], rtol=1e-6)
    r_moon = 1737400.0
    alt = 100000.0
    g_alt = env_scaled.gravity_vec(alt)
    expected_g_alt = -1.62 * 1.25 * (r_moon / (r_moon + alt)) ** 2
    assert math.isclose(g_alt[2], expected_g_alt, rel_tol=1e-6)

    # Reset reloads Mars constants cleanly
    env_scaled.reset(seed=7, config=EnvConfig(body="Mars", rho_scale=1.5, terrain_amp_m=0.0))
    assert env_scaled.body_name == "Mars"
    assert env_scaled.has_atmosphere is True
    assert math.isclose(env_scaled.atmospheric_density(0.0), env_scaled.atmosphere_density(0.0), rel_tol=1e-9)
    assert math.isclose(env_scaled.atmospheric_density(0.0), 0.020 * 1.5, rel_tol=1e-5)
    assert math.isclose(env_scaled.pressure_pa(0.0), 610.0 * 1.5, rel_tol=1e-4)
    assert math.isclose(env_scaled.speed_of_sound(0.0), math.sqrt(1.30 * 188.92 * 210.0), rel_tol=1e-4)
    assert math.isclose(env_scaled.terrain_elevation(150.0, -200.0), 0.0, abs_tol=1e-9)

    # Earth & Titan pressures + rho_scale==0 guard
    env_earth = EnvironmentHazards("Earth")
    assert math.isclose(env_earth.pressure_pa(0.0), 101325.0, rel_tol=1e-4)
    assert math.isclose(env_earth.speed_of_sound(0.0), math.sqrt(1.40 * 287.05 * 288.15), rel_tol=1e-4)

    env_titan = EnvironmentHazards("Titan")
    assert math.isclose(env_titan.pressure_pa(0.0), 146700.0, rel_tol=1e-4)
    assert math.isclose(env_titan.speed_of_sound(0.0), math.sqrt(1.40 * 296.80 * 93.7), rel_tol=1e-4)

    env_zero_rho = EnvironmentHazards("Earth", config=EnvConfig(body="Earth", rho_scale=0.0))
    assert env_zero_rho.atmospheric_density(0.0) == 0.0
    assert env_zero_rho.pressure_pa(0.0) == 0.0


def test_step_consistent_wind_determinism_and_shear() -> None:
    cfg = EnvConfig(
        body="Earth",
        wind_base_vec=(8.0, -4.0, 0.0),
        gust_scale=1.0,
        wind_shear_alpha=0.14,
    )
    env = EnvironmentHazards("Earth", config=cfg, seed=123)

    # Without step_wind, 4 consecutive evaluations (simulating RK4 k1..k4) must match bit-for-bit
    w1 = env.wind_velocity(np.array([10.0, -5.0, 100.0]), t=1.0)
    w2 = env.wind_velocity(np.array([10.0, -5.0, 100.0]), t=1.0)
    w3 = env.wind_velocity(100.0, t=1.0)
    w4 = env.wind_velocity(100.0, t=1.0)
    assert np.allclose(w1, w2, atol=0.0)
    assert np.allclose(w1, w3, atol=0.0)
    assert np.allclose(w1, w4, atol=0.0)
    assert np.allclose(w1, [8.0, -4.0, 0.0], atol=1e-9)

    # Wind shear bounds [0.5, 2.0]
    w_low = env.wind_velocity(0.0, gust_scale=0.0)
    assert np.allclose(w_low, np.array([8.0, -4.0, 0.0]) * (0.01 ** 0.14), rtol=1e-6)
    w_high = env.wind_velocity(1e8, gust_scale=0.0)
    assert np.allclose(w_high, np.array([8.0, -4.0, 0.0]) * 2.0, rtol=1e-6)

    # step_wind advances OU gust once per outer dt, and 4 RK4 calls after remain identical
    env.step_wind(0.02)
    wa = env.wind_velocity(np.array([0.0, 0.0, 100.0]), t=1.02)
    wb = env.wind_velocity(np.array([0.0, 0.0, 100.0]), t=1.02)
    assert np.allclose(wa, wb, atol=0.0)
    assert not np.allclose(wa, w1, atol=1e-6)

    # Override gust_scale works even if config.gust_scale == 0
    env_quiet = EnvironmentHazards("Earth", config=EnvConfig(body="Earth", wind_base_vec=(5.0, 0.0, 0.0), gust_scale=0.0), seed=9)
    env_quiet.step_wind(0.02)
    assert np.allclose(env_quiet.wind_velocity(100.0), [5.0, 0.0, 0.0], atol=1e-9)
    assert not np.allclose(env_quiet.wind_velocity(100.0, gust_scale=1.5), [5.0, 0.0, 0.0], atol=1e-6)

    # dt <= 0.0 on an atmospheric body must preserve current gust state (not reset to zero)
    gust_before = env.step_wind(0.05)
    assert np.linalg.norm(gust_before) > 1e-6
    gust_zero_dt = env.step_wind(0.0)
    gust_neg_dt = env.step_wind(-0.02)
    assert np.allclose(gust_zero_dt, gust_before, atol=0.0)
    assert np.allclose(gust_neg_dt, gust_before, atol=0.0)
    assert np.allclose(env.wind_velocity(100.0, t=1.07), np.array([8.0, -4.0, 0.0]) + gust_before, atol=1e-9)


def test_parts_catalog_and_vehicle_assembler_multi_engine_and_aero() -> None:
    with open(CONFIG_DIR / "parts_catalog.json", "r", encoding="utf-8") as f:
        catalog = {p["id"]: p for p in json.load(f)["parts"]}

    expected_ae = {
        "engine_lmde_apollo": 0.0729,
        "engine_rl10c": 0.3546,
        "engine_cluster_quad": 0.5226,
        "engine_merlin_1d": 0.7776,
        "engine_methalox_tvc": 1.4657,
    }
    for pid, ae in expected_ae.items():
        assert math.isclose(float(catalog[pid]["nozzle_exit_area_m2"]), ae, rel_tol=1e-5)

    for pid in ("nosecone_aero", "payload_bay_std", "tank_cryo_med", "tank_cryo_large", "grid_fin_ti", "landing_legs_quad"):
        assert "cd_base" in catalog[pid]

    assembler = VehicleAssembler()
    # Multi-engine stack should accumulate without overwriting earlier engines
    v_multi = assembler.assemble(
        ["nosecone_aero", "grid_fin_ti", "payload_bay_std", "tank_cryo_med", "engine_rl10c", "engine_lmde_apollo"],
        payload_mass_kg=500.0,
    )
    t1 = 106000.0
    t2 = 45040.0
    t_tot = t1 + t2
    assert math.isclose(v_multi.max_thrust_n, t_tot, rel_tol=1e-6)
    assert v_multi.num_engines == 2
    assert math.isclose(v_multi.nozzle_exit_area_m2, 0.3546 + 0.0729, rel_tol=1e-5)
    assert math.isclose(v_multi.isp_vac_s, (t1 * 453.8 + t2 * 311.0) / t_tot, rel_tol=1e-5)
    assert math.isclose(v_multi.isp_sl_s, (t1 * 300.0 + t2 * 260.0) / t_tot, rel_tol=1e-5)
    assert math.isclose(v_multi.min_throttle, (t1 * 0.10 + t2 * 0.10) / t_tot, rel_tol=1e-5)

    # Aero geometry & CP-CG tail-first descent stability with grid fins
    assert math.isclose(v_multi.diameter_m, 2.4, rel_tol=1e-6)
    assert math.isclose(v_multi.frontal_area_m2, math.pi * 1.2 * 1.2, rel_tol=1e-6)
    _, z_cg_wet, _ = v_multi.mass_properties(1.0, 1.0)
    assert v_multi.z_cp_descent_m > z_cg_wet
    assert v_multi.z_cp_ascent_m < v_multi.z_cp_descent_m
    assert v_multi.tvc_lever_arm_m >= 0.5
    assert v_multi.cd_base > 0.45


def test_titan_lmde_backpressure_and_aux_preservation() -> None:
    assembler = VehicleAssembler()
    v = assembler.assemble(["payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "engine_lmde_apollo"], payload_mass_kg=400.0)
    env = EnvironmentHazards("Titan")
    dyn = Dynamics6DOF(v, env)

    p_titan = env.pressure_pa(0.0)
    m_wet, _, _ = v.mass_properties(1.0, 1.0)
    t_eff_full = v.max_thrust_n - p_titan * v.nozzle_exit_area_m2
    twr_sl = t_eff_full / (m_wet * 1.352)
    assert twr_sl > 1.8

    # At 10% throttle on Titan surface: F_raw = 4504 N < p_titan * A_e (~10694 N) -> T_eff == 0
    # Phantom TVC lateral force & torque must zero out, while aux_torque_body (RCS) must be preserved
    f_main_10 = np.array([400.0, -300.0, 4504.0])
    tau_main_10 = np.array([900.0, 1200.0, 0.0])
    tau_aux = np.array([0.0, 0.0, 250.0])

    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 0.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg,
        m_rcs=v.rcs_capacity_kg,
    )
    s1 = dyn.step(
        s0,
        f_main_10,
        tau_main_10,
        mdot_main=1.5,
        mdot_rcs=0.2,
        dt=0.02,
        aux_force_body=np.zeros(3),
        aux_torque_body=tau_aux,
    )
    # Only gravity acts vertically; zero phantom lateral X/Y thrust acceleration
    assert abs(s1.v[0]) < 1e-9
    assert abs(s1.v[1]) < 1e-9
    assert s1.v[2] < 0.0
    # Zero phantom TVC pitch/yaw angular acceleration; RCS roll torque preserved
    assert abs(s1.omega[0]) < 1e-9
    assert abs(s1.omega[1]) < 1e-9
    assert s1.omega[2] > 0.0


def test_aerodynamic_cd_scale_normal_force_and_propellant_clamping() -> None:
    assembler = VehicleAssembler()
    v = assembler.assemble(["nosecone_aero", "grid_fin_ti", "payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "engine_merlin_1d"])

    # Compare cd_scale=1.0 vs cd_scale=2.0 in pure axial descent
    s_axial = SimState6DOF(
        r=np.array([0.0, 0.0, 1000.0]),
        v=np.array([0.0, 0.0, -100.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg,
        m_rcs=v.rcs_capacity_kg,
    )
    dyn1 = Dynamics6DOF(v, EnvironmentHazards("Earth", EnvConfig(body="Earth", gravity_scale=0.0, cd_scale=1.0)))
    dyn2 = Dynamics6DOF(v, EnvironmentHazards("Earth", EnvConfig(body="Earth", gravity_scale=0.0, cd_scale=2.0)))
    s1 = dyn1.step(s_axial, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=0.02)
    s2 = dyn2.step(s_axial, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=0.02)
    dv1 = s1.v[2] - (-100.0)
    dv2 = s2.v[2] - (-100.0)
    assert math.isclose(dv2 / dv1, 2.0, rel_tol=1e-2)

    # Lateral body velocity -> C_N = 1.6 normal force opposes vx & restoring torque pitches nose up/tail into wind
    s_lat = SimState6DOF(
        r=np.array([0.0, 0.0, 500.0]),
        v=np.array([40.0, 0.0, -80.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg,
        m_rcs=v.rcs_capacity_kg,
    )
    s_lat_next = dyn1.step(s_lat, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=0.02)
    assert s_lat_next.v[0] < 40.0
    # z_cp > z_cg and F_x < 0 -> r_cp x F = [0, 0, +dz] x [-Fx, 0, 0] -> -My (negative omega_y)
    # Wait: (+z) x (-x) = -y! So omega_y < 0 tilts +Z body axis toward -X (away from +X wind? Wait:
    # qy > 0 tilts +Z toward +X; qy < 0 tilts +Z toward -X (so bottom -Z moves toward +X, tail-first!).
    assert s_lat_next.omega[1] < 0.0

    # Mid-step main propellant exhaustion clamps main force/torque without erasing aux RCS torque
    dyn_moon = Dynamics6DOF(v, EnvironmentHazards("Moon", EnvConfig(body="Moon", gravity_scale=0.0)))
    s_low_fuel = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=0.1,
        m_rcs=10.0,
    )
    s_exhausted = dyn_moon.step(
        s_low_fuel,
        force_body=np.array([0.0, 0.0, 500000.0]),
        torque_body=np.array([5000.0, 0.0, 0.0]),
        mdot_main=100.0,
        mdot_rcs=1.0,
        dt=0.02,
        aux_force_body=np.zeros(3),
        aux_torque_body=np.array([0.0, 0.0, 400.0]),
    )
    assert s_exhausted.m_prop >= 0.0
    assert s_exhausted.m_rcs >= 0.0
    assert s_exhausted.omega[2] > 0.0
    # Repeat with zero main fuel from start -> strictly zero main acceleration, aux preserved
    s_empty_main = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=0.0,
        m_rcs=10.0,
    )
    s_after = dyn_moon.step(
        s_empty_main,
        force_body=np.array([0.0, 0.0, 500000.0]),
        torque_body=np.array([5000.0, 0.0, 0.0]),
        mdot_main=100.0,
        mdot_rcs=1.0,
        dt=0.02,
        aux_force_body=np.zeros(3),
        aux_torque_body=np.array([0.0, 0.0, 400.0]),
    )
    assert np.allclose(s_after.v, 0.0, atol=1e-9)
    assert abs(s_after.omega[0]) < 1e-9
    assert s_after.omega[2] > 0.0

    # m_rcs == 0 clamps aux when mdot_rcs > 0, but preserves aux aero fin torque when mdot_rcs == 0
    s_empty_rcs = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=100.0,
        m_rcs=0.0,
    )
    s_rcs_clamped = dyn_moon.step(
        s_empty_rcs,
        force_body=np.zeros(3),
        torque_body=np.zeros(3),
        mdot_main=0.0,
        mdot_rcs=1.0,
        dt=0.02,
        aux_force_body=np.array([100.0, 0.0, 0.0]),
        aux_torque_body=np.array([0.0, 0.0, 400.0]),
    )
    assert np.allclose(s_rcs_clamped.v, 0.0, atol=1e-9)
    assert np.allclose(s_rcs_clamped.omega, 0.0, atol=1e-9)

    s_fins_preserved = dyn_moon.step(
        s_empty_rcs,
        force_body=np.zeros(3),
        torque_body=np.zeros(3),
        mdot_main=0.0,
        mdot_rcs=0.0,
        dt=0.02,
        aux_force_body=np.zeros(3),
        aux_torque_body=np.array([0.0, 0.0, 400.0]),
    )
    assert s_fins_preserved.omega[2] > 0.0

    # air_relative_state helper consistency
    env_w = EnvironmentHazards("Earth", EnvConfig(body="Earth", wind_base_vec=(10.0, 0.0, 0.0)))
    dyn_w = Dynamics6DOF(v, env_w)
    air_vel_b, air_spd, rho_w, q_w = dyn_w.air_relative_state(s_lat, t=0.0)
    assert math.isclose(air_spd, float(np.linalg.norm(s_lat.v - env_w.wind_velocity(s_lat.r, 0.0))), rel_tol=1e-9)
    assert math.isclose(q_w, 0.5 * rho_w * air_spd * air_spd, rel_tol=1e-9)
    assert air_vel_b.shape == (3,)


def test_rk4_partial_step_main_propellant_exhaustion_impulse_conservation() -> None:
    assembler = VehicleAssembler()
    v = assembler.assemble(["payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "engine_merlin_1d"])
    env = EnvironmentHazards("Moon", EnvConfig(body="Moon", gravity_scale=0.0))
    dyn = Dynamics6DOF(v, env)

    dt = 0.02
    mdot_main = 100.0
    f_cmd = np.array([0.0, 0.0, 500000.0])
    tau_cmd = np.array([5000.0, 0.0, 0.0])

    for m_prop in (1e-6, 0.01, 0.1, 1.02):
        frac = m_prop / (mdot_main * dt)
        s0 = SimState6DOF(
            r=np.array([0.0, 0.0, 100.0]),
            v=np.zeros(3),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=m_prop,
            m_rcs=10.0,
        )
        s1 = dyn.step(s0, f_cmd, tau_cmd, mdot_main=mdot_main, mdot_rcs=0.0, dt=dt)

        m_avg, _, inertia_avg = v.mass_properties(
            0.5 * m_prop / max(v.propellant_capacity_kg, 1e-6),
            10.0 / max(v.rcs_capacity_kg, 1e-6),
        )
        expected_dv = frac * f_cmd[2] * dt / m_avg
        expected_dwx = frac * tau_cmd[0] * dt / inertia_avg[0, 0]

        assert s1.m_prop == 0.0
        assert abs(s1.v[2] - expected_dv) / expected_dv < 1e-2
        assert abs(s1.omega[0] - expected_dwx) / expected_dwx < 1e-2

    # Atmospheric backpressure must be subtracted from unscaled T_raw before main_frac scaling
    env_earth = EnvironmentHazards("Earth", EnvConfig(body="Earth", gravity_scale=0.0))
    dyn_earth = Dynamics6DOF(v, env_earth)
    p_atm = env_earth.pressure_pa(0.0)
    t_eff_expected = max(0.0, f_cmd[2] - p_atm * v.nozzle_exit_area_m2)
    m_prop_tiny = 0.01
    frac_tiny = m_prop_tiny / (mdot_main * dt)
    s_atm0 = SimState6DOF(
        r=np.array([0.0, 0.0, 0.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=m_prop_tiny,
        m_rcs=10.0,
    )
    s_atm1 = dyn_earth.step(s_atm0, f_cmd, np.zeros(3), mdot_main=mdot_main, mdot_rcs=0.0, dt=dt)
    m_avg_atm, _, _ = v.mass_properties(
        0.5 * m_prop_tiny / max(v.propellant_capacity_kg, 1e-6),
        10.0 / max(v.rcs_capacity_kg, 1e-6),
    )
    expected_dv_atm = frac_tiny * t_eff_expected * dt / m_avg_atm
    assert s_atm1.m_prop == 0.0
    assert abs(s_atm1.v[2] - expected_dv_atm) / expected_dv_atm < 1e-2


def test_rk4_partial_step_rcs_exhaustion_impulse_conservation() -> None:
    assembler = VehicleAssembler()
    v = assembler.assemble(["payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "engine_merlin_1d"])
    env = EnvironmentHazards("Moon", EnvConfig(body="Moon", gravity_scale=0.0))
    dyn = Dynamics6DOF(v, env)

    dt = 0.02
    mdot_rcs = 5.0
    tau_aux = np.array([0.0, 0.0, 4500.0])

    for m_rcs in (1e-6, 0.001, 0.01, 0.051):
        frac = m_rcs / (mdot_rcs * dt)
        s0 = SimState6DOF(
            r=np.array([0.0, 0.0, 100.0]),
            v=np.zeros(3),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=100.0,
            m_rcs=m_rcs,
        )
        s1 = dyn.step(
            s0,
            force_body=np.zeros(3),
            torque_body=np.zeros(3),
            mdot_main=0.0,
            mdot_rcs=mdot_rcs,
            dt=dt,
            aux_force_body=np.zeros(3),
            aux_torque_body=tau_aux,
        )

        _, _, inertia_avg = v.mass_properties(
            100.0 / max(v.propellant_capacity_kg, 1e-6),
            0.5 * m_rcs / max(v.rcs_capacity_kg, 1e-6),
        )
        expected_dwz = frac * tau_aux[2] * dt / inertia_avg[2, 2]

        assert s1.m_rcs == 0.0
        assert abs(s1.omega[2] - expected_dwz) / expected_dwz < 1e-2

    # When mdot_rcs == 0.0 (e.g. AeroGridFins), low m_rcs must not scale down aux torque
    s_fins = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=100.0,
        m_rcs=0.001,
    )
    s_fins_next = dyn.step(
        s_fins,
        force_body=np.zeros(3),
        torque_body=np.zeros(3),
        mdot_main=0.0,
        mdot_rcs=0.0,
        dt=dt,
        aux_force_body=np.zeros(3),
        aux_torque_body=tau_aux,
    )
    _, _, inertia_fins = v.mass_properties(
        100.0 / max(v.propellant_capacity_kg, 1e-6),
        0.001 / max(v.rcs_capacity_kg, 1e-6),
    )
    expected_dwz_fins = tau_aux[2] * dt / inertia_fins[2, 2]
    assert s_fins_next.m_rcs == 0.001
    assert abs(s_fins_next.omega[2] - expected_dwz_fins) / expected_dwz_fins < 1e-2
