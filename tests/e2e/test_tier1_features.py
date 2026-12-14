"""Tier 1: Feature happy-path equivalence-class E2E tests (80 tests: F01-F16 x 5)."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from conftest import (
    CANONICAL_BODIES,
    CANONICAL_ENGINES,
    CANONICAL_LANDING_MODES,
    EXPECTED_ACT_DIM,
    EXPECTED_OBS_DIM,
    VEHICLE_STACKS,
    compile_c99_header,
    configure_gym_env,
    quat_tilt_deg,
)


# ============================================================================
# F01: Per-body thermodynamics & gravity scaling
# ============================================================================


@pytest.mark.tier1
def test_t1_f01_01(configs: Dict[str, Any], env_factory: Any) -> None:
    bodies_cfg = configs["celestial_bodies"]
    for body in CANONICAL_BODIES:
        assert body in bodies_cfg, f"Missing body {body} in celestial_bodies.json"
        b_cfg = bodies_cfg[body]
        for key in ("gas_constant_j_kg_k", "surface_temp_k", "gamma"):
            assert key in b_cfg, f"Missing {key} for {body}"
        env = env_factory(body=body)
        assert env.body_name == body
        if b_cfg["has_atmosphere"]:
            assert float(b_cfg["gas_constant_j_kg_k"]) > 0.0
            assert float(b_cfg["gamma"]) > 1.0
            assert float(b_cfg["surface_temp_k"]) > 0.0


@pytest.mark.tier1
def test_t1_f01_02(env_factory: Any) -> None:
    env = env_factory(body="Mars", gravity_scale=1.15)
    g = env.gravity_vec(0.0)
    assert g.shape == (3,)
    np.testing.assert_allclose(g, np.array([0.0, 0.0, -3.72076 * 1.15]), atol=1e-6)


@pytest.mark.tier1
def test_t1_f01_03(env_factory: Any) -> None:
    env = env_factory(body="Moon")
    g = env.gravity_vec(altitude_m=173740.0)  # 0.1 * R_moon -> (1/1.1)^2 = 1/1.21
    assert abs(float(g[2]) - (-1.62 / 1.21)) < 1e-5


@pytest.mark.tier1
def test_t1_f01_04(configs: Dict[str, Any], env_factory: Any) -> None:
    expected_p = {"Earth": 101325.0, "Mars": 610.0, "Titan": 146700.0}
    bodies_cfg = configs["celestial_bodies"]
    for body, p_ref in expected_p.items():
        env = env_factory(body=body)
        p0 = float(env.pressure_pa(0.0))
        a0 = float(env.speed_of_sound(0.0))
        assert abs(p0 - p_ref) / p_ref < 0.01, f"{body} pressure mismatch: {p0} vs {p_ref}"
        b = bodies_cfg[body]
        a_ref = math.sqrt(float(b["gamma"]) * float(b["gas_constant_j_kg_k"]) * float(b["surface_temp_k"]))
        assert abs(a0 - a_ref) / a_ref < 0.01, f"{body} speed of sound mismatch: {a0} vs {a_ref}"


@pytest.mark.tier1
def test_t1_f01_05(env_factory: Any) -> None:
    from core.environment_hazards import EnvConfig

    env = env_factory(body="Moon")
    assert env.has_atmosphere is False
    env.reset(seed=7, config=EnvConfig(body="Titan", rho_scale=1.2))
    assert env.body_name == "Titan"
    assert env.has_atmosphere is True
    assert abs(float(env.atmospheric_density(0.0)) - 5.3 * 1.2) < 1e-4
    assert abs(float(env.pressure_pa(0.0)) - 146700.0 * 1.2) < 1.0


# ============================================================================
# F02: Step-consistent 3D wind & gust/shear model
# ============================================================================


@pytest.mark.tier1
def test_t1_f02_01(env_factory: Any) -> None:
    env = env_factory(body="Mars", wind_base_vec=(-8.5, 6.2, 0.0), wind_shear_alpha=0.0, gust_scale=0.0)
    w = env.wind_velocity(np.array([0.0, 0.0, 100.0]))
    np.testing.assert_allclose(w, np.array([-8.5, 6.2, 0.0]), atol=1e-6)


@pytest.mark.tier1
def test_t1_f02_02(env_factory: Any) -> None:
    env = env_factory(body="Earth", wind_base_vec=(10.0, 0.0, 0.0), wind_shear_alpha=0.20, gust_scale=0.0)
    w100 = env.wind_velocity(100.0)
    w400 = env.wind_velocity(400.0)
    assert float(w400[0]) > float(w100[0])
    assert abs(float(w400[0]) - 10.0 * (400.0 / 100.0) ** 0.20) < 1e-4


@pytest.mark.tier1
def test_t1_f02_03(env_factory: Any) -> None:
    env = env_factory(body="Earth", wind_base_vec=(5.0, 0.0, 0.0), gust_scale=1.0, seed=11)
    env.step_wind(0.02)
    r = np.array([10.0, 20.0, 150.0])
    samples = [env.wind_velocity(r, t=1.0).copy() for _ in range(4)]
    for s in samples[1:]:
        assert float(np.max(np.abs(s - samples[0]))) == 0.0


@pytest.mark.tier1
def test_t1_f02_04(env_factory: Any) -> None:
    env = env_factory(body="Earth", wind_base_vec=(5.0, 0.0, 0.0), gust_scale=1.0, seed=21)
    w0 = env.wind_velocity(100.0).copy()
    env.step_wind(0.02)
    w1 = env.wind_velocity(100.0).copy()
    assert float(np.linalg.norm(w1 - w0)) > 1e-6
    assert float(np.linalg.norm(w1)) < 25.0


@pytest.mark.tier1
def test_t1_f02_05(env_factory: Any) -> None:
    env_a = env_factory(body="Titan", gust_scale=1.0, seed=99)
    env_b = env_factory(body="Titan", gust_scale=1.0, seed=99)
    env_a.reset(seed=99)
    env_b.reset(seed=99)
    for _ in range(50):
        va = env_a.step_wind(0.02)
        vb = env_b.step_wind(0.02)
        assert float(np.max(np.abs(va - vb))) < 1e-12


# ============================================================================
# F03: Engine nozzle exit area, vehicle aero geometry & multi-engine fix
# ============================================================================


@pytest.mark.tier1
def test_t1_f03_01(configs: Dict[str, Any]) -> None:
    parts = {p["id"]: p for p in configs["parts_catalog"]["parts"]}
    for eng_id in CANONICAL_ENGINES:
        assert eng_id in parts
        ae = float(parts[eng_id]["nozzle_exit_area_m2"])
        assert 0.05 <= ae <= 2.5, f"Unexpected nozzle_exit_area_m2={ae} for {eng_id}"


@pytest.mark.tier1
def test_t1_f03_02(vehicle_factory: Any) -> None:
    v = vehicle_factory.assemble(["nosecone_aero", "payload_bay_std", "tank_cryo_large", "engine_merlin_1d"])
    assert abs(v.diameter_m - 2.8) < 1e-6
    assert abs(v.frontal_area_m2 - math.pi * (1.4 ** 2)) < 1e-5
    assert v.cd_base > 0.3


@pytest.mark.tier1
def test_t1_f03_03(vehicle_factory: Any) -> None:
    v_no_fins = vehicle_factory.canonical_stack("rl10c")
    v_fins = vehicle_factory.canonical_stack("rl10c_fins")
    _, z_cg_fins, _ = v_fins.mass_properties(1.0, 1.0)
    assert v_fins.z_cp_descent_m > z_cg_fins
    assert v_fins.z_cp_descent_m > v_no_fins.z_cp_descent_m


@pytest.mark.tier1
def test_t1_f03_04(vehicle_factory: Any) -> None:
    v = vehicle_factory.assemble(["payload_bay_std", "tank_cryo_med", "engine_rl10c", "engine_lmde_apollo"])
    assert v.num_engines == 2
    assert abs(v.max_thrust_n - (106000.0 + 45040.0)) < 1e-2
    assert abs(v.nozzle_exit_area_m2 - (0.3546 + 0.0729)) < 1e-4
    expected_isp = (106000.0 * 453.8 + 45040.0 * 311.0) / (106000.0 + 45040.0)
    assert abs(v.isp_vac_s - expected_isp) < 0.5


@pytest.mark.tier1
def test_t1_f03_05(vehicle_factory: Any) -> None:
    v = vehicle_factory.assemble(["payload_bay_std", "tank_cryo_med", "tvc_actuator_2axis", "engine_lmde_apollo"])
    _, z_cg_wet, _ = v.mass_properties(1.0, 1.0)
    assert abs(v.tvc_lever_arm_m - max(0.5, z_cg_wet - v.nozzle_z_m)) < 1e-3
    assert v.z_cp_ascent_m < z_cg_wet


# ============================================================================
# F04: Parameterized Cd(Mach, AoA) & normal force & sub-step clamping
# ============================================================================


@pytest.mark.tier1
def test_t1_f04_01(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("merlin_fins")
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 1000.0]),
        v=np.array([0.0, 0.0, -80.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    dt = 0.02
    env_lo = env_factory(body="Earth", cd_scale=0.65)
    env_hi = env_factory(body="Earth", cd_scale=1.50)
    s_lo = Dynamics6DOF(v, env_lo).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=dt)
    s_hi = Dynamics6DOF(v, env_hi).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=dt)

    g_z = float(env_lo.gravity_vec(1000.0)[2])
    drag_dv_lo = (float(s_lo.v[2]) - (-80.0)) - g_z * dt
    drag_dv_hi = (float(s_hi.v[2]) - (-80.0)) - g_z * dt
    assert drag_dv_lo > 0.0 and drag_dv_hi > drag_dv_lo
    ratio = drag_dv_hi / drag_dv_lo
    assert abs(ratio - (1.50 / 0.65)) / (1.50 / 0.65) < 0.03


@pytest.mark.tier1
def test_t1_f04_02(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("merlin_fins")
    env = env_factory(body="Earth", cd_scale=1.0)
    dyn = Dynamics6DOF(v, env)
    dt = 0.01
    mass, _, _ = v.mass_properties(0.5, 1.0)
    rho = float(env.atmospheric_density(500.0))
    g_z = float(env.gravity_vec(500.0)[2])

    cds: Dict[float, float] = {}
    for speed in (102.0, 357.0, 680.0):
        s0 = SimState6DOF(
            r=np.array([0.0, 0.0, 500.0]),
            v=np.array([0.0, 0.0, -speed]),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * 0.5,
            m_rcs=v.rcs_capacity_kg,
        )
        s1 = dyn.step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=dt)
        a_drag = ((float(s1.v[2]) - (-speed)) / dt) - g_z
        cd_eff = (2.0 * mass * a_drag) / (rho * v.frontal_area_m2 * speed * speed)
        cds[speed] = cd_eff

    assert cds[357.0] > cds[102.0] + 0.15
    assert cds[357.0] > cds[680.0] + 0.15


@pytest.mark.tier1
def test_t1_f04_03(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("merlin_fins")
    env = env_factory(body="Earth", cd_scale=1.0)
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 500.0]),
        v=np.array([25.0, 0.0, -30.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    s1 = Dynamics6DOF(v, env).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=0.02)
    assert float(s1.v[0]) < 25.0
    # [0, 0, z_cp - z_cg] x [Fx, 0, Fz] with z_cp > z_cg and Fx < 0 yields tau_y = (z_cp - z_cg) * Fx < 0 -> omega_y < 0
    assert float(s1.omega[1]) < 0.0


@pytest.mark.tier1
def test_t1_f04_04(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("rl10c_fins")
    env_earth = env_factory(body="Earth", rho_scale=1.0)
    env_titan = env_factory(body="Titan", rho_scale=1.225 / 5.3)
    dt = 0.01
    mass, _, _ = v.mass_properties(0.5, 1.0)
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 0.0]),
        v=np.array([0.0, 0.0, -200.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    s_e = Dynamics6DOF(v, env_earth).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=dt)
    s_t = Dynamics6DOF(v, env_titan).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=dt)

    a_drag_e = ((float(s_e.v[2]) + 200.0) / dt) - float(env_earth.gravity_vec(0.0)[2])
    a_drag_t = ((float(s_t.v[2]) + 200.0) / dt) - float(env_titan.gravity_vec(0.0)[2])
    cd_e = (2.0 * mass * a_drag_e) / (float(env_earth.atmospheric_density(0.0)) * v.frontal_area_m2 * 40000.0)
    cd_t = (2.0 * mass * a_drag_t) / (float(env_titan.atmospheric_density(0.0)) * v.frontal_area_m2 * 40000.0)
    assert cd_t > cd_e + 0.20


@pytest.mark.tier1
def test_t1_f04_05(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    dyn = Dynamics6DOF(v, env)
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    s7 = dyn.step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, 0.02, 0.0)
    assert np.all(np.isfinite(s7.r))
    s9 = dyn.step(
        s0,
        np.zeros(3),
        np.zeros(3),
        0.0,
        0.0,
        dt=0.02,
        t=0.0,
        aux_force_body=np.zeros(3),
        aux_torque_body=np.array([0.0, 0.0, 500.0]),
    )
    _, _, inertia = v.mass_properties(0.5, 1.0)
    expected_wz = (500.0 / float(inertia[2, 2])) * 0.02
    assert abs(float(s9.omega[2]) - expected_wz) < 1e-4


# ============================================================================
# F05: Thrust-aware 2-stage ControlAllocator & actuator alignment
# ============================================================================


@pytest.mark.tier1
def test_t1_f05_01() -> None:
    from actuators.tvc_gimbal import TVCGimbalActuator

    tvc = TVCGimbalActuator(max_thrust_n=45040.0, min_throttle=0.10, isp_vac_s=311.0, max_gimbal_deg=6.0, slew_rate_deg_s=45.0)
    ctx = {"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 1000.0, "cmd_thrust_n": 36000.0, "allow_cutoff": False}
    f1, tau1, _, _ = tvc.apply(np.array([0.8, 0.05, 0.0]), ctx, 0.02)
    assert float(f1[1]) < 0.0 and float(tau1[0]) < 0.0

    tvc.reset()
    f2, tau2, _, _ = tvc.apply(np.array([0.8, 0.0, 0.05]), ctx, 0.02)
    assert float(f2[0]) > 0.0 and float(tau2[1]) < 0.0


@pytest.mark.tier1
def test_t1_f05_02() -> None:
    from actuators.base_actuator import ControlAllocator
    from actuators.cold_gas_rcs import ColdGasRCSActuator
    from actuators.tvc_gimbal import TVCGimbalActuator

    tvc = TVCGimbalActuator(45040.0, 0.10, 311.0, 6.0, 60.0)
    rcs = ColdGasRCSActuator()
    alloc = ControlAllocator([tvc, rcs])
    ctx = {
        "cmd_thrust_n": 25000.0,
        "z_cg_m": 4.0,
        "nozzle_z_m": 0.0,
        "total_height_m": 11.0,
        "m_prop": 1000.0,
        "m_rcs": 100.0,
        "allow_cutoff": True,
    }
    desired = np.array([0.0, 0.0, 25000.0, 500.0, -500.0, 0.0])
    _, tau, dm_m, dm_r, _ = alloc.allocate_and_apply(desired, ctx, 0.02)
    assert dm_m > 0.0
    assert dm_r < 0.01
    np.testing.assert_allclose(tau[0:2], np.array([500.0, -500.0]), rtol=0.05, atol=15.0)


@pytest.mark.tier1
def test_t1_f05_03() -> None:
    from actuators.base_actuator import ControlAllocator
    from actuators.cold_gas_rcs import ColdGasRCSActuator
    from actuators.tvc_gimbal import TVCGimbalActuator

    alloc = ControlAllocator([TVCGimbalActuator(45040.0, 0.10, 311.0, 6.0, 45.0), ColdGasRCSActuator()])
    ctx = {
        "cmd_thrust_n": 25000.0,
        "z_cg_m": 4.0,
        "nozzle_z_m": 0.0,
        "total_height_m": 11.0,
        "m_prop": 1000.0,
        "m_rcs": 100.0,
        "allow_cutoff": True,
    }
    desired = np.array([100.0, -100.0, 25000.0, 0.0, 0.0, 400.0])
    _, _, _, dm_r, diag = alloc.allocate_and_apply(desired, ctx, 0.02)
    assert dm_r > 0.0
    assert "f_aux" in diag and "tau_aux" in diag
    np.testing.assert_allclose(diag["f_aux"][0:2], np.array([100.0, -100.0]), atol=10.0)
    assert abs(float(diag["tau_aux"][2]) - 400.0) < 20.0


@pytest.mark.tier1
def test_t1_f05_04() -> None:
    from actuators.base_actuator import ControlAllocator
    from actuators.cold_gas_rcs import ColdGasRCSActuator
    from actuators.differential_throttle import DifferentialThrottleActuator

    diff = DifferentialThrottleActuator(284000.0, 0.15, 295.0, 0.85)
    rcs = ColdGasRCSActuator()
    alloc = ControlAllocator([diff, rcs])
    ctx = {
        "cmd_thrust_n": 120000.0,
        "z_cg_m": 4.0,
        "nozzle_z_m": 0.0,
        "total_height_m": 10.0,
        "m_prop": 2000.0,
        "m_rcs": 100.0,
        "allow_cutoff": True,
    }
    f_lit, tau_lit, dm_lit, _, _ = alloc.allocate_and_apply(np.array([0.0, 0.0, 120000.0, 1500.0, -1500.0, 200.0]), ctx, 0.02)
    assert dm_lit > 0.0 and float(f_lit[2]) > 50000.0
    assert abs(float(tau_lit[0]) - 1500.0) < 100.0

    ctx_cut = dict(ctx, cmd_thrust_n=0.0)
    f_cut, tau_cut, dm_cut, dm_r_cut, _ = alloc.allocate_and_apply(np.array([0.0, 0.0, 0.0, 100.0, 0.0, 0.0]), ctx_cut, 0.02)
    assert dm_cut == 0.0 and float(f_cut[2]) == 0.0
    assert dm_r_cut > 0.0 and abs(float(tau_cut[0]) - 100.0) < 10.0


@pytest.mark.tier1
def test_t1_f05_05() -> None:
    from actuators.aero_grid_fins import AeroGridFinsActuator
    from actuators.base_actuator import ControlAllocator
    from actuators.tvc_gimbal import TVCGimbalActuator

    tvc = TVCGimbalActuator(45040.0, 0.10, 311.0, 6.0, 45.0)
    fins = AeroGridFinsActuator(1.6)
    alloc = ControlAllocator([tvc, fins])
    ctx = {
        "cmd_thrust_n": 30000.0,
        "z_cg_m": 4.0,
        "nozzle_z_m": 0.0,
        "total_height_m": 10.0,
        "m_prop": 1000.0,
        "m_rcs": 100.0,
        "rho": 1.2,
        "air_speed_m_s": 100.0,
        "allow_cutoff": True,
    }
    alloc.allocate_and_apply(np.array([0.0, 0.0, 30000.0, 400.0, -400.0, 0.0]), ctx, 0.02)
    assert abs(tvc.delta_p) > 0.0 or abs(tvc.delta_y) > 0.0
    alloc.reset()
    assert tvc.delta_p == 0.0 and tvc.delta_y == 0.0

    b_fins = fins.effectiveness_columns(ctx)
    assert float(np.linalg.norm(b_fins)) > 0.0
    _, tau_f, _, _ = fins.apply(np.array([0.1, -0.1, 0.05]), ctx, 0.02)
    assert float(np.linalg.norm(tau_f)) > 0.0


# ============================================================================
# F06: Calibrated feasible envelope & 4 landing modes
# ============================================================================


@pytest.mark.tier1
def test_t1_f06_01(guidance_profiles: Any, vehicle_factory: Any) -> None:
    sampler = guidance_profiles.FeasibleEnvelopeSampler()
    rng = np.random.default_rng(42)
    for mode in CANONICAL_LANDING_MODES:
        body, parts, env_cfg, init_state, mode_id, report = sampler.sample(rng, mode=mode)
        assert body in CANONICAL_BODIES
        assert mode_id in CANONICAL_LANDING_MODES
        v = vehicle_factory.assemble(parts, payload_mass_kg=1200.0)
        ok, rep = guidance_profiles.is_mission_feasible(v, env_cfg, init_state, mode_id)
        assert ok is True, f"Sampled {mode} failed feasibility: {rep}"
        assert isinstance(report, dict)


@pytest.mark.tier1
def test_t1_f06_02(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    for body, stack_key, prop_alpha in (
        ("Moon", "lmde", 0.9),
        ("Europa", "rl10c", 0.8),
        ("Mars", "lmde", 0.45),
        ("Titan", "rl10c", 0.8),
    ):
        v = vehicle_factory.canonical_stack(stack_key)
        st = SimState6DOF(
            r=np.array([40.0, -30.0, 450.0]),
            v=np.array([-2.0, 2.0, -20.0]),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * prop_alpha,
            m_rcs=v.rcs_capacity_kg,
        )
        ok, rep = guidance_profiles.is_mission_feasible(v, EnvConfig(body=body), st, "POWERED_PRECISION")
        assert ok is True, f"{body}/{stack_key} failed POWERED_PRECISION: {rep}"


@pytest.mark.tier1
def test_t1_f06_03(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    for body, stack_key, z0, vz0 in (
        ("Earth", "merlin_fins", 600.0, -45.0),
        ("Moon", "quad", 500.0, -25.0),
    ):
        v = vehicle_factory.canonical_stack(stack_key)
        st = SimState6DOF(
            r=np.array([30.0, -20.0, z0]),
            v=np.array([-2.0, 1.0, vz0]),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * 0.4,
            m_rcs=v.rcs_capacity_kg,
        )
        ok, rep = guidance_profiles.is_mission_feasible(v, EnvConfig(body=body), st, "HOVERSLAM")
        assert ok is True, f"{body}/{stack_key} failed HOVERSLAM: {rep}"


@pytest.mark.tier1
def test_t1_f06_04(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    for body, stack_key, prop_alpha in (
        ("Earth", "quad_fins", 0.5),
        ("Mars", "rl10c_fins", 0.6),
        ("Titan", "rl10c_fins", 0.8),
    ):
        v = vehicle_factory.canonical_stack(stack_key)
        st = SimState6DOF(
            r=np.array([60.0, -40.0, 600.0]),
            v=np.array([-4.0, 3.0, -35.0]),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * prop_alpha,
            m_rcs=v.rcs_capacity_kg,
        )
        ok, rep = guidance_profiles.is_mission_feasible(v, EnvConfig(body=body), st, "GLIDESLOPE_AERO")
        assert ok is True, f"{body}/{stack_key} failed GLIDESLOPE_AERO: {rep}"


@pytest.mark.tier1
def test_t1_f06_05(guidance_profiles: Any) -> None:
    sampler = guidance_profiles.FeasibleEnvelopeSampler()
    rng = np.random.default_rng(123)
    saw_divert = False
    for _ in range(10):
        body, _, env_cfg, init_state, mode_id, _ = sampler.sample(rng, mode="DIVERT_PRECISION")
        assert mode_id == "DIVERT_PRECISION"
        if float(np.linalg.norm(init_state.r[0:2])) >= 60.0:
            saw_divert = True
            assert body in CANONICAL_BODIES
            assert float(init_state.r[2]) > 50.0
    assert saw_divert, "DIVERT_PRECISION sampler did not generate significant lateral divert"


# ============================================================================
# F07: Canonical expanded observation contract (OBS_DIM=56) & action_to_wrench
# ============================================================================


@pytest.mark.tier1
def test_t1_f07_01(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    st = SimState6DOF(
        r=np.array([25.0, -15.0, 300.0]),
        v=np.array([-3.0, 2.0, -20.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.6,
        m_rcs=v.rcs_capacity_kg,
    )
    obs = obs_contract.build_observation(st, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    assert obs.shape == (56,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert float(np.max(np.abs(obs))) <= 10.0


@pytest.mark.tier1
def test_t1_f07_02(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon", terrain_amp_m=0.0)
    st = SimState6DOF(
        r=np.array([10.0, -5.0, 15.0]),
        v=np.array([-2.0, 1.0, -5.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.6,
        m_rcs=v.rcs_capacity_kg,
    )
    obs = obs_contract.build_observation(st, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    np.testing.assert_allclose(obs[0:3], np.array([10.0 / 500.0, -5.0 / 500.0, 15.0 / 1000.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(obs[3:6], np.tanh(np.array([1.0, -0.5, 1.0], dtype=np.float32)), atol=1e-5)
    assert np.all(np.isfinite(obs[24:29]))
    assert 0.0 < float(obs[26]) <= 1.0


@pytest.mark.tier1
def test_t1_f07_03(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF, quat_to_rot_matrix

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Earth", wind_base_vec=(10.0, 0.0, 0.0), wind_shear_alpha=0.0, gust_scale=0.0)
    s45 = math.sin(math.pi / 4.0)
    q_90 = np.array([0.0, 0.0, s45, s45], dtype=np.float64)
    st = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.array([10.0, 0.0, -20.0]),
        q=q_90,
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    obs = obs_contract.build_observation(st, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    rot = quat_to_rot_matrix(q_90)
    v_air_body = rot.T @ (st.v - np.array([10.0, 0.0, 0.0]))
    np.testing.assert_allclose(obs[12:15], (v_air_body / 100.0).astype(np.float32), atol=1e-5)
    np.testing.assert_allclose(obs[15:18], rot[:, 0].astype(np.float32), atol=1e-5)
    np.testing.assert_allclose(obs[18:21], rot[:, 2].astype(np.float32), atol=1e-5)


@pytest.mark.tier1
def test_t1_f07_04(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    st = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.array([0.0, 0.0, -10.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    prev_act = np.array([0.1, 0.2, 0.5, -0.3, 0.4, 0.0], dtype=np.float32)
    ctx = {"delta_p": 0.1, "delta_y": -0.05}
    obs = obs_contract.build_observation(st, v, env, ctx, prev_act, 2)
    np.testing.assert_allclose(obs[42:46], np.array([0.5, -0.3, 0.4, 0.0], dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(obs[46:48], np.array([0.4, -0.2], dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(obs[48:52], np.asarray(v.actuator_mask, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(obs[52:56], np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), atol=1e-6)


@pytest.mark.tier1
def test_t1_f07_05(obs_contract: Any, vehicle_factory: Any) -> None:
    act = np.array([0.0, 0.0, 0.5, 1.0, 0.0, 0.0], dtype=np.float32)
    for stack_key in ("lmde", "methalox_fins"):
        v = vehicle_factory.canonical_stack(stack_key)
        _, _, inertia = v.mass_properties(0.6, 1.0)
        w = obs_contract.action_to_wrench(act, v, inertia=inertia, agl_m=2.0, allow_cutoff=True)
        assert w.shape == (6,)
        assert abs(float(w[3]) - float(inertia[0, 0]) * 1.5) < 1e-2


# ============================================================================
# F08: Terrain-aware RocketLanding6DOFEnv & shaped terminal reward
# ============================================================================


@pytest.mark.tier1
def test_t1_f08_01(gym_env_factory: Any) -> None:
    env = gym_env_factory(body="Moon")
    seen_bodies = set()
    for seed in range(10):
        obs, info = env.reset(seed=seed, randomize=True)
        assert obs.shape == (56,)
        assert np.all(np.isfinite(obs))
        seen_bodies.add(env.env.body_name)
        for act in env.allocator.actuators:
            if hasattr(act, "delta_p"):
                assert act.delta_p == 0.0 and act.delta_y == 0.0
    assert len(seen_bodies) >= 2, f"Expected diverse bodies across 10 randomized resets, got {seen_bodies}"


@pytest.mark.tier1
def test_t1_f08_02(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    env = gym_env_factory(body="Moon")
    env.reset(seed=5, randomize=False)
    env.env.reset(seed=5, config=EnvConfig(body="Moon", terrain_amp_m=4.0, terrain_seed=3))
    tz = float(env.env.terrain_elevation(80.0, 0.0))
    assert abs(tz) > 0.2
    env.state = SimState6DOF(
        r=np.array([80.0, 0.0, tz + 0.15]),
        v=np.array([0.0, 0.0, -5.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.5,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    _, _, term, _, _ = env.step(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32))
    assert term is True
    assert float(env.state.r[2]) <= tz + 0.15


@pytest.mark.tier1
def test_t1_f08_03(gym_env_factory: Any, guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    env = gym_env_factory(body="Moon")
    env.reset(seed=7, randomize=False)
    v = vehicle_factory.canonical_stack("quad")
    st = SimState6DOF(
        r=np.array([0.0, 0.0, 400.0]),
        v=np.array([0.0, 0.0, -10.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    configure_gym_env(env, v, EnvConfig(body="Moon"), st, mode_id=CANONICAL_LANDING_MODES.index("HOVERSLAM"))
    m0 = float(env.state.m_prop)
    env.step(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32))
    assert abs(float(env.state.m_prop) - m0) == 0.0


@pytest.mark.tier1
def test_t1_f08_04(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    env = gym_env_factory(body="Moon")
    env.reset(seed=1, randomize=False)
    env.state = SimState6DOF(
        r=np.array([0.0, 0.0, 120.0]),
        v=np.array([0.0, 0.0, 0.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.8,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    total_r = 0.0
    truncated = False
    for _ in range(2500):
        # Gentle upward thrust near hover to avoid ground contact until truncation
        mass, _, _ = env.vehicle.mass_properties(env.state.m_prop / env.vehicle.propellant_capacity_kg, 1.0)
        g_mag = abs(float(env.env.gravity_vec(env.state.r[2])[2]))
        hover_thr = np.clip((mass * g_mag) / env.vehicle.max_thrust_n, env.vehicle.min_throttle, 1.0)
        # Map desired throttle into [-0.5, 1.0]
        a2 = -0.5 + 1.5 * ((hover_thr - env.vehicle.min_throttle) / max(1.0 - env.vehicle.min_throttle, 1e-6))
        a2 = float(np.clip(a2 + 0.01 * (-float(env.state.v[2])), -0.45, 1.0))
        _, r, term, trunc, _ = env.step(np.array([0.0, 0.0, a2, 0.0, 0.0, 0.0], dtype=np.float32))
        total_r += float(r)
        if term or trunc:
            truncated = bool(trunc)
            break
    assert truncated is True
    assert total_r < 0.0


@pytest.mark.tier1
def test_t1_f08_05(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    env = gym_env_factory(body="Moon")
    env.reset(seed=2, randomize=False)
    env.state = SimState6DOF(
        r=np.array([0.1, -0.1, 0.105]),
        v=np.array([0.05, -0.05, -0.5]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.4,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    _, r_safe, term_safe, _, _ = env.step(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32))
    assert term_safe is True
    assert 200.0 <= float(r_safe) <= 260.0

    env.reset(seed=2, randomize=False)
    env.state = SimState6DOF(
        r=np.array([0.0, 0.0, 0.2]),
        v=np.array([0.0, 0.0, -25.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.4,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    _, r_crash, term_crash, _, _ = env.step(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32))
    assert term_crash is True
    assert float(r_crash) <= -200.0


# ============================================================================
# F09: Fixed-sign ZEM/ZEV SCvxDescentGuidance, TFCGuidanceTeacher & FSMPIDController
# ============================================================================


@pytest.mark.tier1
def test_t1_f09_01() -> None:
    from core.scvx_guidance import SCvxDescentGuidance

    scvx = SCvxDescentGuidance(np.array([0.0, 0.0, -1.62]), max_accel_m_s2=25.0)
    a_cmd = scvx.compute_acceleration(np.array([0.0, 0.0, 10.0]), np.zeros(3))
    assert np.all(np.isfinite(a_cmd))
    assert float(np.linalg.norm(a_cmd)) < 2.2
    assert abs(float(a_cmd[2]) - 1.62) < 0.35


@pytest.mark.tier1
def test_t1_f09_02(teacher_policy: Any) -> None:
    obs_one = np.zeros(56, dtype=np.float32)
    obs_one[18:21] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs_one[15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    obs_one[52] = 1.0
    act_one = teacher_policy.predict(obs_one)
    assert act_one.shape == (6,) and act_one.dtype == np.float32
    assert np.all(np.isfinite(act_one)) and float(np.max(np.abs(act_one))) <= 1.0

    obs_batch = np.repeat(obs_one[None, :], 16, axis=0)
    act_batch = teacher_policy.predict(obs_batch)
    assert act_batch.shape == (16, 6) and act_batch.dtype == np.float32
    assert np.all(np.isfinite(act_batch)) and float(np.max(np.abs(act_batch))) <= 1.0


@pytest.mark.tier1
def test_t1_f09_03(teacher_policy: Any, obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF, quat_to_rot_matrix

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    for yaw_deg in (0.0, 90.0, 180.0, -90.0):
        half = math.radians(yaw_deg) * 0.5
        q = np.array([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float64)
        st = SimState6DOF(
            r=np.array([30.0, 0.0, 100.0]),
            v=np.array([0.0, 0.0, -8.0]),
            q=q,
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * 0.6,
            m_rcs=v.rcs_capacity_kg,
        )
        obs = obs_contract.build_observation(st, v, env, {}, np.zeros(6, dtype=np.float32), 0)
        act = teacher_policy.predict(obs)
        # Body torque [tx, ty] induces domega; propagate body frame slightly to check inertial +Z thrust tilt
        # Positive ty_cmd tilts +Z_body toward +X_body; positive tx_cmd tilts +Z_body toward -Y_body.
        # Inertial tilt direction for infinitesimal rotation dtheta = [tx, ty, 0] is R @ [ty, -tx, 0].
        rot = quat_to_rot_matrix(q)
        tilt_inert = rot @ np.array([float(act[4]), -float(act[3]), 0.0], dtype=np.float64)
        assert float(tilt_inert[0]) < -0.05, f"yaw={yaw_deg}: expected inertial -X tilt, got {tilt_inert}"


@pytest.mark.tier1
def test_t1_f09_04() -> None:
    from ai_gnc.fsm_pid_controller import FSMPIDController

    fsm = FSMPIDController()
    obs = np.zeros(56, dtype=np.float32)
    obs[0] = 0.05
    obs[2] = 0.20
    obs[8] = -0.15
    obs[15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    obs[18:21] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs[52] = 1.0
    p = fsm.predict(obs)
    a = fsm.act(obs)
    assert p.shape == (6,) and p.dtype == np.float32
    assert np.all(np.isfinite(p)) and float(np.max(np.abs(p))) <= 1.0
    np.testing.assert_allclose(p, a, atol=1e-7)


@pytest.mark.tier1
def test_t1_f09_05(gym_env_factory: Any, teacher_policy: Any, rollout_runner: Any) -> None:
    env = gym_env_factory(body="Moon")
    successes = 0
    for idx in range(20):
        mode = CANONICAL_LANDING_MODES[idx % 4]
        res = rollout_runner(env, teacher_policy.predict, max_steps=2500, seed=100 + idx, randomize=True, reset_kwargs={"mode": mode})
        assert res["rcs_rem_kg"] > 0.0, f"Episode {idx} ({mode}) burned out RCS"
        if res["terminated"] and res["miss_m"] <= 8.0 and abs(res["vz_m_s"]) <= 2.0 and res["tilt_deg"] <= 8.0:
            successes += 1
    assert successes >= 17, f"Teacher multi-mode landing pass rate too low: {successes}/20"


# ============================================================================
# F10: Vectorized PyTorch 6-DOF GPU simulator (TorchBatch6DOFEnv)
# ============================================================================


@pytest.mark.tier1
def test_t1_f10_01(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    torch_env = TorchBatch6DOFEnv(batch_size=4, device="cpu", dtype=torch.float64)
    cases = [
        ("Moon", "lmde", 0),
        ("Mars", "lmde", 0),
        ("Earth", "merlin_fins", 1),
        ("Titan", "rl10c_fins", 2),
    ]
    np_envs = []
    configs = []
    for i, (body, skey, mode_id) in enumerate(cases):
        ne = gym_env_factory(body=body)
        v = vehicle_factory.canonical_stack(skey)
        ecfg = EnvConfig(body=body, wind_base_vec=(3.0, -2.0, 0.0) if body != "Moon" else (0.0, 0.0, 0.0), gust_scale=0.0)
        st = SimState6DOF(
            r=np.array([25.0, -15.0, 400.0]),
            v=np.array([-2.0, 1.5, -18.0]),
            q=np.array([0.01, -0.01, 0.0, 0.9999]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * 0.45,
            m_rcs=v.rcs_capacity_kg,
        )
        obs0 = configure_gym_env(ne, v, ecfg, st, mode_id=mode_id)
        np_envs.append(ne)
        configs.append((v, ecfg, st, mode_id, obs0))

    obs_t = torch_env.reset_from_specs([c[:4] for c in configs])
    act = np.array([0.0, 0.0, 0.25, 0.02, -0.02, 0.01], dtype=np.float32)
    act_t = torch.tensor(np.repeat(act[None, :], 4, axis=0), dtype=torch.float64)

    max_obs_diff = 0.0
    max_state_diff = 0.0
    for _ in range(100):
        obs_np = np.stack([ne.step(act)[0] for ne in np_envs], axis=0)
        obs_t, _, _, _, _ = torch_env.step(act_t)
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_np - obs_t.detach().cpu().numpy()))))
        r_np = np.stack([ne.state.r for ne in np_envs], axis=0)
        v_np = np.stack([ne.state.v for ne in np_envs], axis=0)
        q_np = np.stack([ne.state.q for ne in np_envs], axis=0)
        r_t, v_t, q_t = torch_env.get_states()
        max_state_diff = max(
            max_state_diff,
            float(np.max(np.abs(r_np - r_t.detach().cpu().numpy()))),
            float(np.max(np.abs(v_np - v_t.detach().cpu().numpy()))),
            float(np.max(np.abs(q_np - q_t.detach().cpu().numpy()))),
        )
    assert max_obs_diff < 1e-4, f"float64 obs parity diff={max_obs_diff}"
    assert max_state_diff < 1e-4, f"float64 state parity diff={max_state_diff}"


@pytest.mark.tier1
def test_t1_f10_02(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    torch_env = TorchBatch6DOFEnv(batch_size=4, device="cpu", dtype=torch.float32)
    cases = [
        ("Moon", "lmde", 0),
        ("Mars", "lmde", 0),
        ("Earth", "merlin_fins", 1),
        ("Titan", "rl10c_fins", 2),
    ]
    np_envs = []
    specs = []
    for body, skey, mode_id in cases:
        ne = gym_env_factory(body=body)
        v = vehicle_factory.canonical_stack(skey)
        ecfg = EnvConfig(body=body)
        st = SimState6DOF(
            r=np.array([15.0, -10.0, 350.0]),
            v=np.array([-1.0, 1.0, -15.0]),
            q=np.array([0.0, 0.0, 0.0, 1.0]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * 0.45,
            m_rcs=v.rcs_capacity_kg,
        )
        configure_gym_env(ne, v, ecfg, st, mode_id=mode_id)
        np_envs.append(ne)
        specs.append((v, ecfg, st, mode_id))

    torch_env.reset_from_specs(specs)
    act = np.array([0.0, 0.0, 0.2, 0.01, -0.01, 0.0], dtype=np.float32)
    act_t = torch.tensor(np.repeat(act[None, :], 4, axis=0), dtype=torch.float32)

    max_obs_diff = 0.0
    max_state_diff = 0.0
    for _ in range(100):
        obs_np = np.stack([ne.step(act)[0] for ne in np_envs], axis=0)
        obs_t, _, _, _, _ = torch_env.step(act_t)
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_np - obs_t.detach().cpu().numpy()))))
        r_t, v_t, q_t = torch_env.get_states()
        r_np = np.stack([ne.state.r for ne in np_envs], axis=0)
        v_np = np.stack([ne.state.v for ne in np_envs], axis=0)
        q_np = np.stack([ne.state.q for ne in np_envs], axis=0)
        max_state_diff = max(
            max_state_diff,
            float(np.max(np.abs(r_np - r_t.detach().cpu().numpy()))),
            float(np.max(np.abs(v_np - v_t.detach().cpu().numpy()))),
            float(np.max(np.abs(q_np - q_t.detach().cpu().numpy()))),
        )
    assert max_obs_diff < 1e-3, f"float32 obs parity diff={max_obs_diff}"
    assert max_state_diff < 1e-3, f"float32 state parity diff={max_state_diff}"


@pytest.mark.tier1
def test_t1_f10_03(vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv

    torch_env = TorchBatch6DOFEnv(batch_size=5, device="cpu", dtype=torch.float64)
    stacks = ["lmde", "rl10c_fins", "quad", "merlin_fins", "methalox_fins"]
    vehicles = [vehicle_factory.canonical_stack(s) for s in stacks]
    for pa in (0.0, 0.5, 1.0):
        for ra in (0.0, 0.5, 1.0):
            m_t, z_t, I_t = torch_env.compute_mass_properties_batch(vehicles, pa, ra)
            for idx, v in enumerate(vehicles):
                m_ref, z_ref, I_ref = v.mass_properties(pa, ra)
                assert abs(float(m_t[idx]) - m_ref) / max(m_ref, 1.0) < 1e-5
                assert abs(float(z_t[idx]) - z_ref) / max(abs(z_ref), 1.0) < 1e-5
                np.testing.assert_allclose(I_t[idx].detach().cpu().numpy(), np.diag(I_ref), rtol=1e-5, atol=1e-4)


@pytest.mark.tier1
def test_t1_f10_04() -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv

    torch_env = TorchBatch6DOFEnv(batch_size=64, device="cpu", dtype=torch.float32)
    obs = torch_env.reset(seed=17)
    assert obs.shape == (64, 56)
    rng = np.random.default_rng(17)
    for step in range(100):
        acts = rng.uniform(-1.0, 1.0, size=(64, 6)).astype(np.float32)
        if step % 3 == 0:
            acts[:, 2] = -0.8  # exercise cutoff
        obs, rew, term, trunc, info = torch_env.step(torch.from_numpy(acts))
        assert torch.all(torch.isfinite(obs))
        assert torch.all(torch.isfinite(rew))
        assert torch.all(info["m_prop"] >= 0.0)
        assert torch.all(info["m_rcs"] >= 0.0)


@pytest.mark.tier1
def test_t1_f10_05() -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv

    torch_env = TorchBatch6DOFEnv(batch_size=256, device="cpu", dtype=torch.float32)
    torch_env.reset(seed=33)
    saw_done = False
    for _ in range(500):
        acts = torch.zeros((256, 6), dtype=torch.float32)
        acts[:, 2] = -0.8  # freefall to trigger ground termination & auto-reset
        obs, rew, term, trunc, _ = torch_env.step(acts)
        assert torch.all(torch.isfinite(obs))
        if torch.any(term | trunc):
            saw_done = True
            done_idx = (term | trunc).nonzero(as_tuple=False).squeeze(-1)
            assert torch.all(obs[done_idx, 2] >= 0.0)
    assert saw_done, "Expected partial done auto-resets within 500 freefall steps"


# ============================================================================
# F11: PPO + PINN-residual + DAgger Student training & atomic checkpointing
# ============================================================================


@pytest.mark.tier1
def test_t1_f11_01(smoke_train_session: Dict[str, Any]) -> None:
    assert smoke_train_session["elapsed_s_1"] < 25.0
    assert smoke_train_session["ckpt_latest"].exists()
    assert smoke_train_session["state_file"].exists()
    assert smoke_train_session["metrics_file"].exists()
    assert smoke_train_session["onnx_path"].exists()
    assert smoke_train_session["header_path"].exists()


@pytest.mark.tier1
def test_t1_f11_02(smoke_train_session: Dict[str, Any]) -> None:
    ckpt = smoke_train_session["ckpt_latest"]
    assert 0 < ckpt.stat().st_size < 10 * 1024 * 1024
    st = smoke_train_session["state_2"]
    for key in (
        "cumulative_gpu_seconds",
        "session_gpu_train_seconds",
        "gpu_name",
        "session_count",
        "global_steps",
        "best_eval_score",
    ):
        assert key in st, f"Missing {key} in training_state.json"


@pytest.mark.tier1
def test_t1_f11_03(smoke_train_session: Dict[str, Any]) -> None:
    s1 = smoke_train_session["state_1"]
    s2 = smoke_train_session["state_2"]
    assert int(s2["global_steps"]) > int(s1["global_steps"])
    assert int(s2["session_count"]) > int(s1["session_count"])
    assert float(s2["cumulative_gpu_seconds"]) > float(s1["cumulative_gpu_seconds"])


@pytest.mark.tier1
def test_t1_f11_04(smoke_train_session: Dict[str, Any]) -> None:
    import onnx
    from ai_gnc.flight_student_distill import FlightStudentMLP

    student = FlightStudentMLP(56, 6)
    n_params = sum(p.numel() for p in student.parameters())
    assert n_params == 11102, f"Expected 11102 params for 56->88->64->6, got {n_params}"

    onnx_path = smoke_train_session["onnx_path"]
    assert 0 < onnx_path.stat().st_size < 50 * 1024
    model = onnx.load(str(onnx_path))
    inp = model.graph.input[0]
    out = model.graph.output[0]
    in_dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
    out_dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
    assert in_dims[1] == 56 and isinstance(in_dims[0], str)
    assert out_dims[1] == 6 and isinstance(out_dims[0], str)


@pytest.mark.tier1
def test_t1_f11_05(smoke_train_session: Dict[str, Any]) -> None:
    lines = [
        json.loads(line)
        for line in smoke_train_session["metrics_file"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) >= 2
    has_pinn = any("pinn_loss" in row and math.isfinite(float(row["pinn_loss"])) for row in lines)
    has_ppo = any(
        "policy_loss" in row and "value_loss" in row
        and math.isfinite(float(row["policy_loss"])) and math.isfinite(float(row["value_loss"]))
        for row in lines
    )
    assert has_pinn, "Missing finite pinn_loss in training_metrics.jsonl"
    assert has_ppo, "Missing finite policy_loss/value_loss in training_metrics.jsonl"


# ============================================================================
# F12: Unified ONNX + C99 export & runtime consumers
# ============================================================================


@pytest.mark.tier1
def test_t1_f12_01(onnx_controller: Any) -> None:
    rng = np.random.default_rng(1201)
    obs1 = rng.uniform(-1.0, 1.0, size=(56,)).astype(np.float32)
    act1 = onnx_controller.predict(obs1)
    assert act1.shape == (6,) and float(np.max(np.abs(act1))) <= 1.0

    obs_b = rng.uniform(-1.0, 1.0, size=(8, 56)).astype(np.float32)
    act_b = onnx_controller.predict(obs_b)
    assert act_b.shape == (8, 6) and float(np.max(np.abs(act_b))) <= 1.0

    t0 = time.perf_counter()
    for _ in range(200):
        onnx_controller.predict(obs1)
    mean_ms = ((time.perf_counter() - t0) / 200.0) * 1000.0
    assert mean_ms < 0.2, f"Mean single-sample ONNX latency {mean_ms:.4f} ms >= 0.2 ms"


@pytest.mark.tier1
def test_t1_f12_02(
    artifacts_dir: Path,
    onnx_controller: Any,
    c99_step_fn: Any,
    tmp_path: Path,
) -> None:
    import torch
    from ai_gnc.flight_student_distill import FlightStudentMLP, export_c99_header, export_onnx_student
    from ai_gnc.embedded_inference import EmbeddedFlightController

    rng = np.random.default_rng(1202)
    obs = rng.uniform(-1.0, 1.0, size=(100, 56)).astype(np.float32)
    y_onnx = onnx_controller.predict(obs)
    y_c99 = c99_step_fn(obs)
    assert float(np.max(np.abs(y_onnx - y_c99))) < 1e-5

    # Also verify PyTorch-vs-ONNX-vs-C99 parity using a distilled student checkpoint if present or fresh student
    student = FlightStudentMLP(56, 6)
    tmp_onnx = export_onnx_student(student, tmp_path / "student.onnx")
    tmp_hdr = export_c99_header(student, tmp_path / "student.h")
    tmp_ctrl = EmbeddedFlightController(tmp_onnx)
    tmp_c99 = compile_c99_header(tmp_hdr, tmp_path / "c99_build")
    with torch.no_grad():
        y_pt = student(torch.from_numpy(obs)).cpu().numpy()
    y_tmp_onnx = tmp_ctrl.predict(obs)
    y_tmp_c99 = tmp_c99(obs)
    assert float(np.max(np.abs(y_pt - y_tmp_onnx))) < 1e-4
    assert float(np.max(np.abs(y_tmp_onnx - y_tmp_c99))) < 1e-5


@pytest.mark.tier1
def test_t1_f12_03() -> None:
    from ai_gnc.hil_serial_bridge import HILSerialBridge

    obs = np.linspace(-0.5, 0.5, 56, dtype=np.float32)
    loopback = HILSerialBridge(port=None)
    fb = loopback.step_hil(obs, fallback_fn=lambda o: o[:6])
    np.testing.assert_allclose(fb, obs[:6], atol=1e-7)

    fake_ser = MagicMock()
    expected_rx = np.array([0.1, -0.2, 0.5, 0.0, 0.3, -0.4], dtype=np.float32)
    fake_ser.read.return_value = struct.pack("<6f", *expected_rx.tolist())

    bridge = HILSerialBridge(port=None)
    bridge.ser = fake_ser
    rx = bridge.step_hil(obs)
    tx_bytes = fake_ser.write.call_args[0][0]
    assert len(tx_bytes) == 224
    np.testing.assert_allclose(np.array(struct.unpack("<56f", tx_bytes), dtype=np.float32), obs, atol=1e-7)
    np.testing.assert_allclose(rx, expected_rx, atol=1e-7)


@pytest.mark.tier1
def test_t1_f12_04(api_client: Any) -> None:
    r_health = api_client.get("/api/health")
    assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

    r_parts = api_client.get("/api/parts")
    assert r_parts.status_code == 200
    engines = [p for p in r_parts.json()["parts"] if p["category"] == "engine"]
    assert all("nozzle_exit_area_m2" in e for e in engines)

    r_bodies = api_client.get("/api/bodies")
    assert r_bodies.status_code == 200
    assert "gas_constant_j_kg_k" in r_bodies.json()["bodies"]["Earth"]

    r_size = api_client.post("/api/mission/size", json={"target_body": "Moon", "payload_mass_kg": 1200.0})
    assert r_size.status_code == 200 and r_size.json()["wet_mass_kg"] > 1200.0

    r_stk = api_client.get("/api/stk/transfer?origin=Earth&destination=Mars")
    assert r_stk.status_code == 200 and r_stk.json()["total_dv_m_s"] > 0.0

    r_asm = api_client.post("/api/vehicle/assemble", json={"part_ids": VEHICLE_STACKS["lmde"], "payload_mass_kg": 1200.0})
    assert r_asm.status_code == 200 and r_asm.json()["wet_mass_kg"] > 1200.0


@pytest.mark.tier1
def test_t1_f12_05(api_client: Any, env_factory: Any) -> None:
    env = env_factory(body="Moon")
    frames: List[dict] = []
    with api_client.websocket_connect("/ws/sim") as ws:
        ws.send_json({"target_body": "Moon"})
        for _ in range(15):
            frames.append(ws.receive_json())
    assert len(frames) >= 10
    for fr in frames:
        for key in ("t", "r", "v", "q", "throttle", "q_kpa", "fuel_pct", "rcs_pct"):
            assert key in fr, f"Missing WS key {key}"
        tz = float(env.terrain_elevation(float(fr["r"][0]), float(fr["r"][1])))
        assert float(fr["r"][2]) >= tz - 0.5


# ============================================================================
# F13: Resilient chained Kaggle GPU bridge (kaggle_bridge/sync_and_push.py)
# ============================================================================


@pytest.mark.tier1
def test_t1_f13_01(repo_root: Path, tmp_path: Path) -> None:
    import kaggle_bridge.sync_and_push as sp

    stage_dir = tmp_path / "dataset_stage"
    sp.stage_dataset_bundle(
        stage_dir=stage_dir,
        dataset_slug="e2etest/aether-gnc-bundle",
        target_hours=10.2,
        session_hours=3.6,
        checkpoint_dir=tmp_path / "empty_ckpts",
    )
    tar_path = stage_dir / "aether_code.tar.gz"
    assert tar_path.exists()
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
    assert any(n.startswith("configs") for n in names)
    assert any(n.startswith("core") for n in names)
    assert any(n.startswith("actuators") for n in names)
    assert any(n.startswith("ai_gnc") for n in names)
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)

    rc = json.loads((stage_dir / "run_config.json").read_text(encoding="utf-8"))
    assert float(rc["target_cumulative_hours"]) >= 10.0
    dm = json.loads((stage_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dm["licenses"][0]["name"] == "CC0-1.0"
    assert 6 <= len(dm["title"]) <= 50


@pytest.mark.tier1
def test_t1_f13_02(repo_root: Path, tmp_path: Path) -> None:
    import kaggle_bridge.sync_and_push as sp

    job_dir = tmp_path / "kaggle_jobs" / "aether_train"
    # Pre-seed stale 24D subdirs to verify cleanup
    (job_dir / "core").mkdir(parents=True, exist_ok=True)
    (job_dir / "core" / "stale.py").write_text("# stale", encoding="utf-8")

    with patch.object(sp, "JOB_DIR", job_dir):
        sp.package_kaggle_job("e2etest", dataset_slug="e2etest/aether-gnc-bundle")

    entries = sorted(p.name for p in job_dir.iterdir())
    assert entries == ["kernel-metadata.json", "train_kaggle.py"]
    meta = json.loads((job_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["enable_internet"] is True
    assert "e2etest/aether-gnc-bundle" in meta["dataset_sources"]


@pytest.mark.tier1
def test_t1_f13_03(tmp_path: Path) -> None:
    import kaggle_bridge.sync_and_push as sp

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 15.0}
    mock_api.dataset_status.side_effect = ["ready", "ready"]
    ds_res = MagicMock(error=None)
    mock_api.dataset_create_version.return_value = ds_res
    push_res = MagicMock(error=None, invalid_dataset_sources=None, version_number=3)
    mock_api.kernels_push.return_value = push_res
    mock_api.kernels_status.return_value = MagicMock(status="KernelWorkerStatus.COMPLETE", failureMessage=None)

    def _fake_output(kernel_ref: str, path: str, force: bool = False) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aether-gnc-train.log").write_text("Tesla T4 CUDA\nglobal_steps=5000\n", encoding="utf-8")
        (out / "training_state.json").write_text(
            json.dumps({
                "cumulative_gpu_seconds": 37000.0,
                "session_gpu_train_seconds": 12000.0,
                "gpu_name": "Tesla T4",
                "session_count": 3,
                "global_steps": 5000,
                "best_eval_score": 0.99,
            }),
            encoding="utf-8",
        )
        import torch
        torch.save({"global_steps": 5000, "obs_dim": 56, "act_dim": 6}, out / "ckpt_latest.pt")

    mock_api.kernels_output.side_effect = _fake_output
    art_dir = tmp_path / "artifacts"
    job_dir = tmp_path / "kaggle_jobs" / "aether_train"
    with patch.object(sp, "ARTIFACTS_DIR", art_dir), patch.object(sp, "JOB_DIR", job_dir):
        sp.run_chained_kaggle_training(
            api=mock_api,
            kaggle_username="e2etest",
            target_hours=10.0,
            session_hours=3.6,
            poll_sec=0.0,
        )
    mock_api.dataset_create_version.assert_called()
    assert mock_api.dataset_create_version.call_args.kwargs.get("delete_old_versions") is True
    assert "e2etest/aether-gnc-train/v3" in mock_api.kernels_status.call_args[0][0]
    assert mock_api.kernels_output.call_args.kwargs.get("force") is True


@pytest.mark.tier1
def test_t1_f13_04(repo_root: Path, tmp_path: Path) -> None:
    import torch
    from ai_gnc.train_kaggle import bootstrap_kaggle_workspace

    input_dir = tmp_path / "kaggle_input" / "aether-gnc-bundle"
    work_dir = tmp_path / "kaggle_working"
    input_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    tar_path = input_dir / "aether_code.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for folder in ("configs", "core", "actuators", "ai_gnc"):
            tf.add(repo_root / folder, arcname=folder)
    (input_dir / "run_config.json").write_text(
        json.dumps({"max_hours": 3.5, "target_cumulative_hours": 10.2, "batch_envs": 1024, "resume": True}),
        encoding="utf-8",
    )
    torch.save({"global_steps": 1234, "obs_dim": 56, "act_dim": 6}, input_dir / "ckpt_latest.pt")

    ctx = bootstrap_kaggle_workspace(input_root=input_dir.parent, work_root=work_dir)
    assert (work_dir / "_bundle" / "ai_gnc").is_dir()
    assert ctx["run_config"]["max_hours"] == 3.5
    assert Path(ctx["prior_ckpt_latest"]).name == "ckpt_latest.pt"


@pytest.mark.tier1
def test_t1_f13_05(tmp_path: Path) -> None:
    import torch
    import kaggle_bridge.sync_and_push as sp

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 20.0}
    mock_api.dataset_status.return_value = "ready"
    mock_api.dataset_create_version.return_value = MagicMock(error=None)

    call_idx = {"n": 0}
    cum_hours = [3.5, 7.0, 10.5]

    def _push(*args: Any, **kwargs: Any) -> Any:
        call_idx["n"] += 1
        return MagicMock(error=None, invalid_dataset_sources=None, version_number=call_idx["n"])

    def _output(kernel_ref: str, path: str, force: bool = False) -> None:
        i = call_idx["n"]
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aether-gnc-train.log").write_text("Device: Tesla T4\n", encoding="utf-8")
        (out / "training_state.json").write_text(
            json.dumps({
                "cumulative_gpu_seconds": cum_hours[i - 1] * 3600.0,
                "session_gpu_train_seconds": 3.5 * 3600.0,
                "gpu_name": "Tesla T4",
                "session_count": i,
                "global_steps": i * 10000,
                "best_eval_score": 0.9 + 0.03 * i,
            }),
            encoding="utf-8",
        )
        torch.save({"global_steps": i * 10000, "obs_dim": 56, "act_dim": 6}, out / "ckpt_latest.pt")

    mock_api.kernels_push.side_effect = _push
    mock_api.kernels_status.return_value = MagicMock(status="COMPLETE", failureMessage=None)
    mock_api.kernels_output.side_effect = _output

    art_dir = tmp_path / "artifacts"
    job_dir = tmp_path / "kaggle_jobs" / "aether_train"
    with patch.object(sp, "ARTIFACTS_DIR", art_dir), patch.object(sp, "JOB_DIR", job_dir):
        sp.run_chained_kaggle_training(
            api=mock_api,
            kaggle_username="e2etest",
            target_hours=10.2,
            session_hours=3.6,
            poll_sec=0.0,
        )
    assert call_idx["n"] == 3
    assert mock_api.quota_view.call_count == 3
    promoted = json.loads((art_dir / "training_state.json").read_text(encoding="utf-8"))
    assert promoted["session_count"] == 3
    assert float(promoted["cumulative_gpu_seconds"]) >= 10.2 * 3600.0


# ============================================================================
# F14: >= 10h chained remote Kaggle GPU training run
# ============================================================================


@pytest.mark.tier1
def test_t1_f14_01(kaggle_evidence: Dict[str, Any]) -> None:
    st = kaggle_evidence["state"]
    assert float(st["cumulative_gpu_seconds"]) >= 36000.0
    assert int(st["session_count"]) >= 2


@pytest.mark.tier1
def test_t1_f14_02(kaggle_evidence: Dict[str, Any]) -> None:
    sessions = kaggle_evidence["sessions"]
    assert len(sessions) >= 2, "Expected >= 2 Kaggle session directories under artifacts/sessions/"
    for s in sessions:
        log_txt = s["log_text"]
        assert "Tesla T4" in log_txt or "T4" in log_txt, f"Missing Tesla T4 CUDA evidence in {s['dir']}"
        assert "cpu" not in str(s["state"].get("gpu_name", "")).lower()


@pytest.mark.tier1
def test_t1_f14_03(kaggle_evidence: Dict[str, Any]) -> None:
    sessions = kaggle_evidence["sessions"]
    assert len(sessions) >= 2
    prev_steps = -1
    prev_cum = -1.0
    sum_sess = 0.0
    for s in sessions:
        st = s["state"]
        assert st is not None
        gs = int(st["global_steps"])
        cum = float(st["cumulative_gpu_seconds"])
        sess_s = float(st["session_gpu_train_seconds"])
        assert gs > prev_steps
        assert cum > prev_cum
        prev_steps = gs
        prev_cum = cum
        sum_sess += sess_s
    assert abs(sum_sess - prev_cum) <= max(60.0, 0.02 * prev_cum)


@pytest.mark.tier1
def test_t1_f14_04(artifacts_dir: Path) -> None:
    import torch

    for name in ("ckpt_latest.pt", "ckpt_best.pt"):
        p = artifacts_dir / name
        assert p.exists(), f"Missing {p}"
        assert 0 < p.stat().st_size < 10 * 1024 * 1024
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        assert int(ckpt["obs_dim"]) == 56 and int(ckpt["act_dim"]) == 6


@pytest.mark.tier1
def test_t1_f14_05(artifacts_dir: Path) -> None:
    import onnx

    onnx_p = artifacts_dir / "flight_student.onnx"
    hdr_p = artifacts_dir / "flight_controller.h"
    assert onnx_p.exists() and 0 < onnx_p.stat().st_size < 50 * 1024
    m = onnx.load(str(onnx_p))
    in_dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in m.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value if d.dim_value > 0 else d.dim_param for d in m.graph.output[0].type.tensor_type.shape.dim]
    assert in_dims[1] == 56 and out_dims[1] == 6
    hdr = hdr_p.read_text(encoding="utf-8")
    for macro in ("AETHER_OBS_DIM 56", "AETHER_H1 88", "AETHER_H2 64", "AETHER_ACT_DIM 6"):
        assert macro in hdr
    assert "aether_gnc_step" in hdr


# ============================================================================
# F15: Automated Monte Carlo, OOD & ONNX parity suite + 3D visuals
# ============================================================================


@pytest.mark.tier1
def test_t1_f15_01(mc_suite_result: Dict[str, Any]) -> None:
    summary_file = mc_suite_result["summary_json"]
    assert summary_file.exists()
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    for key in ("in_distribution", "ood", "onnx_parity", "overall_pass"):
        assert key in data, f"Missing {key} in mc_evaluation_summary.json"
    assert data["overall_pass"] is True


@pytest.mark.tier1
def test_t1_f15_02(mc_suite_result: Dict[str, Any]) -> None:
    ind = mc_suite_result["result"]["in_distribution"]
    assert float(ind["pass_rate"]) >= 0.98
    assert float(ind["crash_rate"]) == 0.0
    assert float(ind["vz_abs_max_m_s"]) <= 1.5
    assert float(ind["vxy_max_m_s"]) <= 1.0
    assert float(ind["tilt_max_deg"]) <= 5.0
    assert float(ind["omega_max_rad_s"]) <= 0.15
    by_mode = ind["by_mode"]
    for m in ("POWERED_PRECISION", "DIVERT_PRECISION"):
        assert float(by_mode[m]["miss_median_m"]) <= 1.0
        assert float(by_mode[m]["miss_max_m"]) <= 5.0
    for m in ("HOVERSLAM", "GLIDESLOPE_AERO"):
        assert float(by_mode[m]["miss_median_m"]) <= 2.0
        assert float(by_mode[m]["miss_max_m"]) <= 8.0


@pytest.mark.tier1
def test_t1_f15_03(mc_suite_result: Dict[str, Any]) -> None:
    ood = mc_suite_result["result"]["ood"]
    assert float(ood["pass_rate"]) >= 0.90
    assert float(ood["crash_rate"]) == 0.0
    assert float(ood["vz_abs_max_m_s"]) <= 2.0
    assert float(ood["tilt_max_deg"]) <= 8.0


@pytest.mark.tier1
def test_t1_f15_04(mc_suite_result: Dict[str, Any]) -> None:
    par = mc_suite_result["result"]["onnx_parity"]
    assert float(par["max_abs_diff_pytorch"]) < 1e-4
    assert float(par["max_abs_diff_c99"]) < 1e-5
    assert float(par["rollout_r_diff_m"]) < 0.25
    assert float(par["rollout_vz_diff_m_s"]) < 0.15
    assert float(par["latency_mean_ms"]) < 0.2


@pytest.mark.tier1
def test_t1_f15_05(artifacts_dir: Path, mc_suite_result: Dict[str, Any], tmp_path: Path) -> None:
    from ai_gnc.generate_mission_report import main as gen_report

    work = tmp_path / "report_out"
    work.mkdir(parents=True, exist_ok=True)
    for fn in ("flight_student.onnx", "flight_controller.h"):
        shutil.copy2(artifacts_dir / fn, work / fn)
    shutil.copy2(mc_suite_result["summary_json"], work / "mc_evaluation_summary.json")

    gen_report(artifacts_dir=work)
    md = (work / "mission_viability_report.md").read_text(encoding="utf-8")
    assert "56" in md and "88" in md and "64" in md and "11,102" in md
    assert (work / "trajectories_summary.json").exists()
    plots = list(work.glob("*.png")) + list(work.glob("*.gif"))
    assert len(plots) >= 2 and all(p.stat().st_size > 1024 for p in plots)


# ============================================================================
# F16: Opaque-box E2E suite & workspace hygiene
# ============================================================================


@pytest.mark.tier1
def test_t1_f16_01(
    gym_env_factory: Any,
    onnx_controller: Any,
    api_client: Any,
) -> None:
    from ai_gnc.hil_serial_bridge import HILSerialBridge

    env = gym_env_factory(body="Moon")
    obs, _ = env.reset(seed=1, randomize=False)
    assert obs.shape == (56,)
    act = onnx_controller.predict(obs)
    assert act.shape == (6,)

    fake_ser = MagicMock()
    fake_ser.read.return_value = struct.pack("<6f", *([0.0] * 6))
    hil = HILSerialBridge(port=None)
    hil.ser = fake_ser
    hil.step_hil(obs)
    assert len(fake_ser.write.call_args[0][0]) == 224

    with api_client.websocket_connect("/ws/sim") as ws:
        ws.send_json({"target_body": "Moon"})
        frame = ws.receive_json()
        assert "r" in frame and "throttle" in frame


@pytest.mark.tier1
def test_t1_f16_02(
    vehicle_factory: Any,
    guidance_profiles: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig
    from core.mission_spec_solver import MissionSpecRequest, MissionSpecSolver

    res = MissionSpecSolver().solve(MissionSpecRequest(target_body="Earth", payload_mass_kg=1200.0))
    assert len(res.recommended_parts_list) >= 4
    v = vehicle_factory.assemble(res.recommended_parts_list, payload_mass_kg=1200.0)
    ecfg = EnvConfig(body="Earth")
    env = gym_env_factory(body="Earth")
    st = SimState6DOF(
        r=np.array([35.0, -25.0, 650.0]),
        v=np.array([-2.5, 2.0, -40.0]),
        q=np.array([0.02, -0.02, 0.0, 0.9996]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.90,
        m_rcs=v.rcs_capacity_kg,
    )
    ok, rep = guidance_profiles.is_mission_feasible(v, ecfg, st, "HOVERSLAM")
    assert ok is True, f"Solver recommended stack infeasible on Earth HOVERSLAM: {rep}"
    configure_gym_env(env, v, ecfg, st, mode_id=1)
    out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
    assert out["terminated"] is True
    assert out["miss_m"] <= 8.0
    assert abs(out["vz_m_s"]) <= 1.5
    assert out["vxy_m_s"] <= 1.0
    assert out["tilt_deg"] <= 5.0
    assert out["omega_norm"] <= 0.15


@pytest.mark.tier1
def test_t1_f16_03(
    gym_env_factory: Any,
    vehicle_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    env = gym_env_factory(body="Moon")
    st = SimState6DOF(
        r=np.array([25.0, -20.0, 420.0]),
        v=np.array([-2.0, 1.5, -18.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.6,
        m_rcs=v.rcs_capacity_kg,
    )
    configure_gym_env(env, v, EnvConfig(body="Moon"), st, mode_id=0)
    out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
    thr = out["traj_throttle"]
    assert len(thr) > 20
    # Exclude initial 5 ticks and final 5 ticks (ignition/cutoff transients)
    mid = thr[5:-5]
    assert float(np.std(np.diff(mid))) < 0.08


@pytest.mark.tier1
def test_t1_f16_04(repo_root: Path) -> None:
    unit_files = [
        "tests/test_propulsion_and_6dof.py",
        "tests/test_actuators_independent.py",
        "tests/test_integrated_rl_scvx.py",
        "tests/test_benchmark_landing.py",
        "tests/test_embedded_student.py",
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *unit_files, "-q"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Existing unit tests failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
def test_t1_f16_05(repo_root: Path) -> None:
    assert not (repo_root / ".agents").exists(), "Forbidden .agents directory found inside d:\\PINNACLE"
    assert not (repo_root / "TEST_READY.md").exists(), "Forbidden TEST_READY.md found inside d:\\PINNACLE root"
    assert not (repo_root / "tests" / "e2e" / "__init__.py").exists()
