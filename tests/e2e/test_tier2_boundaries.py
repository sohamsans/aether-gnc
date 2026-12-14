"""Tier 2: Boundary, corner, and negative-rejection E2E tests (80 tests: F01-F16 x 5)."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from conftest import (
    CANONICAL_LANDING_MODES,
    EXPECTED_ACT_DIM,
    EXPECTED_OBS_DIM,
    VEHICLE_STACKS,
    configure_gym_env,
    python_c99_reference,
)


# ============================================================================
# F01 Boundaries: Thermodynamics & gravity scaling
# ============================================================================


@pytest.mark.tier2
def test_t2_f01_01(env_factory: Any) -> None:
    for body, g0 in (("Moon", 1.62), ("Earth", 9.80665)):
        for gs in (0.70, 0.78, 1.0, 1.22, 1.30):
            env = env_factory(body=body, gravity_scale=gs)
            g = env.gravity_vec(0.0)
            assert abs(float(g[2]) - (-g0 * gs)) < 1e-6


@pytest.mark.tier2
def test_t2_f01_02(env_factory: Any) -> None:
    for body in ("Moon", "Europa"):
        env = env_factory(body=body)
        assert float(env.pressure_pa(0.0)) == 0.0
        assert float(env.atmospheric_density(0.0)) == 0.0
        assert float(env.speed_of_sound(0.0)) == 340.0


@pytest.mark.tier2
def test_t2_f01_03(env_factory: Any) -> None:
    env = env_factory(body="Earth")
    np.testing.assert_allclose(env.gravity_vec(-10.0), env.gravity_vec(0.0), atol=0.0)
    assert float(env.atmospheric_density(-10.0)) == float(env.atmospheric_density(0.0))
    assert float(env.pressure_pa(-10.0)) == float(env.pressure_pa(0.0))


@pytest.mark.tier2
def test_t2_f01_04(env_factory: Any) -> None:
    env = env_factory(body="Earth")
    rho = float(env.atmospheric_density(200000.0))
    p = float(env.pressure_pa(200000.0))
    a = float(env.speed_of_sound(200000.0))
    g = env.gravity_vec(200000.0)
    assert math.isfinite(rho) and rho >= 0.0
    assert math.isfinite(p) and p >= 0.0
    assert math.isfinite(a) and a >= 50.0
    assert abs(float(g[2])) < env.g0


@pytest.mark.tier2
def test_t2_f01_05(env_factory: Any) -> None:
    from core.environment_hazards import EnvConfig, EnvironmentHazards

    with pytest.raises(ValueError):
        EnvironmentHazards("Pluto")
    with pytest.raises(ValueError):
        EnvironmentHazards("Moon", config=EnvConfig(body="InvalidBody"))


# ============================================================================
# F02 Boundaries: Wind, shear & OU gust model
# ============================================================================


@pytest.mark.tier2
def test_t2_f02_01(env_factory: Any) -> None:
    env = env_factory(body="Earth", wind_base_vec=(0.0, 0.0, 0.0), gust_scale=0.0)
    for _ in range(20):
        env.step_wind(0.02)
    np.testing.assert_allclose(env.wind_velocity(np.array([0.0, 0.0, 100.0])), np.zeros(3), atol=0.0)


@pytest.mark.tier2
def test_t2_f02_02(env_factory: Any) -> None:
    for speed in (15.0, 20.0):
        for body in ("Mars", "Titan", "Earth"):
            env = env_factory(body=body, wind_base_vec=(speed, 0.0, 0.0), wind_shear_alpha=0.14, gust_scale=0.0)
            w = env.wind_velocity(100.0)
            assert abs(float(np.linalg.norm(w)) - speed) < 1e-6
        for body in ("Moon", "Europa"):
            env = env_factory(body=body, wind_base_vec=(speed, 0.0, 0.0), gust_scale=0.0)
            np.testing.assert_allclose(env.wind_velocity(100.0), np.zeros(3), atol=0.0)


@pytest.mark.tier2
def test_t2_f02_03(env_factory: Any) -> None:
    env = env_factory(body="Earth", wind_base_vec=(10.0, 0.0, 0.0), wind_shear_alpha=0.14, gust_scale=0.0)
    w_low = float(env.wind_velocity(0.01)[0])
    w_high = float(env.wind_velocity(50000.0)[0])
    assert 5.0 <= w_low < 10.0
    assert 10.0 < w_high <= 20.0


@pytest.mark.tier2
def test_t2_f02_04(env_factory: Any) -> None:
    env = env_factory(body="Moon", wind_base_vec=(20.0, 20.0, 0.0), gust_scale=2.0, seed=5)
    env.step_wind(0.02)
    np.testing.assert_allclose(env.wind_velocity(np.array([0.0, 0.0, 100.0])), np.zeros(3), atol=0.0)


@pytest.mark.tier2
def test_t2_f02_05(env_factory: Any) -> None:
    env = env_factory(body="Mars", wind_base_vec=(7.0, -3.0, 0.0), gust_scale=1.0, seed=13)
    env.step_wind(0.02)
    w_before = env.wind_velocity(120.0).copy()
    env.step_wind(0.0)
    w_after = env.wind_velocity(120.0).copy()
    np.testing.assert_allclose(w_before, w_after, atol=1e-12)
    w_vec = env.wind_velocity(np.array([5.0, -3.0, 120.0]))
    np.testing.assert_allclose(w_before, w_vec, atol=1e-12)
    assert np.all(np.isfinite(w_after))


# ============================================================================
# F03 Boundaries: Vehicle assembly & geometry
# ============================================================================


@pytest.mark.tier2
def test_t2_f03_01(vehicle_factory: Any) -> None:
    with pytest.raises(ValueError):
        vehicle_factory.assemble([])
    with pytest.raises(ValueError):
        vehicle_factory.assemble(["nonexistent_part"])


@pytest.mark.tier2
def test_t2_f03_02(vehicle_factory: Any) -> None:
    v = vehicle_factory.assemble(["nosecone_aero", "payload_bay_std", "tank_cryo_med"])
    assert v.max_thrust_n == 0.0
    assert any("no main engine" in w.lower() for w in v.warnings)


@pytest.mark.tier2
def test_t2_f03_03(vehicle_factory: Any) -> None:
    v = vehicle_factory.assemble(["payload_bay_std", "tank_cryo_med", "engine_lmde_apollo"])
    assert v.actuator_mask == [1, 0, 0, 0]
    assert any("roll" in w.lower() for w in v.warnings)


@pytest.mark.tier2
def test_t2_f03_04(vehicle_factory: Any) -> None:
    v = vehicle_factory.canonical_stack("lmde")
    m_oob, z_oob, i_oob = v.mass_properties(-0.5, 2.5)
    m_clamped, z_clamped, i_clamped = v.mass_properties(0.0, 1.0)
    assert m_oob == m_clamped
    assert z_oob == z_clamped
    np.testing.assert_array_equal(i_oob, i_clamped)


@pytest.mark.tier2
def test_t2_f03_05(vehicle_factory: Any) -> None:
    v0 = vehicle_factory.canonical_stack("lmde", payload_mass_kg=0.0)
    v_heavy = vehicle_factory.canonical_stack("lmde", payload_mass_kg=10000.0)
    _, z0, _ = v0.mass_properties(1.0, 1.0)
    _, z_heavy, _ = v_heavy.mass_properties(1.0, 1.0)
    assert z_heavy > z0
    assert v_heavy.tvc_lever_arm_m > v0.tvc_lever_arm_m


# ============================================================================
# F04 Boundaries: Parameterized Cd, backpressure & propellant clamping
# ============================================================================


@pytest.mark.tier2
def test_t2_f04_01(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("merlin_fins")
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 1000.0]),
        v=np.array([0.0, 0.0, -60.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    dt = 0.02
    drag_dvs = []
    for cd_s in (0.50, 0.62, 1.75, 2.00):
        env = env_factory(body="Earth", cd_scale=cd_s)
        s1 = Dynamics6DOF(v, env).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=dt)
        g_z = float(env.gravity_vec(1000.0)[2])
        drag_dvs.append((float(s1.v[2]) - (-60.0)) - g_z * dt)
    assert drag_dvs[0] < drag_dvs[1] < drag_dvs[2] < drag_dvs[3]
    assert abs((drag_dvs[3] / drag_dvs[0]) - 4.0) < 0.15


@pytest.mark.tier2
def test_t2_f04_02(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Titan")
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 0.0]),
        v=np.zeros(3),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    # 10% LMDE thrust = 4504 N < p_atm * A_e (~10694 N) -> T_eff == 0 -> zero main lateral/torque, aux preserved
    s1 = Dynamics6DOF(v, env).step(
        s0,
        np.array([500.0, -500.0, 4504.0]),
        np.array([800.0, -800.0, 0.0]),
        1.5,
        0.1,
        dt=0.02,
        aux_force_body=np.zeros(3),
        aux_torque_body=np.array([0.0, 0.0, 200.0]),
    )
    assert abs(float(s1.v[0])) < 1e-6 and abs(float(s1.v[1])) < 1e-6
    assert abs(float(s1.omega[0])) < 1e-6 and abs(float(s1.omega[1])) < 1e-6
    assert float(s1.omega[2]) > 1e-4


@pytest.mark.tier2
def test_t2_f04_03(env_factory: Any, vehicle_factory: Any) -> None:
    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Titan")
    p_atm = float(env.pressure_pa(0.0))
    t_eff = max(0.0, v.max_thrust_n - p_atm * v.nozzle_exit_area_m2)
    m_mid, _, _ = v.mass_properties(0.1, 1.0)
    twr_sl = t_eff / (m_mid * abs(float(env.gravity_vec(0.0)[2])))
    assert t_eff > 30000.0
    assert twr_sl > 1.8


@pytest.mark.tier2
def test_t2_f04_04(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.array([1.0, -1.0, -5.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=0.0,
        m_rcs=0.0,
    )
    dt = 0.02
    s1 = Dynamics6DOF(v, env).step(
        s0,
        np.array([0.0, 0.0, 45040.0]),
        np.array([100.0, 100.0, 0.0]),
        15.0,
        1.0,
        dt=dt,
        aux_torque_body=np.array([0.0, 0.0, 100.0]),
    )
    assert s1.m_prop == 0.0 and s1.m_rcs == 0.0
    np.testing.assert_allclose(s1.v, s0.v + env.gravity_vec(100.0) * dt, atol=1e-4)
    np.testing.assert_allclose(s1.omega, np.zeros(3), atol=1e-6)


@pytest.mark.tier2
def test_t2_f04_05(env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import Dynamics6DOF, SimState6DOF

    v = vehicle_factory.canonical_stack("merlin_fins")
    env = env_factory(body="Earth", wind_base_vec=(5.0, 0.0, 0.0), wind_shear_alpha=0.0, gust_scale=0.0)
    s0 = SimState6DOF(
        r=np.array([0.0, 0.0, 100.0]),
        v=np.array([5.0, 0.0, 0.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.5,
        m_rcs=v.rcs_capacity_kg,
    )
    s1 = Dynamics6DOF(v, env).step(s0, np.zeros(3), np.zeros(3), 0.0, 0.0, dt=0.02)
    assert np.all(np.isfinite(s1.v)) and np.all(np.isfinite(s1.omega))
    assert abs(float(s1.v[0]) - 5.0) < 1e-6
    np.testing.assert_allclose(s1.omega, np.zeros(3), atol=1e-6)


# ============================================================================
# F05 Boundaries: 2-stage ControlAllocator
# ============================================================================


@pytest.mark.tier2
def test_t2_f05_01() -> None:
    from actuators.base_actuator import ControlAllocator

    f, tau, dm_m, dm_r, diag = ControlAllocator([]).allocate_and_apply(np.ones(6), {}, 0.02)
    np.testing.assert_array_equal(f, np.zeros(3))
    np.testing.assert_array_equal(tau, np.zeros(3))
    assert dm_m == 0.0 and dm_r == 0.0 and diag == {}


@pytest.mark.tier2
def test_t2_f05_02() -> None:
    from actuators.base_actuator import ControlAllocator
    from actuators.tvc_gimbal import TVCGimbalActuator

    tvc = TVCGimbalActuator(45040.0, 0.10, 311.0, max_gimbal_deg=6.0, slew_rate_deg_s=45.0)
    alloc = ControlAllocator([tvc])
    ctx = {"cmd_thrust_n": 45040.0, "z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 1000.0, "allow_cutoff": False}
    alloc.allocate_and_apply(np.array([0.0, 0.0, 45040.0, 1e6, -1e6, 0.0]), ctx, 0.02)
    max_step = math.radians(45.0) * 0.02 + 1e-9
    assert abs(tvc.delta_p) <= max_step and abs(tvc.delta_p) <= math.radians(6.0) + 1e-9
    assert abs(tvc.delta_y) <= max_step and abs(tvc.delta_y) <= math.radians(6.0) + 1e-9


@pytest.mark.tier2
def test_t2_f05_03() -> None:
    from actuators.tvc_gimbal import TVCGimbalActuator

    tvc = TVCGimbalActuator(45040.0, 0.10, 311.0, 6.0, 45.0)
    ctx_cut = {"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 1000.0, "cmd_thrust_n": 0.0, "allow_cutoff": True}
    f_cut, _, dm_cut, _ = tvc.apply(np.array([0.0, 0.0, 0.0]), ctx_cut, 0.02)
    assert float(f_cut[2]) == 0.0 and dm_cut == 0.0

    ctx_nocut = dict(ctx_cut, allow_cutoff=False)
    f_nocut, _, dm_nocut, _ = tvc.apply(np.array([0.0, 0.0, 0.0]), ctx_nocut, 0.02)
    assert float(f_nocut[2]) >= 0.10 * 45040.0 * 0.98 and dm_nocut > 0.0


@pytest.mark.tier2
def test_t2_f05_04() -> None:
    from actuators.aero_grid_fins import AeroGridFinsActuator
    from actuators.base_actuator import ControlAllocator

    fins = AeroGridFinsActuator(1.6)
    ctx = {"rho": 0.0, "air_speed_m_s": 500.0, "z_cg_m": 4.0, "total_height_m": 10.0}
    f, tau, dm_m, dm_r = fins.apply(np.array([0.2, -0.2, 0.1]), ctx, 0.02)
    np.testing.assert_array_equal(f, np.zeros(3))
    np.testing.assert_array_equal(tau, np.zeros(3))
    assert dm_m == 0.0 and dm_r == 0.0
    f_a, tau_a, _, _, _ = ControlAllocator([fins]).allocate_and_apply(np.array([0.0, 0.0, 0.0, 100.0, 100.0, 50.0]), ctx, 0.02)
    assert np.all(np.isfinite(f_a)) and np.all(np.isfinite(tau_a))


@pytest.mark.tier2
def test_t2_f05_05() -> None:
    from actuators.base_actuator import ControlAllocator
    from actuators.cold_gas_rcs import ColdGasRCSActuator
    from actuators.tvc_gimbal import TVCGimbalActuator

    alloc = ControlAllocator([TVCGimbalActuator(45040.0, 0.10, 311.0), ColdGasRCSActuator()])
    legacy_ctx = {"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 500.0, "m_rcs": 50.0, "rho_atm": 0.0, "speed_m_s": 10.0}
    f, tau, dm_m, dm_r, _ = alloc.allocate_and_apply(np.array([0.0, 0.0, 20000.0, 200.0, -200.0, 50.0]), legacy_ctx, 0.02)
    assert np.all(np.isfinite(f)) and np.all(np.isfinite(tau))
    assert dm_m >= 0.0 and dm_r >= 0.0


# ============================================================================
# F06 Boundaries: Feasibility rejections
# ============================================================================


@pytest.mark.tier2
def test_t2_f06_01(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    st = SimState6DOF(
        r=np.array([0.0, 0.0, 400.0]),
        v=np.array([0.0, 0.0, -20.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg,
        m_rcs=v.rcs_capacity_kg,
    )
    ok, _ = guidance_profiles.is_mission_feasible(v, EnvConfig(body="Earth"), st, "POWERED_PRECISION")
    assert ok is False


@pytest.mark.tier2
def test_t2_f06_02(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    st_full = SimState6DOF(
        r=np.array([10.0, 0.0, 450.0]),
        v=np.array([0.0, 0.0, -20.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 1.0,
        m_rcs=v.rcs_capacity_kg,
    )
    st_light = SimState6DOF(
        r=np.array([10.0, 0.0, 450.0]),
        v=np.array([0.0, 0.0, -20.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.45,
        m_rcs=v.rcs_capacity_kg,
    )
    ok_full, _ = guidance_profiles.is_mission_feasible(v, EnvConfig(body="Mars"), st_full, "POWERED_PRECISION")
    ok_light, _ = guidance_profiles.is_mission_feasible(v, EnvConfig(body="Mars"), st_light, "POWERED_PRECISION")
    assert ok_full is False
    assert ok_light is True


@pytest.mark.tier2
def test_t2_f06_03(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("rl10c_fins")
    st = SimState6DOF(
        r=np.array([20.0, 0.0, 500.0]),
        v=np.array([0.0, 0.0, -20.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.7,
        m_rcs=v.rcs_capacity_kg,
    )
    for body in ("Moon", "Europa"):
        ok, _ = guidance_profiles.is_mission_feasible(v, EnvConfig(body=body), st, "GLIDESLOPE_AERO")
        assert ok is False


@pytest.mark.tier2
def test_t2_f06_04(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("methalox_fins")
    st = SimState6DOF(
        r=np.array([20.0, 0.0, 600.0]),
        v=np.array([0.0, 0.0, -30.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.25,
        m_rcs=v.rcs_capacity_kg,
    )
    ok, _ = guidance_profiles.is_mission_feasible(v, EnvConfig(body="Moon"), st, "HOVERSLAM")
    assert ok is False


@pytest.mark.tier2
def test_t2_f06_05(guidance_profiles: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    cfg = EnvConfig(body="Moon")

    # Insufficient altitude / stopping distance
    st_low = SimState6DOF(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -40.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)
    assert guidance_profiles.is_mission_feasible(v, cfg, st_low, "POWERED_PRECISION")[0] is False

    # Insufficient propellant dv
    st_dry = SimState6DOF(np.array([0.0, 0.0, 500.0]), np.array([0.0, 0.0, -40.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), v.propellant_capacity_kg * 0.01, v.rcs_capacity_kg)
    assert guidance_profiles.is_mission_feasible(v, cfg, st_dry, "POWERED_PRECISION")[0] is False

    # Insufficient coast RCS torque impulse
    s20 = math.sin(math.radians(20.0))
    c20 = math.cos(math.radians(20.0))
    st_norcs = SimState6DOF(np.array([0.0, 0.0, 400.0]), np.array([0.0, 0.0, -25.0]), np.array([s20, 0.0, 0.0, c20]), np.zeros(3), v.propellant_capacity_kg * 0.5, 0.0)
    assert guidance_profiles.is_mission_feasible(v, cfg, st_norcs, "HOVERSLAM")[0] is False


# ============================================================================
# F07 Boundaries: 56D Observation & action_to_wrench gates
# ============================================================================


@pytest.mark.tier2
def test_t2_f07_01(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    q = np.array([0.12, -0.08, 0.45, 0.8813], dtype=np.float64)
    q = q / np.linalg.norm(q)
    st_pos = SimState6DOF(np.array([20.0, -10.0, 200.0]), np.array([-3.0, 2.0, -15.0]), q, np.array([0.05, -0.03, 0.02]), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)
    st_neg = SimState6DOF(st_pos.r, st_pos.v, -q, st_pos.omega, st_pos.m_prop, st_pos.m_rcs)
    o_pos = obs_contract.build_observation(st_pos, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    o_neg = obs_contract.build_observation(st_neg, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    assert float(np.max(np.abs(o_pos - o_neg))) < 1e-6


@pytest.mark.tier2
def test_t2_f07_02(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    q_p = np.array([0.0, 0.0, math.sin(math.radians(179.9) * 0.5), math.cos(math.radians(179.9) * 0.5)])
    q_m = np.array([0.0, 0.0, math.sin(math.radians(-179.9) * 0.5), math.cos(math.radians(-179.9) * 0.5)])
    st_p = SimState6DOF(np.array([15.0, 5.0, 150.0]), np.array([-1.0, 0.5, -10.0]), q_p, np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)
    st_m = SimState6DOF(st_p.r, st_p.v, q_m, st_p.omega, st_p.m_prop, st_p.m_rcs)
    op = obs_contract.build_observation(st_p, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    om = obs_contract.build_observation(st_m, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    assert float(np.max(np.abs(op - om))) < 0.02


@pytest.mark.tier2
def test_t2_f07_03(obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Earth")
    st = SimState6DOF(
        r=np.array([1e6, -1e6, 1e6]),
        v=np.array([1e5, -1e5, -1e5]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.array([50.0, -50.0, 50.0]),
        m_prop=0.0,
        m_rcs=0.0,
    )
    obs = obs_contract.build_observation(st, v, env, {}, np.zeros(6, dtype=np.float32), 3)
    assert obs.shape == (56,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert float(np.max(np.abs(obs))) <= 10.0


@pytest.mark.tier2
def test_t2_f07_04(obs_contract: Any, vehicle_factory: Any) -> None:
    v = vehicle_factory.canonical_stack("lmde")
    w_cut = obs_contract.action_to_wrench(np.array([0.0, 0.0, -0.50, 0.0, 0.0, 0.0], dtype=np.float32), v, agl_m=50.0, allow_cutoff=True)
    w_lit = obs_contract.action_to_wrench(np.array([0.0, 0.0, -0.49, 0.0, 0.0, 0.0], dtype=np.float32), v, agl_m=50.0, allow_cutoff=True)
    assert float(w_cut[2]) == 0.0
    assert float(w_lit[2]) >= v.min_throttle * v.max_thrust_n


@pytest.mark.tier2
def test_t2_f07_05(obs_contract: Any, vehicle_factory: Any) -> None:
    v = vehicle_factory.canonical_stack("lmde")
    w_high = obs_contract.action_to_wrench(np.array([1.0, -1.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32), v, agl_m=5.0, allow_cutoff=True)
    w_dead = obs_contract.action_to_wrench(np.array([0.10, -0.10, 0.2, 0.0, 0.0, 0.0], dtype=np.float32), v, agl_m=4.9, allow_cutoff=True)
    w_act = obs_contract.action_to_wrench(np.array([1.0, -1.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32), v, agl_m=4.9, allow_cutoff=True)
    assert float(w_high[0]) == 0.0 and float(w_high[1]) == 0.0
    assert float(w_dead[0]) == 0.0 and float(w_dead[1]) == 0.0
    assert 0.0 < float(w_act[0]) <= 600.0 and -600.0 <= float(w_act[1]) < 0.0


# ============================================================================
# F08 Boundaries: RocketLanding6DOFEnv termination & clamping
# ============================================================================


@pytest.mark.tier2
def test_t2_f08_01(gym_env_factory: Any) -> None:
    env_a = gym_env_factory(body="Moon")
    env_b = gym_env_factory(body="Moon")
    env_a.reset(seed=7, randomize=False)
    env_b.reset(seed=7, randomize=False)
    raw = np.array([5.0, -5.0, 3.0, -4.0, 4.0, -9.0], dtype=np.float32)
    clipped = np.clip(raw, -1.0, 1.0)
    oa, ra, ta, tra, _ = env_a.step(raw)
    ob, rb, tb, trb, _ = env_b.step(clipped)
    np.testing.assert_array_equal(oa, ob)
    assert ra == rb and ta == tb and tra == trb


@pytest.mark.tier2
def test_t2_f08_02(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    env = gym_env_factory(body="Moon")
    env.reset(seed=3, randomize=False)
    env.state = SimState6DOF(
        r=np.array([0.0, 0.0, 0.25]),
        v=np.array([0.0, 0.0, -30.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.5,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    _, reward, term, _, info = env.step(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32))
    assert term is True
    assert float(reward) <= -200.0
    assert isinstance(info, dict)


@pytest.mark.tier2
def test_t2_f08_03(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    env = gym_env_factory(body="Moon")
    env.reset(seed=4, randomize=False)
    env.state = SimState6DOF(
        r=np.array([0.0, 0.0, 300.0]),
        v=np.array([0.0, 0.0, 0.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.9,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    total_r = 0.0
    steps = 0
    trunc_flag = False
    for _ in range(2500):
        mass, _, _ = env.vehicle.mass_properties(env.state.m_prop / env.vehicle.propellant_capacity_kg, 1.0)
        g_mag = abs(float(env.env.gravity_vec(env.state.r[2])[2]))
        thr = np.clip((mass * g_mag) / env.vehicle.max_thrust_n, env.vehicle.min_throttle, 1.0)
        a2 = -0.5 + 1.5 * ((thr - env.vehicle.min_throttle) / max(1.0 - env.vehicle.min_throttle, 1e-6))
        a2 = float(np.clip(a2 + 0.02 * (-float(env.state.v[2])), -0.45, 1.0))
        _, r, term, trunc, _ = env.step(np.array([0.0, 0.0, a2, 0.0, 0.0, 0.0], dtype=np.float32))
        total_r += float(r)
        steps += 1
        if term or trunc:
            trunc_flag = bool(trunc)
            break
    assert steps == 2500 and trunc_flag is True
    assert total_r < 0.0


@pytest.mark.tier2
def test_t2_f08_04(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    env = gym_env_factory(body="Moon")
    env.reset(seed=6, randomize=False)
    env.env.reset(seed=6, config=EnvConfig(body="Moon", terrain_amp_m=4.0, terrain_seed=3))
    tz_pad = float(env.env.terrain_elevation(0.0, 0.0))
    tz_crater = float(env.env.terrain_elevation(80.0, 0.0))
    assert tz_pad == 0.0 and abs(tz_crater) > 0.2
    env.state = SimState6DOF(
        r=np.array([80.0, 0.0, tz_crater + 0.12]),
        v=np.array([0.0, 0.0, -4.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=env.vehicle.propellant_capacity_kg * 0.5,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    _, _, term, _, _ = env.step(np.array([0.0, 0.0, -0.8, 0.0, 0.0, 0.0], dtype=np.float32))
    assert term is True


@pytest.mark.tier2
def test_t2_f08_05(gym_env_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF

    env = gym_env_factory(body="Moon")
    env.reset(seed=8, randomize=False)
    env.state = SimState6DOF(
        r=np.array([0.0, 0.0, 500.0]),
        v=np.array([0.0, 0.0, -5.0]),
        q=np.array([0.0, 0.0, 0.0, 1.0]),
        omega=np.zeros(3),
        m_prop=0.0,
        m_rcs=env.vehicle.rcs_capacity_kg,
    )
    for _ in range(10):
        obs, _, _, _, _ = env.step(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        assert env.state.m_prop == 0.0
        assert np.all(np.isfinite(obs)) and float(np.max(np.abs(obs))) <= 10.0


# ============================================================================
# F09 Boundaries: Guidance teacher edge cases
# ============================================================================


@pytest.mark.tier2
def test_t2_f09_01() -> None:
    from core.scvx_guidance import SCvxDescentGuidance

    scvx = SCvxDescentGuidance(np.array([0.0, 0.0, -9.80665]), max_accel_m_s2=25.0)
    a_cmd = scvx.compute_acceleration(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 5.0]))
    assert np.all(np.isfinite(a_cmd))
    assert float(np.linalg.norm(a_cmd)) <= 25.0 + 1e-6


@pytest.mark.tier2
def test_t2_f09_02(teacher_policy: Any) -> None:
    obs_base = np.zeros(56, dtype=np.float32)
    obs_base[2] = 0.25  # agl = 250 m
    obs_base[5] = 1.0
    obs_base[8] = -0.25  # vz = -25 m/s
    obs_base[15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    obs_base[18:21] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs_base[27] = 0.12  # stop_margin = 0.12 > 0.08
    obs_base[53] = 1.0   # HOVERSLAM mode_onehot[1]

    obs_off = obs_base.copy()
    obs_off[42] = -1.0  # prev_action fz = off
    a_off = teacher_policy.predict(obs_off)
    assert float(a_off[2]) <= -0.5

    obs_lit = obs_base.copy()
    obs_lit[42] = 0.2   # prev_action fz = lit
    a_lit = teacher_policy.predict(obs_lit)
    assert float(a_lit[2]) > -0.5


@pytest.mark.tier2
def test_t2_f09_03(teacher_policy: Any) -> None:
    obs = np.zeros(56, dtype=np.float32)
    obs[15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    obs[18:21] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs[42] = 0.5   # previously lit
    obs[53] = 1.0   # HOVERSLAM

    # Case 1: agl <= 0.20 m
    obs1 = obs.copy()
    obs1[2] = 0.15 / 1000.0
    obs1[5] = math.tanh(0.15 / 15.0)
    obs1[8] = -0.02
    assert float(teacher_policy.predict(obs1)[2]) <= -0.5

    # Case 2: agl < 1.5 m and vz >= -0.3
    obs2 = obs.copy()
    obs2[2] = 1.0 / 1000.0
    obs2[5] = math.tanh(1.0 / 15.0)
    obs2[8] = -0.1 / 100.0
    assert float(teacher_policy.predict(obs2)[2]) <= -0.5


@pytest.mark.tier2
def test_t2_f09_04(teacher_policy: Any, obs_contract: Any, env_factory: Any, vehicle_factory: Any) -> None:
    from core.dynamics_6dof import SimState6DOF, quat_to_rot_matrix

    v = vehicle_factory.canonical_stack("lmde")
    env = env_factory(body="Moon")
    q_180 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    st = SimState6DOF(
        r=np.array([40.0, -30.0, 100.0]),
        v=np.array([0.0, 0.0, -8.0]),
        q=q_180,
        omega=np.zeros(3),
        m_prop=v.propellant_capacity_kg * 0.6,
        m_rcs=v.rcs_capacity_kg,
    )
    obs = obs_contract.build_observation(st, v, env, {}, np.zeros(6, dtype=np.float32), 0)
    act = teacher_policy.predict(obs)
    rot = quat_to_rot_matrix(q_180)
    tilt_inert = rot @ np.array([float(act[4]), -float(act[3]), 0.0], dtype=np.float64)
    # Must steer thrust toward (-x, +y) = (-40, +30)
    assert float(tilt_inert[0]) < -0.05 and float(tilt_inert[1]) > 0.05


@pytest.mark.tier2
def test_t2_f09_05(teacher_policy: Any) -> None:
    obs = np.zeros(56, dtype=np.float32)
    obs[0:3] = np.array([0.05, -0.04, 0.15], dtype=np.float32)
    obs[8] = -0.10
    obs[15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    obs[18:21] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs[29] = 0.05  # prop_alpha
    obs[30] = 0.0   # rcs_alpha
    obs[52] = 1.0
    act = teacher_policy.predict(obs)
    assert act.shape == (6,) and np.all(np.isfinite(act)) and float(np.max(np.abs(act))) <= 1.0


# ============================================================================
# F10 Boundaries: TorchBatch6DOFEnv edge cases
# ============================================================================


@pytest.mark.tier2
def test_t2_f10_01(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    ecfg = EnvConfig(body="Moon")
    st = SimState6DOF(np.array([10.0, -5.0, 250.0]), np.array([-1.0, 0.5, -12.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)

    ne = gym_env_factory(body="Moon")
    configure_gym_env(ne, v, ecfg, st, mode_id=0)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, ecfg, st, 0)])

    act = np.array([0.0, 0.0, 0.3, 0.02, -0.01, 0.0], dtype=np.float32)
    act_t = torch.tensor(act[None, :], dtype=torch.float64)
    max_diff = 0.0
    for _ in range(50):
        onp, _, _, _, _ = ne.step(act)
        ot, _, _, _, _ = te.step(act_t)
        assert ot.shape == (1, 56)
        max_diff = max(max_diff, float(np.max(np.abs(onp - ot.detach().cpu().numpy()[0]))))
    assert max_diff < 1e-4


@pytest.mark.tier2
def test_t2_f10_02(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    ecfg = EnvConfig(body="Titan")
    st = SimState6DOF(np.array([0.0, 0.0, 100.0]), np.array([0.0, 0.0, -5.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)

    ne = gym_env_factory(body="Titan")
    configure_gym_env(ne, v, ecfg, st, mode_id=0)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, ecfg, st, 0)])

    # a[2] = -0.45 -> ~11.5% throttle (~5180 N < p_atm * A_e ~ 10694 N) -> T_eff == 0
    act = np.array([0.0, 0.0, -0.45, 0.1, -0.1, 0.0], dtype=np.float32)
    onp, _, _, _, _ = ne.step(act)
    ot, _, _, _, _ = te.step(torch.tensor(act[None, :], dtype=torch.float64))
    assert float(np.max(np.abs(onp - ot.detach().cpu().numpy()[0]))) < 1e-4


@pytest.mark.tier2
def test_t2_f10_03(vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("lmde")
    st = SimState6DOF(np.array([0.0, 0.0, 200.0]), np.array([0.0, 0.0, -5.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), 0.01, 0.01)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, EnvConfig(body="Moon"), st, 0)])
    ot, _, _, _, info = te.step(torch.tensor([[0.0, 0.0, 1.0, 0.5, -0.5, 0.5]], dtype=torch.float64))
    assert torch.all(torch.isfinite(ot))
    assert float(info["m_prop"][0]) >= 0.0
    assert float(info["m_rcs"][0]) >= 0.0


@pytest.mark.tier2
def test_t2_f10_04(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    v = vehicle_factory.canonical_stack("merlin_fins")
    ecfg = EnvConfig(body="Earth", gravity_scale=1.30, wind_base_vec=(20.0, 0.0, 0.0), gust_scale=0.0, cd_scale=2.0)
    st = SimState6DOF(np.array([30.0, -20.0, 600.0]), np.array([-5.0, 4.0, -40.0]), np.array([0.01, -0.01, 0.0, 0.9999]), np.zeros(3), v.propellant_capacity_kg * 0.5, v.rcs_capacity_kg)

    ne = gym_env_factory(body="Earth")
    configure_gym_env(ne, v, ecfg, st, mode_id=1)
    te = TorchBatch6DOFEnv(batch_size=1, device="cpu", dtype=torch.float64)
    te.reset_from_specs([(v, ecfg, st, 1)])

    act = np.array([0.0, 0.0, 0.3, 0.02, -0.02, 0.0], dtype=np.float32)
    act_t = torch.tensor(act[None, :], dtype=torch.float64)
    max_obs = 0.0
    max_r = 0.0
    for _ in range(100):
        onp, _, _, _, _ = ne.step(act)
        ot, _, _, _, _ = te.step(act_t)
        max_obs = max(max_obs, float(np.max(np.abs(onp - ot.detach().cpu().numpy()[0]))))
        r_t, _, _ = te.get_states()
        max_r = max(max_r, float(np.max(np.abs(ne.state.r - r_t.detach().cpu().numpy()[0]))))
    assert max_obs < 1e-4 and max_r < 1e-4


@pytest.mark.tier2
def test_t2_f10_05(gym_env_factory: Any, vehicle_factory: Any) -> None:
    import torch
    from ai_gnc.torch_dynamics_6dof import TorchBatch6DOFEnv
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    combos = [
        ("Moon", "lmde", 0),
        ("Moon", "quad", 1),
        ("Mars", "quad_fins", 3),
        ("Earth", "merlin_fins", 1),
        ("Titan", "rl10c_fins", 2),
        ("Europa", "rl10c", 0),
        ("Mars", "lmde", 0),
        ("Earth", "methalox_fins", 2),
    ]
    np_envs = []
    specs = []
    for body, skey, mid in combos:
        v = vehicle_factory.canonical_stack(skey)
        ecfg = EnvConfig(body=body)
        st = SimState6DOF(np.array([15.0, -10.0, 400.0]), np.array([-2.0, 1.0, -20.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3), v.propellant_capacity_kg * 0.45, v.rcs_capacity_kg)
        ne = gym_env_factory(body=body)
        configure_gym_env(ne, v, ecfg, st, mode_id=mid)
        np_envs.append(ne)
        specs.append((v, ecfg, st, mid))

    te = TorchBatch6DOFEnv(batch_size=8, device="cpu", dtype=torch.float32)
    te.reset_from_specs(specs)
    act = np.array([0.0, 0.0, 0.1, 0.02, -0.02, 0.01], dtype=np.float32)
    act_t = torch.tensor(np.repeat(act[None, :], 8, axis=0), dtype=torch.float32)
    max_diff = 0.0
    for _ in range(40):
        obs_np = np.stack([ne.step(act)[0] for ne in np_envs], axis=0)
        ot, _, _, _, _ = te.step(act_t)
        max_diff = max(max_diff, float(np.max(np.abs(obs_np - ot.detach().cpu().numpy()))))
    assert max_diff < 1e-3


# ============================================================================
# F11 Boundaries: Training CPU guards, time-budget & resume resilience
# ============================================================================


@pytest.mark.tier2
def test_t2_f11_01(repo_root: Path, tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ai_gnc.train_kaggle", "--max-hours", "0.01", "--artifacts-dir", str(tmp_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0, "Expected non-smoke local CPU CLI invocation to refuse execution"


@pytest.mark.tier2
def test_t2_f11_02(tmp_path: Path) -> None:
    import ai_gnc.train_kaggle as tk

    with pytest.raises((RuntimeError, ValueError)):
        tk.main(artifacts_dir=tmp_path, n_samples=10000, epochs=5)


@pytest.mark.tier2
def test_t2_f11_03(repo_root: Path, tmp_path: Path) -> None:
    # Force CUDA unavailable even on GPU dev boxes to verify --require-gpu strictly fails
    code = (
        "import sys, torch; torch.cuda.is_available = lambda: False; "
        "import ai_gnc.train_kaggle as tk; "
        f"sys.argv = ['train_kaggle.py', '--smoke', '--require-gpu', '--artifacts-dir', r'{tmp_path}']; "
        "tk.main()"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), capture_output=True, text=True, timeout=30)
    assert proc.returncode != 0


@pytest.mark.tier2
def test_t2_f11_04(repo_root: Path, tmp_path: Path) -> None:
    art = tmp_path / "art"
    ckpt = tmp_path / "ckpt"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_gnc.train_kaggle",
            "--smoke",
            "--max-hours",
            "0.001",
            "--artifacts-dir",
            str(art),
            "--checkpoint-dir",
            str(ckpt),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Time-budget smoke exited {proc.returncode}:\n{proc.stderr}"
    assert (ckpt / "ckpt_latest.pt").exists() or (art / "ckpt_latest.pt").exists()
    assert (art / "flight_student.onnx").exists()
    assert (art / "flight_controller.h").exists()


@pytest.mark.tier2
def test_t2_f11_05(repo_root: Path, tmp_path: Path) -> None:
    art = tmp_path / "art"
    ckpt = tmp_path / "empty_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ai_gnc.train_kaggle",
            "--smoke",
            "--resume",
            "--max-hours",
            "0.01",
            "--artifacts-dir",
            str(art),
            "--checkpoint-dir",
            str(ckpt),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    sf = ckpt / "training_state.json" if (ckpt / "training_state.json").exists() else art / "training_state.json"
    st = json.loads(sf.read_text(encoding="utf-8"))
    assert int(st["session_count"]) == 1 and int(st["global_steps"]) > 0


# ============================================================================
# F12 Boundaries: C99 asymmetric dims, ONNX batch fallback, HIL & FastAPI guards
# ============================================================================


@pytest.mark.tier2
def test_t2_f12_01(artifacts_dir: Path, c99_step_fn: Any) -> None:
    hdr = (artifacts_dir / "flight_controller.h").read_text(encoding="utf-8")
    dims = {}
    for macro in ("AETHER_OBS_DIM", "AETHER_H1", "AETHER_H2", "AETHER_ACT_DIM"):
        m = re.search(rf"#define\s+{macro}\s+(\d+)", hdr)
        assert m is not None, f"Missing {macro}"
        dims[macro] = int(m.group(1))
    assert dims["AETHER_OBS_DIM"] == 56
    assert dims["AETHER_H1"] == 88
    assert dims["AETHER_H2"] == 64
    assert dims["AETHER_ACT_DIM"] == 6

    rng = np.random.default_rng(1201)
    obs = rng.uniform(-1.0, 1.0, size=(20, 56)).astype(np.float32)
    y_c99 = c99_step_fn(obs)
    y_ref = python_c99_reference(hdr, obs)
    assert float(np.max(np.abs(y_c99 - y_ref))) < 1e-5


@pytest.mark.tier2
def test_t2_f12_02(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from ai_gnc.embedded_inference import EmbeddedFlightController

    rng = np.random.default_rng(42)
    w = (rng.standard_normal((56, 6)) * 0.1).astype(np.float32)
    b = np.zeros((1, 6), dtype=np.float32)
    inp = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 56])
    out = helper.make_tensor_value_info("wrench", TensorProto.FLOAT, [1, 6])
    nodes = [
        helper.make_node("MatMul", ["obs", "w"], ["z"]),
        helper.make_node("Add", ["z", "b"], ["a"]),
        helper.make_node("Tanh", ["a"], ["wrench"]),
    ]
    model = helper.make_model(
        helper.make_graph(nodes, "Static1x56", [inp], [out], initializer=[numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")]),
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx_p = tmp_path / "static_1x56.onnx"
    onnx.save(model, str(onnx_p))

    ctrl = EmbeddedFlightController(onnx_p)
    batch = rng.uniform(-1.0, 1.0, size=(4, 56)).astype(np.float32)
    out_batch = ctrl.predict(batch)
    assert out_batch.shape == (4, 6)
    for i in range(4):
        np.testing.assert_allclose(out_batch[i], ctrl.predict(batch[i]), atol=1e-6)


@pytest.mark.tier2
def test_t2_f12_03() -> None:
    from ai_gnc.hil_serial_bridge import HILSerialBridge

    obs = np.zeros(56, dtype=np.float32)
    fake_ser = MagicMock()
    fake_ser.read.return_value = b"\x00" * 12  # truncated RX != 24 bytes
    bridge = HILSerialBridge(port=None)
    bridge.ser = fake_ser

    sentinel = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
    res_fb = bridge.step_hil(obs, fallback_fn=lambda _o: sentinel)
    np.testing.assert_allclose(res_fb, sentinel, atol=1e-7)
    res_zero = bridge.step_hil(obs, fallback_fn=None)
    np.testing.assert_array_equal(res_zero, np.zeros(6, dtype=np.float32))


@pytest.mark.tier2
def test_t2_f12_04(repo_root: Path) -> None:
    from fastapi.testclient import TestClient
    from backend.api_server import app

    with TestClient(app, raise_server_exceptions=False) as client:
        r_bad = client.post("/api/vehicle/assemble", json={"part_ids": [], "payload_mass_kg": 1200.0})
        assert r_bad.status_code >= 400

        with client.websocket_connect("/ws/sim") as ws:
            ws.send_json({"target_body": "Mars", "part_ids": []})
            fr = ws.receive_json()
            assert "r" in fr and "throttle" in fr and "fuel_pct" in fr


@pytest.mark.tier2
def test_t2_f12_05(repo_root: Path) -> None:
    from fastapi.testclient import TestClient
    from backend.api_server import app

    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.post("/api/mission/size", json={"target_body": "Pluto", "payload_mass_kg": 1200.0})
        assert r.status_code >= 400


# ============================================================================
# F13 Boundaries: Kaggle bridge error, force=True, quota & retry handling
# ============================================================================


@pytest.mark.tier2
def test_t2_f13_01(tmp_path: Path) -> None:
    import kaggle_bridge.sync_and_push as sp

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 15.0}
    mock_api.dataset_status.return_value = "ready"
    mock_api.dataset_create_version.return_value = MagicMock(error=None)
    mock_api.kernels_push.return_value = MagicMock(error="Bad dataset", invalid_dataset_sources=["bad/ds"], version_number=None)

    with patch.object(sp, "ARTIFACTS_DIR", tmp_path / "art"), patch.object(sp, "JOB_DIR", tmp_path / "job"):
        with pytest.raises(RuntimeError):
            sp.run_chained_kaggle_training(api=mock_api, kaggle_username="e2etest", target_hours=10.0, session_hours=3.6, poll_sec=0.0)


@pytest.mark.tier2
def test_t2_f13_02(tmp_path: Path) -> None:
    import kaggle_bridge.sync_and_push as sp

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 15.0}
    mock_api.dataset_status.return_value = "ready"
    mock_api.dataset_create_version.return_value = MagicMock(error=None)
    mock_api.kernels_push.return_value = MagicMock(error=None, invalid_dataset_sources=None, version_number=2)
    mock_api.kernels_status.return_value = MagicMock(status="ERROR", failureMessage="OOM")

    def _err_output(kernel_ref: str, path: str, force: bool = False) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aether-gnc-train.log").write_text("ERROR trace preserved\n", encoding="utf-8")

    mock_api.kernels_output.side_effect = _err_output
    art_dir = tmp_path / "art"
    with patch.object(sp, "ARTIFACTS_DIR", art_dir), patch.object(sp, "JOB_DIR", tmp_path / "job"):
        with pytest.raises(RuntimeError):
            sp.run_chained_kaggle_training(api=mock_api, kaggle_username="e2etest", target_hours=10.0, session_hours=3.6, poll_sec=0.0)
    assert mock_api.kernels_output.call_args.kwargs.get("force") is True
    assert (art_dir / "sessions" / "session_1" / "aether-gnc-train.log").exists()


@pytest.mark.tier2
def test_t2_f13_03(tmp_path: Path) -> None:
    import torch
    import kaggle_bridge.sync_and_push as sp

    art_dir = tmp_path / "art"
    art_dir.mkdir(parents=True, exist_ok=True)
    sentinel_ckpt = art_dir / "ckpt_best.pt"
    torch.save({"sentinel": 999}, sentinel_ckpt)

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 15.0}
    mock_api.dataset_status.return_value = "ready"
    mock_api.dataset_create_version.return_value = MagicMock(error=None)
    mock_api.kernels_push.return_value = MagicMock(error=None, invalid_dataset_sources=None, version_number=1)
    mock_api.kernels_status.return_value = MagicMock(status="COMPLETE", failureMessage=None)

    def _bad_output(kernel_ref: str, path: str, force: bool = False) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        # Missing Tesla T4 in log + global_steps=0
        (out / "aether-gnc-train.log").write_text("Running on CPU fallback\n", encoding="utf-8")
        (out / "training_state.json").write_text(
            json.dumps({"cumulative_gpu_seconds": 0.0, "session_gpu_train_seconds": 0.0, "gpu_name": "cpu", "session_count": 1, "global_steps": 0}),
            encoding="utf-8",
        )
        torch.save({"global_steps": 0}, out / "ckpt_best.pt")

    mock_api.kernels_output.side_effect = _bad_output
    with patch.object(sp, "ARTIFACTS_DIR", art_dir), patch.object(sp, "JOB_DIR", tmp_path / "job"):
        with pytest.raises(RuntimeError):
            sp.run_chained_kaggle_training(api=mock_api, kaggle_username="e2etest", target_hours=10.0, session_hours=3.6, poll_sec=0.0)
    preserved = torch.load(sentinel_ckpt, map_location="cpu", weights_only=False)
    assert preserved.get("sentinel") == 999


@pytest.mark.tier2
def test_t2_f13_04(tmp_path: Path) -> None:
    import kaggle_bridge.sync_and_push as sp

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 0.5}
    with patch.object(sp, "ARTIFACTS_DIR", tmp_path / "art"), patch.object(sp, "JOB_DIR", tmp_path / "job"):
        with pytest.raises(RuntimeError):
            sp.run_chained_kaggle_training(api=mock_api, kaggle_username="e2etest", target_hours=10.0, session_hours=3.6, poll_sec=0.0)
    mock_api.kernels_push.assert_not_called()


@pytest.mark.tier2
def test_t2_f13_05(tmp_path: Path) -> None:
    import torch
    import kaggle_bridge.sync_and_push as sp

    mock_api = MagicMock()
    mock_api.quota_view.return_value = {"remaining_hours": 15.0}
    mock_api.dataset_status.return_value = "ready"
    mock_api.dataset_create_version.return_value = MagicMock(error=None)
    mock_api.kernels_push.return_value = MagicMock(error=None, invalid_dataset_sources=None, version_number=4)
    mock_api.kernels_status.side_effect = [
        ConnectionError("transient 1"),
        ConnectionError("transient 2"),
        MagicMock(status="COMPLETE", failureMessage=None),
    ]

    def _ok_output(kernel_ref: str, path: str, force: bool = False) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aether-gnc-train.log").write_text("Tesla T4 CUDA\n", encoding="utf-8")
        (out / "training_state.json").write_text(
            json.dumps({
                "cumulative_gpu_seconds": 37000.0,
                "session_gpu_train_seconds": 37000.0,
                "gpu_name": "Tesla T4",
                "session_count": 1,
                "global_steps": 1000,
                "best_eval_score": 0.99,
            }),
            encoding="utf-8",
        )
        torch.save({"global_steps": 1000, "obs_dim": 56, "act_dim": 6}, out / "ckpt_latest.pt")

    mock_api.kernels_output.side_effect = _ok_output
    art_dir = tmp_path / "art"
    with patch.object(sp, "ARTIFACTS_DIR", art_dir), patch.object(sp, "JOB_DIR", tmp_path / "job"):
        sp.run_chained_kaggle_training(api=mock_api, kaggle_username="e2etest", target_hours=10.0, session_hours=3.6, poll_sec=0.0)
    assert mock_api.kernels_status.call_count == 3


# ============================================================================
# F14 Boundaries: Kaggle >= 10h remote GPU invariants
# ============================================================================


@pytest.mark.tier2
def test_t2_f14_01(kaggle_evidence: Dict[str, Any]) -> None:
    assert float(kaggle_evidence["state"]["cumulative_gpu_seconds"]) >= 36000.0


@pytest.mark.tier2
def test_t2_f14_02(kaggle_evidence: Dict[str, Any]) -> None:
    for s in kaggle_evidence["sessions"]:
        st = s["state"]
        assert st is not None
        assert float(st["session_gpu_train_seconds"]) > 600.0
        assert len(s["log_text"].strip()) > 100


@pytest.mark.tier2
def test_t2_f14_03(kaggle_evidence: Dict[str, Any]) -> None:
    sessions = kaggle_evidence["sessions"]
    assert len(sessions) >= 2
    best_scores = [float(s["state"]["best_eval_score"]) for s in sessions if s["state"] and "best_eval_score" in s["state"]]
    assert len(best_scores) >= 2
    for i in range(1, len(best_scores)):
        assert best_scores[i] >= best_scores[i - 1] - 1e-9


@pytest.mark.tier2
def test_t2_f14_04(artifacts_dir: Path) -> None:
    p = artifacts_dir / "flight_student.onnx"
    assert p.exists()
    sz = p.stat().st_size
    assert 0 < sz < 51200


@pytest.mark.tier2
def test_t2_f14_05(kaggle_evidence: Dict[str, Any]) -> None:
    gpu_name = str(kaggle_evidence["state"].get("gpu_name", ""))
    assert "t4" in gpu_name.lower() or "tesla" in gpu_name.lower() or "gpu" in gpu_name.lower()
    assert "cpu" not in gpu_name.lower()


# ============================================================================
# F15 Boundaries: OOD corners, determinism, sensitivity & report audit
# ============================================================================


@pytest.mark.tier2
def test_t2_f15_01(
    mc_suite_result: Dict[str, Any],
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    ood = mc_suite_result["result"]["ood"]
    assert float(ood["crash_rate"]) == 0.0
    assert float(ood["pass_rate"]) >= 0.90
    assert float(ood["vz_abs_max_m_s"]) <= 2.0
    assert float(ood["tilt_max_deg"]) <= 8.0

    # Verify extreme OOD gravity corners [0.70..0.78] and [1.22..1.30] end-to-end
    for body, skey, mode, g_scale, prop_alpha, z0, vz0 in (
        ("Moon", "lmde", "POWERED_PRECISION", 0.72, 0.55, 450.0, -18.0),
        ("Moon", "lmde", "POWERED_PRECISION", 1.28, 0.55, 450.0, -18.0),
        ("Mars", "quad_fins", "HOVERSLAM", 0.74, 0.45, 600.0, -30.0),
        ("Mars", "quad_fins", "HOVERSLAM", 1.26, 0.45, 600.0, -30.0),
    ):
        v = vehicle_factory.canonical_stack(skey)
        ecfg = EnvConfig(body=body, gravity_scale=g_scale)
        st = SimState6DOF(
            r=np.array([25.0, -20.0, z0]),
            v=np.array([-2.0, 1.5, vz0]),
            q=np.array([0.02, -0.02, 0.0, 0.9996]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * prop_alpha,
            m_rcs=v.rcs_capacity_kg,
        )
        ok, rep = guidance_profiles.is_mission_feasible(v, ecfg, st, mode)
        assert ok is True, f"OOD gravity corner ({body}, g={g_scale}) infeasible: {rep}"
        env = gym_env_factory(body=body)
        configure_gym_env(env, v, ecfg, st, mode_id=CANONICAL_LANDING_MODES.index(mode))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        assert out["terminated"] is True
        assert out["miss_m"] <= (5.0 if mode == "POWERED_PRECISION" else 8.0)
        assert abs(out["vz_m_s"]) <= 2.0
        assert out["tilt_deg"] <= 8.0


@pytest.mark.tier2
def test_t2_f15_02(
    mc_suite_result: Dict[str, Any],
    guidance_profiles: Any,
    vehicle_factory: Any,
    gym_env_factory: Any,
    onnx_controller: Any,
    rollout_runner: Any,
) -> None:
    from core.dynamics_6dof import SimState6DOF
    from core.environment_hazards import EnvConfig

    ood = mc_suite_result["result"]["ood"]
    assert float(ood["crash_rate"]) == 0.0
    assert float(ood["pass_rate"]) >= 0.90
    assert float(ood["vxy_max_m_s"]) <= 1.5
    assert float(ood["omega_max_rad_s"]) <= 0.25

    # Verify extreme OOD wind [15.5..20.0] m/s and cd_scale [0.50..0.62] U [1.75..2.00] corners
    for body, skey, mode, wind_vec, cd_scale, prop_alpha, z0, vz0 in (
        ("Earth", "merlin_fins", "HOVERSLAM", (18.5, 0.0, 0.0), 0.52, 0.45, 650.0, -40.0),
        ("Titan", "rl10c_fins", "GLIDESLOPE_AERO", (-12.0, 14.0, 0.0), 1.95, 0.60, 550.0, -25.0),
    ):
        v = vehicle_factory.canonical_stack(skey)
        ecfg = EnvConfig(body=body, wind_base_vec=wind_vec, gust_scale=0.5, cd_scale=cd_scale)
        st = SimState6DOF(
            r=np.array([35.0, -25.0, z0]),
            v=np.array([-3.0, 2.0, vz0]),
            q=np.array([0.02, -0.02, 0.0, 0.9996]),
            omega=np.zeros(3),
            m_prop=v.propellant_capacity_kg * prop_alpha,
            m_rcs=v.rcs_capacity_kg,
        )
        ok, rep = guidance_profiles.is_mission_feasible(v, ecfg, st, mode)
        assert ok is True, f"OOD wind/Cd corner ({body}, wind={wind_vec}, cd={cd_scale}) infeasible: {rep}"
        env = gym_env_factory(body=body)
        configure_gym_env(env, v, ecfg, st, mode_id=CANONICAL_LANDING_MODES.index(mode))
        out = rollout_runner(env, onnx_controller.predict, max_steps=2500)
        assert out["terminated"] is True
        assert out["miss_m"] <= 8.0
        assert abs(out["vz_m_s"]) <= 2.0
        assert out["tilt_deg"] <= 8.0


@pytest.mark.tier2
def test_t2_f15_03(artifacts_dir: Path, tmp_path: Path) -> None:
    from ai_gnc.mc_evaluator import run_mc_and_parity_suite

    onnx_p = artifacts_dir / "flight_student.onnx"
    r1 = run_mc_and_parity_suite(onnx_p, tmp_path / "run1", n_mc=10, n_ood=6, seed=42)
    r2 = run_mc_and_parity_suite(onnx_p, tmp_path / "run2", n_mc=10, n_ood=6, seed=42)
    assert abs(float(r1["in_distribution"]["pass_rate"]) - float(r2["in_distribution"]["pass_rate"])) < 1e-6
    assert abs(float(r1["in_distribution"]["miss_median_m"]) - float(r2["in_distribution"]["miss_median_m"])) < 1e-6
    assert abs(float(r1["ood"]["pass_rate"]) - float(r2["ood"]["pass_rate"])) < 1e-6


@pytest.mark.tier2
def test_t2_f15_04(tmp_path: Path) -> None:
    import torch
    from ai_gnc.flight_student_distill import FlightStudentMLP, export_onnx_student
    from ai_gnc.mc_evaluator import run_mc_and_parity_suite

    bad_model = FlightStudentMLP(56, 6)
    with torch.no_grad():
        for p in bad_model.parameters():
            p.zero_()
    bad_onnx = export_onnx_student(bad_model, tmp_path / "bad_zero_student.onnx")
    res = run_mc_and_parity_suite(bad_onnx, tmp_path / "bad_eval", n_mc=16, n_ood=8, seed=42)
    assert res["overall_pass"] is False


@pytest.mark.tier2
def test_t2_f15_05(artifacts_dir: Path, mc_suite_result: Dict[str, Any], tmp_path: Path) -> None:
    from ai_gnc.generate_mission_report import main as gen_report

    work = tmp_path / "report_audit"
    work.mkdir(parents=True, exist_ok=True)
    for fn in ("flight_student.onnx", "flight_controller.h"):
        shutil.copy2(artifacts_dir / fn, work / fn)
    shutil.copy2(mc_suite_result["summary_json"], work / "mc_evaluation_summary.json")
    gen_report(artifacts_dir=work)

    md = (work / "mission_viability_report.md").read_text(encoding="utf-8")
    assert "24 -> 64" not in md and "6,150" not in md
    assert "56" in md and "88" in md and "64" in md and "11,102" in md


# ============================================================================
# F16 Boundaries: Stress, errors, conservation & determinism
# ============================================================================


@pytest.mark.tier2
def test_t2_f16_01(onnx_controller: Any, c99_step_fn: Any, teacher_policy: Any) -> None:
    rng = np.random.default_rng(1601)
    obs = rng.uniform(-1.0, 1.0, size=(500, 56)).astype(np.float32)
    obs[:, 15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    obs[:, 18:21] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    obs[:, 52] = 1.0
    for arr in (onnx_controller.predict(obs), c99_step_fn(obs), teacher_policy.predict(obs)):
        assert arr.shape == (500, 6)
        assert np.all(np.isfinite(arr))
        assert float(np.max(np.abs(arr))) <= 1.0 + 1e-6


@pytest.mark.tier2
def test_t2_f16_02(tmp_path: Path) -> None:
    import onnxruntime as ort
    from ai_gnc.embedded_inference import EmbeddedFlightController

    with pytest.raises((FileNotFoundError, RuntimeError, OSError, ValueError, ort.capi.onnxruntime_pybind11_state.NoSuchFile)):
        EmbeddedFlightController(tmp_path / "nonexistent_model.onnx")


@pytest.mark.tier2
def test_t2_f16_03(onnx_controller: Any) -> None:
    import onnxruntime as ort

    with pytest.raises((ValueError, RuntimeError, TypeError, ort.capi.onnxruntime_pybind11_state.InvalidArgument)):
        onnx_controller.predict(np.zeros(24, dtype=np.float32))


@pytest.mark.tier2
def test_t2_f16_04(gym_env_factory: Any, onnx_controller: Any) -> None:
    env = gym_env_factory(body="Moon")
    obs, _ = env.reset(seed=77, randomize=False)
    m_prop_0 = float(env.state.m_prop)
    total_dm_m = 0.0
    max_q_err = 0.0
    for _ in range(1000):
        m_before = float(env.state.m_prop)
        act = onnx_controller.predict(obs)
        obs, _, term, trunc, info = env.step(act)
        m_after = float(env.state.m_prop)
        if isinstance(info, dict) and "mdot_main" in info:
            total_dm_m += float(info["mdot_main"]) * float(env.dt)
        else:
            total_dm_m += max(0.0, m_before - m_after)
        q_norm = float(np.linalg.norm(env.state.q))
        max_q_err = max(max_q_err, abs(q_norm - 1.0))
        if term or trunc:
            break
    m_prop_end = float(env.state.m_prop)
    assert abs(m_prop_end - max(0.0, m_prop_0 - total_dm_m)) / max(m_prop_0, 1.0) < 1e-4
    assert max_q_err < 1e-6


@pytest.mark.tier2
def test_t2_f16_05(gym_env_factory: Any, onnx_controller: Any, rollout_runner: Any) -> None:
    env1 = gym_env_factory(body="Moon")
    env2 = gym_env_factory(body="Moon")
    r1 = rollout_runner(env1, onnx_controller.predict, max_steps=1500, seed=777, randomize=True)
    r2 = rollout_runner(env2, onnx_controller.predict, max_steps=1500, seed=777, randomize=True)
    assert r1["steps"] == r2["steps"]
    np.testing.assert_array_equal(r1["r_td"], r2["r_td"])
    np.testing.assert_array_equal(r1["v_td"], r2["v_td"])
