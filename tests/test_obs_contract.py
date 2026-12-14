"""TDD contract tests for canonical 56-dim observation and action-to-wrench mapping."""

from __future__ import annotations

import math
import numpy as np
import pytest

from ai_gnc.obs_spec import (
    ACT_DIM,
    LANDING_MODES,
    OBS_DIM,
    action_to_wrench,
    build_observation,
)
from core.dynamics_6dof import SimState6DOF
from core.environment_hazards import EnvConfig, EnvironmentHazards
from core.vehicle_assembler import VehicleAssembler


def _make_setup(body: str = "Earth", engine: str = "engine_lmde_apollo"):
    assembler = VehicleAssembler()
    parts = [
        "nosecone_aero",
        "payload_bay_std",
        "tank_cryo_med",
        "grid_fin_ti",
        "rcs_pod_n2",
    ]
    if engine != "engine_cluster_quad":
        parts.append("tvc_actuator_2axis")
    parts.extend([engine, "landing_legs_quad"])
    vehicle = assembler.assemble(parts)
    cfg = EnvConfig(body=body, wind_base_vec=(12.0, -6.0, 0.0), cd_scale=1.25, terrain_amp_m=4.0, terrain_seed=3)
    env = EnvironmentHazards(config=cfg)
    state = SimState6DOF(
        r=np.array([40.0, -30.0, 250.0], dtype=np.float64),
        v=np.array([-4.0, 3.0, -25.0], dtype=np.float64),
        q=np.array([0.05, -0.04, 0.25, 0.966], dtype=np.float64),
        omega=np.array([0.1, -0.15, 0.05], dtype=np.float64),
        m_prop=vehicle.propellant_capacity_kg * 0.7,
        m_rcs=vehicle.rcs_capacity_kg * 0.8,
    )
    return vehicle, env, state


def test_constants_and_shape_bounds() -> None:
    assert OBS_DIM == 56
    assert ACT_DIM == 6
    assert LANDING_MODES == ("POWERED_PRECISION", "HOVERSLAM", "GLIDESLOPE_AERO", "DIVERT_PRECISION")

    vehicle, env, state = _make_setup()
    prev_act = np.array([0.1, -0.2, 0.4, -0.3, 0.5, -0.1], dtype=np.float32)
    ctx = {"delta_p": 0.05, "delta_y": -0.075}
    obs = build_observation(state, vehicle, env, ctx=ctx, prev_action=prev_act, mode_id=2)

    assert obs.shape == (56,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(obs >= -10.0) and np.all(obs <= 10.0)

    # prev_action[2:6], gimbal_angles, act_mask[0:4], mode_onehot[0:4]
    np.testing.assert_allclose(obs[42:46], prev_act[2:6], atol=1e-6)
    np.testing.assert_allclose(obs[46:48], [0.05 / 0.25, -0.075 / 0.25], atol=1e-6)
    np.testing.assert_allclose(obs[48:52], np.array(vehicle.actuator_mask, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(obs[52:56], np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), atol=1e-6)


def test_obs_q_sign_invariance_and_yaw_continuity() -> None:
    vehicle, env, state = _make_setup()
    obs_pos = build_observation(state, vehicle, env, mode_id=0)
    state_neg = SimState6DOF(
        r=state.r.copy(),
        v=state.v.copy(),
        q=-state.q.copy(),
        omega=state.omega.copy(),
        m_prop=state.m_prop,
        m_rcs=state.m_rcs,
    )
    obs_neg = build_observation(state_neg, vehicle, env, mode_id=0)
    np.testing.assert_allclose(obs_pos, obs_neg, atol=1e-6)

    # Continuity across yaw = +-180 deg
    yaw_a = math.pi - 1e-4
    yaw_b = -math.pi + 1e-4
    q_a = np.array([0.0, 0.0, math.sin(0.5 * yaw_a), math.cos(0.5 * yaw_a)], dtype=np.float64)
    q_b = np.array([0.0, 0.0, math.sin(0.5 * yaw_b), math.cos(0.5 * yaw_b)], dtype=np.float64)
    s_a = SimState6DOF(r=state.r, v=state.v, q=q_a, omega=state.omega, m_prop=state.m_prop, m_rcs=state.m_rcs)
    s_b = SimState6DOF(r=state.r, v=state.v, q=q_b, omega=state.omega, m_prop=state.m_prop, m_rcs=state.m_rcs)
    obs_a = build_observation(s_a, vehicle, env, mode_id=0)
    obs_b = build_observation(s_b, vehicle, env, mode_id=0)
    np.testing.assert_allclose(obs_a[15:21], obs_b[15:21], atol=5e-4)
    np.testing.assert_allclose(obs_a[12:15], obs_b[12:15], atol=1e-4)


def test_obs_terrain_agl_and_mode_string_resolution() -> None:
    vehicle, env, state = _make_setup("Earth")
    z_terr = env.terrain_elevation(state.r[0], state.r[1])
    expected_agl = max(0.0, state.r[2] - z_terr)
    obs = build_observation(state, vehicle, env, mode_id="DIVERT_PRECISION")
    assert obs[2] == pytest.approx(expected_agl / 1000.0, rel=1e-5)
    assert obs[5] == pytest.approx(math.tanh(expected_agl / 15.0), rel=1e-5)
    np.testing.assert_allclose(obs[52:56], [0.0, 0.0, 0.0, 1.0], atol=1e-6)


def test_action_to_wrench_cutoff_min_throttle_rcs_gating_and_inertia_scaling() -> None:
    vehicle, _, _ = _make_setup("Moon", "engine_merlin_1d")
    _, _, inertia = vehicle.mass_properties(0.6, 0.8)
    i_diag = np.diag(inertia)

    # High AGL (>= 5.0 m): lateral RCS trim MUST be zero regardless of a[0:2]
    # Cutoff zone: a[2] <= -0.5 with allow_cutoff=True -> Fz == 0.0
    w_cut = action_to_wrench(
        np.array([1.0, -1.0, -0.5, 1.0, -0.5, 0.5]),
        vehicle,
        inertia=inertia,
        agl_m=50.0,
        allow_cutoff=True,
    )
    assert w_cut[0] == 0.0 and w_cut[1] == 0.0
    assert w_cut[2] == 0.0
    np.testing.assert_allclose(w_cut[3:6], i_diag * np.array([1.5, 1.5, 0.5]) * np.array([1.0, -0.5, 0.5]), rtol=1e-6)

    # allow_cutoff=False: a[2] = -1.0 maps to min_throttle * max_thrust_n
    w_nocut = action_to_wrench(
        np.array([0.8, -0.8, -1.0, 0.0, 0.0, 0.0]),
        vehicle,
        inertia=inertia,
        agl_m=10.0,
        allow_cutoff=False,
    )
    assert w_nocut[2] == pytest.approx(vehicle.min_throttle * vehicle.max_thrust_n, rel=1e-6)

    # Low AGL (< 5.0 m): deadband |a| <= 0.1 -> 0, full |a| == 1.0 -> <= 600 N
    w_dead = action_to_wrench(np.array([0.09, -0.10, 1.0, 0.0, 0.0, 0.0]), vehicle, inertia=inertia, agl_m=2.0, allow_cutoff=True)
    assert w_dead[0] == 0.0 and w_dead[1] == 0.0
    assert w_dead[2] == pytest.approx(vehicle.max_thrust_n, rel=1e-6)

    w_trim = action_to_wrench(np.array([1.0, -1.0, -0.49, 0.0, 0.0, 0.0]), vehicle, inertia=inertia, agl_m=2.0, allow_cutoff=True)
    assert 0.0 < w_trim[0] <= 600.0
    assert -600.0 <= w_trim[1] < 0.0
    assert w_trim[2] >= vehicle.min_throttle * vehicle.max_thrust_n
