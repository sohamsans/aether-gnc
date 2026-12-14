"""Canonical 56-dim observation and 6-dim action specification for AETHER-GNC."""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Union
import numpy as np

from core.dynamics_6dof import G0, SimState6DOF, quat_to_rot_matrix
from core.environment_hazards import EnvironmentHazards
from core.vehicle_assembler import AssembledVehicle

OBS_DIM: int = 56
ACT_DIM: int = 6

LANDING_MODES: tuple[str, ...] = (
    "POWERED_PRECISION",
    "HOVERSLAM",
    "GLIDESLOPE_AERO",
    "DIVERT_PRECISION",
)


def resolve_mode_id(mode: Optional[Union[int, str]] = 0) -> int:
    """Resolve landing mode index (0..3) from integer or mode name."""
    if mode is None:
        return 0
    if isinstance(mode, (int, np.integer)):
        idx = int(mode)
        if not 0 <= idx < len(LANDING_MODES):
            raise ValueError(f"Invalid landing mode id {idx}; expected 0..{len(LANDING_MODES) - 1}.")
        return idx
    name = str(mode).strip().upper()
    if name not in LANDING_MODES:
        raise ValueError(f"Unknown landing mode '{mode}'; expected one of {LANDING_MODES}.")
    return LANDING_MODES.index(name)


def build_observation(
    state: SimState6DOF,
    vehicle: AssembledVehicle,
    env: EnvironmentHazards,
    ctx: Optional[Mapping[str, Any]] = None,
    prev_action: Optional[np.ndarray] = None,
    mode_id: Union[int, str, None] = 0,
) -> np.ndarray:
    """Build canonical 56-dim float32 observation vector clipped to [-10.0, 10.0]."""
    ctx_map = ctx or {}
    m_id = resolve_mode_id(mode_id)

    prop_a = float(np.clip(state.m_prop / max(vehicle.propellant_capacity_kg, 1e-6), 0.0, 1.0))
    rcs_a = float(np.clip(state.m_rcs / max(vehicle.rcs_capacity_kg, 1e-6), 0.0, 1.0))
    if "mass_props" in ctx_map:
        mass, z_cg, inertia = ctx_map["mass_props"]
    else:
        mass, z_cg, inertia = vehicle.mass_properties(prop_a, rcs_a)
    ixx = float(inertia[0, 0])

    rx = float(state.r[0])
    ry = float(state.r[1])
    rz = float(state.r[2])
    z_terr = float(ctx_map["z_terr"]) if "z_terr" in ctx_map else float(env.terrain_elevation(rx, ry))
    agl = max(0.0, rz - z_terr)

    vx, vy, vz = float(state.v[0]), float(state.v[1]), float(state.v[2])
    rot = ctx_map["rot"] if "rot" in ctx_map else quat_to_rot_matrix(state.q)

    t_sim = float(ctx_map.get("t", 0.0))
    if "wind_inert" in ctx_map:
        wind = np.asarray(ctx_map["wind_inert"], dtype=np.float64)
    else:
        wind = env.wind_velocity(state.r, t=t_sim)

    v_rel_inert = state.v - wind
    if "air_vel_body" in ctx_map:
        air_vel_body = np.asarray(ctx_map["air_vel_body"], dtype=np.float64)
    else:
        air_vel_body = rot.T @ v_rel_inert

    speed_rel = float(ctx_map["air_speed_m_s"]) if "air_speed_m_s" in ctx_map else float(np.linalg.norm(v_rel_inert))
    rho = float(ctx_map["rho"]) if "rho" in ctx_map else float(env.atmospheric_density(rz))
    q_dyn = float(ctx_map["q_dyn"]) if "q_dyn" in ctx_map else (0.5 * rho * speed_rel * speed_rel)

    g_eff = float(-env.gravity_vec(rz)[2])
    p_atm = float(env.pressure_pa(rz))
    a_e = float(getattr(vehicle, "nozzle_exit_area_m2", 0.0))
    t_eff = max(0.0, float(vehicle.max_thrust_n) - p_atm * a_e)
    twr_eff = t_eff / max(mass * max(g_eff, 1e-3), 1e-6)
    min_thr = float(vehicle.min_throttle)
    twr_min_eff = min_thr * twr_eff

    t_go = float(np.clip(agl / max(-vz, 1.0), 0.1, 60.0))
    zem_x = rx + vx * t_go
    zem_y = ry + vy * t_go
    a_net_up = max(0.5, (t_eff / max(mass, 1.0)) * 0.906 - g_eff)
    stop_dist = (max(0.0, -vz) ** 2) / (2.0 * a_net_up)
    r_xy_norm = math.hypot(rx, ry)
    glideslope_err = float(np.clip((r_xy_norm / max(agl, 1.0) - 0.5) / 2.0, -2.0, 2.0))

    m_without_prop = max(mass - max(0.0, float(state.m_prop)), 1.0)
    dv_rem = float(vehicle.isp_vac_s) * G0 * math.log(max(mass, m_without_prop) / m_without_prop)

    a_sound = max(float(env.speed_of_sound(rz)), 50.0)
    mach = speed_rel / a_sound
    cd_base = float(getattr(vehicle, "cd_base", 0.45))
    cd_scale = float(getattr(env.config, "cd_scale", 1.0))
    cd_eff = (cd_base + 0.35 * math.exp(-((mach - 1.05) ** 2) / 0.08)) * cd_scale
    a_ref = float(getattr(vehicle, "frontal_area_m2", math.pi * (0.5 * getattr(vehicle, "diameter_m", 2.4)) ** 2))
    drag_accel_proxy = (q_dyn * a_ref * cd_eff) / max(mass, 1.0)

    if "tau_xy_auth_nm" in ctx_map:
        tau_xy_auth = float(ctx_map["tau_xy_auth_nm"])
    else:
        mask = vehicle.actuator_mask
        tau_xy_auth = 0.0
        if mask[0] and state.m_prop > 0.0:
            lever = max(0.5, float(getattr(vehicle, "tvc_lever_arm_m", z_cg - vehicle.nozzle_z_m)))
            tau_xy_auth += t_eff * lever * math.sin(math.radians(float(vehicle.gimbal_deg)))
        if mask[2] and state.m_prop > 0.0:
            tau_xy_auth += 0.25 * t_eff * float(vehicle.cluster_radius_m) * max(0.0, 1.0 - min_thr)
        if mask[1] and state.m_rcs > 0.0:
            tau_xy_auth += 4500.0
        if mask[3]:
            fin_lever = max(1.0, float(vehicle.total_height_m) - z_cg)
            tau_xy_auth += fin_lever * q_dyn * float(vehicle.fin_area_m2) * 1.8 * math.radians(20.0)

    if prev_action is None:
        prev_act_2_6 = np.zeros(4, dtype=np.float64)
    else:
        pa = np.asarray(prev_action, dtype=np.float64).reshape(-1)
        prev_act_2_6 = pa[2:6] if pa.size >= 6 else np.zeros(4, dtype=np.float64)

    has_tvc = bool(vehicle.actuator_mask[0])
    delta_p = float(ctx_map.get("delta_p", 0.0)) if has_tvc else 0.0
    delta_y = float(ctx_map.get("delta_y", 0.0)) if has_tvc else 0.0

    obs = np.zeros(OBS_DIM, dtype=np.float64)
    # [0:3] Coarse target-relative pos
    obs[0] = rx / 500.0
    obs[1] = ry / 500.0
    obs[2] = agl / 1000.0
    # [3:6] Fine terminal target-relative pos
    obs[3] = math.tanh(rx / 10.0)
    obs[4] = math.tanh(ry / 10.0)
    obs[5] = math.tanh(agl / 15.0)
    # [6:9] Coarse inertial vel
    obs[6:9] = state.v / 100.0
    # [9:12] Fine terminal inertial vel
    obs[9:12] = np.tanh(state.v / 5.0)
    # [12:15] Body air-relative vel
    obs[12:15] = air_vel_body / 100.0
    # [15:21] Continuous 6D orientation (R[:, 0], R[:, 2])
    obs[15:18] = rot[:, 0]
    obs[18:21] = rot[:, 2]
    # [21:24] Body angular rates
    obs[21:24] = state.omega / 2.0
    # [24:26] Fine predicted zero-effort lateral miss
    obs[24] = math.tanh(zem_x / 25.0)
    obs[25] = math.tanh(zem_y / 25.0)
    # [26] Normalized time-to-go
    obs[26] = t_go / 60.0
    # [27] Fine vertical stopping-distance margin
    obs[27] = math.tanh((agl - stop_dist) / 15.0)
    # [28] Glideslope alignment error
    obs[28] = glideslope_err
    # [29:33] Propellant, RCS, dv, g_eff
    obs[29] = prop_a
    obs[30] = rcs_a
    obs[31] = dv_rem / 1500.0
    obs[32] = g_eff / 10.0
    # [33:36] TWR and throttle floor
    obs[33] = math.log1p(max(0.0, twr_eff)) / 6.0
    obs[34] = min_thr
    obs[35] = math.log1p(max(0.0, twr_min_eff)) / 5.0
    # [36:39] Aerodynamics
    obs[36] = math.log1p(max(0.0, q_dyn) / 100.0) / 7.0
    obs[37] = cd_eff / 2.0
    obs[38] = drag_accel_proxy / 20.0
    # [39:42] Torque authority & wind
    obs[39] = (tau_xy_auth / max(ixx, 1.0)) / 5.0
    obs[40] = float(wind[0]) / 30.0
    obs[41] = float(wind[1]) / 30.0
    # [42:46] prev_action[2:6]
    obs[42:46] = prev_act_2_6
    # [46:48] TVC gimbal angles
    obs[46] = delta_p / 0.25
    obs[47] = delta_y / 0.25
    # [48:52] actuator_mask[0:4]
    obs[48:52] = np.asarray(vehicle.actuator_mask[0:4], dtype=np.float64)
    # [52:56] landing_mode_onehot[0:4]
    obs[52 + m_id] = 1.0

    obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
    return np.clip(obs, -10.0, 10.0).astype(np.float32)


def action_to_wrench(
    action: np.ndarray,
    vehicle: AssembledVehicle,
    inertia: Optional[np.ndarray] = None,
    agl_m: float = 100.0,
    allow_cutoff: bool = True,
) -> np.ndarray:
    """Map normalized [-1, 1]^6 action to physical 6-DOF desired wrench [Fx, Fy, Fz, Tx, Ty, Tz]."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

    if inertia is None:
        _, _, i_mat = vehicle.mass_properties(0.5, 0.5)
        i_diag = np.diag(i_mat).astype(np.float64)
    else:
        i_arr = np.asarray(inertia, dtype=np.float64)
        i_diag = np.diag(i_arr) if i_arr.ndim == 2 else i_arr.reshape(3)

    # Lateral RCS trim gated strictly below 5.0 m AGL with 0.1 deadband, capped at 600 N
    if agl_m >= 5.0:
        fx_trim = 0.0
        fy_trim = 0.0
    else:
        ax = float(a[0])
        ay = float(a[1])
        fx_trim = 0.0 if abs(ax) <= 0.1 else math.copysign(((abs(ax) - 0.1) / 0.9) * 600.0, ax)
        fy_trim = 0.0 if abs(ay) <= 0.1 else math.copysign(((abs(ay) - 0.1) / 0.9) * 600.0, ay)

    min_thr = float(vehicle.min_throttle)
    a2 = float(a[2])
    if allow_cutoff:
        if a2 <= -0.5:
            throttle = 0.0
        else:
            throttle = min_thr + ((a2 + 0.5) / 1.5) * (1.0 - min_thr)
    else:
        throttle = min_thr + 0.5 * (a2 + 1.0) * (1.0 - min_thr)

    fz_cmd = throttle * float(vehicle.max_thrust_n)
    tau_cmd = i_diag * np.array([1.5, 1.5, 0.5], dtype=np.float64) * a[3:6]

    return np.array(
        [fx_trim, fy_trim, fz_cmd, float(tau_cmd[0]), float(tau_cmd[1]), float(tau_cmd[2])],
        dtype=np.float64,
    )
