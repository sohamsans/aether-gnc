"""Module 1: 2-Axis Electromechanical TVC Nozzle Gimbal + Main Throttle."""

from __future__ import annotations

from typing import Tuple
import numpy as np

from actuators.base_actuator import BaseActuator

G0 = 9.80665


class TVCGimbalActuator(BaseActuator):
    name = "tvc_gimbal"
    is_main_engine = True
    allocation_stage = 1

    def __init__(self, max_thrust_n: float, min_throttle: float = 0.25, isp_vac_s: float = 363.0, max_gimbal_deg: float = 8.0, slew_rate_deg_s: float = 40.0) -> None:
        self.max_thrust_n = max_thrust_n
        self.min_throttle = min_throttle
        self.isp_vac_s = isp_vac_s
        self.max_gimbal_rad = np.deg2rad(max_gimbal_deg)
        self.slew_rate_rad_s = np.deg2rad(slew_rate_deg_s)
        self.delta_p = 0.0
        self.delta_y = 0.0

    def reset(self) -> None:
        self.delta_p = 0.0
        self.delta_y = 0.0

    def effectiveness_columns(self, state_ctx: dict) -> np.ndarray:
        if "m_prop" in state_ctx and float(state_ctx["m_prop"]) <= 0.0:
            return np.zeros((6, 3), dtype=np.float64)
        if bool(state_ctx.get("allow_cutoff", False)) and float(state_ctx.get("cmd_thrust_n", 1.0)) <= 0.0:
            return np.zeros((6, 3), dtype=np.float64)

        lever = max(0.5, float(state_ctx.get("z_cg_m", 4.0)) - float(state_ctx.get("nozzle_z_m", 0.0)))
        cmd_thrust = state_ctx.get("cmd_thrust_n", None)
        min_t_eff = max(self.min_throttle, 0.05) * self.max_thrust_n
        if cmd_thrust is None:
            t_eff = min_t_eff
        elif float(cmd_thrust) <= 0.0:
            t_eff = 0.0
        else:
            t_eff = min(max(float(cmd_thrust), min_t_eff), self.max_thrust_n)
        # Columns: [throttle_thrust_z, gimbal_pitch_rad, gimbal_yaw_rad]
        B = np.zeros((6, 3), dtype=np.float64)
        B[2, 0] = self.max_thrust_n  # Fz
        B[0, 2] = t_eff              # Fx from yaw gimbal
        B[1, 1] = -t_eff             # Fy from pitch gimbal
        B[3, 1] = -lever * t_eff     # Tx
        B[4, 2] = -lever * t_eff     # Ty
        return B

    def apply(self, cmd: np.ndarray, state_ctx: dict, dt: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if state_ctx.get("m_prop", 0.0) <= 0.0:
            return np.zeros(3), np.zeros(3), 0.0, 0.0

        target_dp = float(np.clip(cmd[1], -self.max_gimbal_rad, self.max_gimbal_rad))
        target_dy = float(np.clip(cmd[2], -self.max_gimbal_rad, self.max_gimbal_rad))

        max_step = self.slew_rate_rad_s * max(0.0, float(dt))
        self.delta_p += float(np.clip(target_dp - self.delta_p, -max_step, max_step))
        self.delta_y += float(np.clip(target_dy - self.delta_y, -max_step, max_step))

        allow_cutoff = bool(state_ctx.get("allow_cutoff", False))
        cmd_fz = state_ctx.get("cmd_thrust_n", None)
        if allow_cutoff and ((cmd_fz is not None and float(cmd_fz) <= 0.0) or float(cmd[0]) <= 0.0):
            return np.zeros(3), np.zeros(3), 0.0, 0.0

        throttle = float(np.clip(cmd[0], self.min_throttle, 1.0))

        thrust = throttle * self.max_thrust_n
        fx = thrust * np.sin(self.delta_y)
        fy = -thrust * np.sin(self.delta_p)
        fz = thrust * np.cos(self.delta_p) * np.cos(self.delta_y)
        force = np.array([fx, fy, fz], dtype=np.float64)

        lever = max(0.5, float(state_ctx.get("z_cg_m", 4.0)) - float(state_ctx.get("nozzle_z_m", 0.0)))
        r_nozzle = np.array([0.0, 0.0, -lever], dtype=np.float64)
        torque = np.cross(r_nozzle, force)
        mdot = thrust / (self.isp_vac_s * G0)
        return force, torque, mdot, 0.0
