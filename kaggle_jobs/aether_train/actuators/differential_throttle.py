"""Module 3: Multi-Engine Cluster Differential Throttling."""

from __future__ import annotations

from typing import Tuple
import numpy as np

from actuators.base_actuator import BaseActuator

G0 = 9.80665


class DifferentialThrottleActuator(BaseActuator):
    name = "differential_throttle"
    is_main_engine = True
    allocation_stage = 1

    def __init__(self, max_thrust_n: float = 280000.0, min_throttle: float = 0.20, isp_vac_s: float = 355.0, cluster_radius_m: float = 0.75) -> None:
        self.max_thrust_n = max_thrust_n
        self.min_throttle = min_throttle
        self.isp_vac_s = isp_vac_s
        self.cluster_radius_m = cluster_radius_m

    def effectiveness_columns(self, state_ctx: dict) -> np.ndarray:
        if "m_prop" in state_ctx and float(state_ctx["m_prop"]) <= 0.0:
            return np.zeros((6, 4), dtype=np.float64)
        if bool(state_ctx.get("allow_cutoff", False)) and float(state_ctx.get("cmd_thrust_n", 1.0)) <= 0.0:
            return np.zeros((6, 4), dtype=np.float64)

        # 4 engines at (+x, -x, +y, -y) * cluster_radius
        t_each = 0.25 * self.max_thrust_n
        r = self.cluster_radius_m
        B = np.zeros((6, 4), dtype=np.float64)
        B[2, :] = t_each  # All contribute to Fz
        B[4, 0] = -r * t_each
        B[4, 1] = r * t_each
        B[3, 2] = r * t_each
        B[3, 3] = -r * t_each
        return B

    def apply(self, cmd: np.ndarray, state_ctx: dict, dt: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if state_ctx.get("m_prop", 0.0) <= 0.0:
            return np.zeros(3), np.zeros(3), 0.0, 0.0

        allow_cutoff = bool(state_ctx.get("allow_cutoff", False))
        cmd_fz = state_ctx.get("cmd_thrust_n", None)
        if allow_cutoff and ((cmd_fz is not None and float(cmd_fz) <= 0.0) or float(np.sum(cmd)) <= 0.0):
            return np.zeros(3), np.zeros(3), 0.0, 0.0

        throttles = np.clip(cmd, self.min_throttle, 1.0)
        t_each = 0.25 * self.max_thrust_n * throttles
        fz = float(np.sum(t_each))
        tx = self.cluster_radius_m * float(t_each[2] - t_each[3])
        ty = self.cluster_radius_m * float(t_each[1] - t_each[0])
        force = np.array([0.0, 0.0, fz], dtype=np.float64)
        torque = np.array([tx, ty, 0.0], dtype=np.float64)
        mdot = fz / (self.isp_vac_s * G0)
        return force, torque, mdot, 0.0
