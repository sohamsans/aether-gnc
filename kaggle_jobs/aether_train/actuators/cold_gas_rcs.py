"""Module 2: Cold-Gas N2/He RCS Pods for 3-axis attitude and lateral translation."""

from __future__ import annotations

from typing import Tuple
import numpy as np

from actuators.base_actuator import BaseActuator

G0 = 9.80665


class ColdGasRCSActuator(BaseActuator):
    name = "cold_gas_rcs"
    is_main_engine = False
    allocation_stage = 2

    def __init__(self, max_torque_nm: float = 4500.0, max_force_n: float = 2400.0, isp_s: float = 70.0) -> None:
        self.max_torque_nm = max_torque_nm
        self.max_force_n = max_force_n
        self.isp_s = isp_s

    def effectiveness_columns(self, state_ctx: dict) -> np.ndarray:
        # 5 channels: [Fx, Fy, Tx, Ty, Tz]
        B = np.zeros((6, 5), dtype=np.float64)
        B[0, 0] = self.max_force_n
        B[1, 1] = self.max_force_n
        B[3, 2] = self.max_torque_nm
        B[4, 3] = self.max_torque_nm
        B[5, 4] = self.max_torque_nm
        return B

    def apply(self, cmd: np.ndarray, state_ctx: dict, dt: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if state_ctx.get("m_rcs", 0.0) <= 0.0:
            return np.zeros(3), np.zeros(3), 0.0, 0.0

        u = np.clip(cmd, -1.0, 1.0)
        force = np.array([u[0] * self.max_force_n, u[1] * self.max_force_n, 0.0], dtype=np.float64)
        torque = np.array([u[2] * self.max_torque_nm, u[3] * self.max_torque_nm, u[4] * self.max_torque_nm], dtype=np.float64)

        equiv_thrust = np.linalg.norm(force) + np.linalg.norm(torque) / 2.0
        mdot_rcs = equiv_thrust / (self.isp_s * G0)
        return force, torque, 0.0, mdot_rcs
