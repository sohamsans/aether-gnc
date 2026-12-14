"""Module 4: Deployable Aerodynamic Grid Fins (active in atmospheres, zero in vacuum)."""

from __future__ import annotations

from typing import Tuple
import numpy as np

from actuators.base_actuator import BaseActuator


class AeroGridFinsActuator(BaseActuator):
    name = "aero_grid_fins"
    is_main_engine = False
    allocation_stage = 1

    def __init__(self, fin_area_m2: float = 1.4, max_deflection_deg: float = 20.0) -> None:
        self.fin_area_m2 = fin_area_m2
        self.max_deflection_rad = np.deg2rad(max_deflection_deg)

    def _dynamic_pressure(self, state_ctx: dict) -> float:
        if "rho" in state_ctx or "rho_atm" in state_ctx:
            rho = float(state_ctx.get("rho", state_ctx.get("rho_atm", 0.0)))
            speed = float(state_ctx.get("air_speed_m_s", state_ctx.get("speed_m_s", 0.0)))
            return 0.5 * rho * speed * speed
        return float(state_ctx.get("q_dyn", 0.0))

    def effectiveness_columns(self, state_ctx: dict) -> np.ndarray:
        q = self._dynamic_pressure(state_ctx)
        if q <= 1e-3:
            return np.zeros((6, 3), dtype=np.float64)
        lever = max(1.0, float(state_ctx.get("total_height_m", 10.0)) - float(state_ctx.get("z_cg_m", 4.0)))
        gain = q * self.fin_area_m2 * 1.8
        B = np.zeros((6, 3), dtype=np.float64)
        B[3, 0] = lever * gain
        B[4, 1] = lever * gain
        B[5, 2] = 0.5 * gain
        return B

    def apply(self, cmd: np.ndarray, state_ctx: dict, dt: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        q = self._dynamic_pressure(state_ctx)
        if q <= 1e-3:
            return np.zeros(3), np.zeros(3), 0.0, 0.0

        defl = np.clip(cmd, -self.max_deflection_rad, self.max_deflection_rad)
        lever = max(1.0, float(state_ctx.get("total_height_m", 10.0)) - float(state_ctx.get("z_cg_m", 4.0)))
        gain = q * self.fin_area_m2 * 1.8
        torque = np.array([lever * gain * defl[0], lever * gain * defl[1], 0.5 * gain * defl[2]], dtype=np.float64)
        return np.zeros(3), torque, 0.0, 0.0
