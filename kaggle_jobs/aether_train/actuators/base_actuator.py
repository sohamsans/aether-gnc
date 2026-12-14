"""Abstract actuator base and Moore-Penrose pseudoinverse ControlAllocator (B+)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
import numpy as np


class BaseActuator(ABC):
    """Base interface for all swappable 6-DOF actuator modules."""

    name: str = "base"
    is_main_engine: bool = False
    allocation_stage: int = 1

    def reset(self) -> None:
        """Reset any internal actuator state (e.g., gimbal angles)."""
        return None

    @abstractmethod
    def effectiveness_columns(self, state_ctx: dict) -> np.ndarray:
        """Return (6, k) effectiveness matrix columns mapping actuator commands to [Fx,Fy,Fz,Tx,Ty,Tz]."""

    @abstractmethod
    def apply(self, cmd: np.ndarray, state_ctx: dict, dt: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Apply actuator command with physical limits. Returns (force_body, torque_body, mdot_main, mdot_rcs)."""


class ControlAllocator:
    """2-stage thrust-aware allocator routing 6-DOF wrench commands to active actuator plugins."""

    def __init__(self, actuators: List[BaseActuator]) -> None:
        self.actuators = actuators

    def reset(self) -> None:
        for act in self.actuators:
            act.reset()

    def allocate_and_apply(
        self, desired_wrench: np.ndarray, state_ctx: dict, dt: float
    ) -> Tuple[np.ndarray, np.ndarray, float, float, Dict[str, np.ndarray]]:
        w = np.asarray(desired_wrench, dtype=np.float64)
        alloc_ctx = dict(state_ctx)
        alloc_ctx.setdefault("cmd_thrust_n", max(0.0, float(w[2])))

        rcs_active = (
            any(getattr(act, "allocation_stage", 1) == 2 for act in self.actuators)
            and float(alloc_ctx.get("m_rcs", 0.0)) > 0.0
        )
        stage1_rows = [2, 3, 4] if rcs_active else [2, 3, 4, 5]

        stage1_acts = [act for act in self.actuators if getattr(act, "allocation_stage", 1) == 1]
        stage2_acts = [act for act in self.actuators if getattr(act, "allocation_stage", 1) == 2]

        f_main = np.zeros(3, dtype=np.float64)
        tau_main = np.zeros(3, dtype=np.float64)
        f_aux = np.zeros(3, dtype=np.float64)
        tau_aux = np.zeros(3, dtype=np.float64)
        f_prim = np.zeros(3, dtype=np.float64)
        tau_prim = np.zeros(3, dtype=np.float64)
        total_mdot_main = 0.0
        total_mdot_rcs = 0.0
        telemetry: Dict[str, np.ndarray] = {}

        # Stage 1: Primary thrust & pitch/yaw (plus aero roll when RCS is absent/empty)
        cols_1 = []
        slices_1 = []
        idx_1 = 0
        for act in stage1_acts:
            c = act.effectiveness_columns(alloc_ctx)
            k = c.shape[1]
            if k > 0:
                cols_1.append(c)
                slices_1.append((act, idx_1, idx_1 + k))
                idx_1 += k

        if cols_1:
            B_1 = np.hstack(cols_1)
            B_1_sub = B_1[stage1_rows, :]
            u_1 = np.linalg.pinv(B_1_sub, rcond=1e-10) @ w[stage1_rows]
            for act, s0, s1 in slices_1:
                u_sub = u_1[s0:s1]
                f_b, tau_b, dm_m, dm_r = act.apply(u_sub, alloc_ctx, dt)
                f_prim += f_b
                tau_prim += tau_b
                total_mdot_main += dm_m
                total_mdot_rcs += dm_r
                if getattr(act, "is_main_engine", False):
                    f_main += f_b
                    tau_main += tau_b
                else:
                    f_aux += f_b
                    tau_aux += tau_b
                telemetry[act.name] = u_sub

        # Stage 2: Cold-Gas RCS for roll Tz, coast attitude, residual saturation, & lateral trim
        tau_rem = w[3:6] - tau_prim
        w_2 = np.array([w[0], w[1], 0.0, tau_rem[0], tau_rem[1], tau_rem[2]], dtype=np.float64)

        cols_2 = []
        slices_2 = []
        idx_2 = 0
        for act in stage2_acts:
            c = act.effectiveness_columns(alloc_ctx)
            k = c.shape[1]
            if k > 0:
                cols_2.append(c)
                slices_2.append((act, idx_2, idx_2 + k))
                idx_2 += k

        if cols_2:
            B_2 = np.hstack(cols_2)
            u_2 = np.linalg.pinv(B_2, rcond=1e-8) @ w_2
            for act, s0, s1 in slices_2:
                u_sub = u_2[s0:s1]
                f_b, tau_b, dm_m, dm_r = act.apply(u_sub, alloc_ctx, dt)
                total_mdot_main += dm_m
                total_mdot_rcs += dm_r
                if getattr(act, "is_main_engine", False):
                    f_main += f_b
                    tau_main += tau_b
                else:
                    f_aux += f_b
                    tau_aux += tau_b
                telemetry[act.name] = u_sub

        total_f = f_main + f_aux
        total_tau = tau_main + tau_aux
        telemetry["f_main"] = f_main
        telemetry["tau_main"] = tau_main
        telemetry["f_aux"] = f_aux
        telemetry["tau_aux"] = tau_aux
        telemetry["f_prim"] = f_prim
        telemetry["tau_prim"] = tau_prim
        telemetry["tau_rem"] = tau_rem
        return total_f, total_tau, total_mdot_main, total_mdot_rcs, telemetry
