"""Quaternion 6-DOF rigid-body rocket dynamics with variable mass and shifting CG."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np

from core.environment_hazards import EnvironmentHazards
from core.vehicle_assembler import AssembledVehicle

G0 = 9.80665


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """Convert [qx, qy, qz, qw] to 3x3 body-to-inertial rotation matrix."""
    qx, qy, qz, qw = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def quat_derivative(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Compute dq/dt = 0.5 * q (*) [wx, wy, wz, 0] for [qx, qy, qz, qw]."""
    qx, qy, qz, qw = q
    wx, wy, wz = omega
    return 0.5 * np.array(
        [
            qw * wx + qy * wz - qz * wy,
            qw * wy - qx * wz + qz * wx,
            qw * wz + qx * wy - qy * wx,
            -qx * wx - qy * wy - qz * wz,
        ],
        dtype=np.float64,
    )


@dataclass
class SimState6DOF:
    r: np.ndarray          # Inertial position [x, y, z] (m)
    v: np.ndarray          # Inertial velocity [vx, vy, vz] (m/s)
    q: np.ndarray          # Attitude quaternion [qx, qy, qz, qw]
    omega: np.ndarray      # Body angular rate [wx, wy, wz] (rad/s)
    m_prop: float          # Remaining main propellant (kg)
    m_rcs: float           # Remaining RCS propellant (kg)


class Dynamics6DOF:
    """RK4 6-DOF integrator with exact Tsiolkovsky mass depletion."""

    def __init__(self, vehicle: AssembledVehicle, env: EnvironmentHazards) -> None:
        self.vehicle = vehicle
        self.env = env

    def air_relative_state(
        self,
        state: SimState6DOF,
        t: float = 0.0,
        gust_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Return (air_vel_body, air_speed_m_s, rho, q_dyn) consistently with _derivatives."""
        rot = quat_to_rot_matrix(state.q)
        rho = float(self.env.atmospheric_density(state.r[2]))
        wind = self.env.wind_velocity(state.r, t=t, gust_scale=gust_scale)
        v_rel_inert = state.v - wind
        air_vel_body = rot.T @ v_rel_inert
        air_speed = float(np.linalg.norm(v_rel_inert))
        q_dyn = 0.5 * rho * air_speed * air_speed
        return air_vel_body, air_speed, rho, q_dyn

    def _derivatives(
        self,
        state: SimState6DOF,
        force_body: np.ndarray,
        torque_body: np.ndarray,
        mdot_main: float,
        mdot_rcs: float,
        t: float,
        gust_scale: Optional[float],
        aux_force_body: Optional[np.ndarray],
        aux_torque_body: Optional[np.ndarray],
        main_frac: Optional[float] = None,
        rcs_frac: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        prop_alpha = state.m_prop / max(self.vehicle.propellant_capacity_kg, 1e-6)
        rcs_alpha = state.m_rcs / max(self.vehicle.rcs_capacity_kg, 1e-6)
        mass, z_cg, inertia = self.vehicle.mass_properties(prop_alpha, rcs_alpha)

        rot = quat_to_rot_matrix(state.q)

        f_main = np.asarray(force_body, dtype=np.float64)
        tau_main = np.asarray(torque_body, dtype=np.float64)
        frac_m = (0.0 if state.m_prop <= 0.0 else 1.0) if main_frac is None else float(main_frac)
        if frac_m <= 0.0:
            f_main_eff = np.zeros(3, dtype=np.float64)
            tau_main_eff = np.zeros(3, dtype=np.float64)
            dm_prop = 0.0
        else:
            # Nozzle back-pressure thrust correction in atmosphere: T_eff = max(0, T_vac - p_a * A_e)
            p_atm = float(self.env.pressure_pa(state.r[2]))
            t_raw = float(np.linalg.norm(f_main))
            if t_raw > 1e-9:
                a_e = float(getattr(self.vehicle, "nozzle_exit_area_m2", 0.0))
                t_eff = max(0.0, t_raw - p_atm * a_e)
                scale = (t_eff / t_raw) * frac_m
                f_main_eff = f_main * scale
                tau_main_eff = tau_main * scale
            else:
                f_main_eff = np.zeros(3, dtype=np.float64)
                tau_main_eff = np.zeros(3, dtype=np.float64)
            dm_prop = -abs(float(mdot_main)) * frac_m

        f_aux = np.zeros(3, dtype=np.float64) if aux_force_body is None else np.asarray(aux_force_body, dtype=np.float64).copy()
        tau_aux = np.zeros(3, dtype=np.float64) if aux_torque_body is None else np.asarray(aux_torque_body, dtype=np.float64).copy()
        frac_r = (0.0 if state.m_rcs <= 0.0 else 1.0) if rcs_frac is None else float(rcs_frac)
        if abs(float(mdot_rcs)) > 0.0:
            f_aux *= frac_r
            tau_aux *= frac_r
            dm_rcs = -abs(float(mdot_rcs)) * frac_r
        else:
            dm_rcs = 0.0

        f_inertial = rot @ (f_main_eff + f_aux) + mass * self.env.gravity_vec(state.r[2])
        tau_total = tau_main_eff + tau_aux

        # Mach/AoA-dependent aerodynamic drag + normal force + restoring moment (z_cp_descent_m - z_cg lever arm)
        rho = float(self.env.atmospheric_density(state.r[2]))
        if rho > 0.0:
            v_rel = state.v - self.env.wind_velocity(state.r, t=t, gust_scale=gust_scale)
            speed = float(np.linalg.norm(v_rel))
            if speed > 1e-9:
                v_rel_body = rot.T @ v_rel
                a_sound = max(float(self.env.speed_of_sound(state.r[2])), 50.0)
                mach = speed / a_sound
                cd_base = float(getattr(self.vehicle, "cd_base", 0.45))
                cd_scale = float(getattr(self.env.config, "cd_scale", 1.0))
                cd = (cd_base + 0.35 * math.exp(-((mach - 1.05) ** 2) / 0.08)) * cd_scale
                a_ref = float(getattr(self.vehicle, "frontal_area_m2", 3.8))
                c_n = 1.6
                f_aero_body = -0.5 * rho * speed * a_ref * np.array(
                    [c_n * v_rel_body[0], c_n * v_rel_body[1], cd * v_rel_body[2]],
                    dtype=np.float64,
                )
                f_inertial += rot @ f_aero_body

                z_cp = float(getattr(self.vehicle, "z_cp_descent_m", 0.58 * self.vehicle.total_height_m))
                cp_lever = np.array([0.0, 0.0, z_cp - z_cg], dtype=np.float64)
                tau_total += np.cross(cp_lever, f_aero_body)

        dr = state.v
        dv = f_inertial / max(mass, 1.0)
        dq = quat_derivative(state.q, state.omega)
        domega = np.linalg.solve(inertia, tau_total - np.cross(state.omega, inertia @ state.omega))

        return dr, dv, dq, domega, dm_prop, dm_rcs

    def step(
        self,
        state: SimState6DOF,
        force_body: np.ndarray,
        torque_body: np.ndarray,
        mdot_main: float,
        mdot_rcs: float,
        dt: float = 0.02,
        t: float = 0.0,
        gust_scale: Optional[float] = None,
        aux_force_body: Optional[np.ndarray] = None,
        aux_torque_body: Optional[np.ndarray] = None,
    ) -> SimState6DOF:
        abs_mdot_main = abs(float(mdot_main))
        if state.m_prop <= 0.0:
            main_frac = 0.0
        elif abs_mdot_main > 0.0 and dt > 0.0:
            main_frac = min(1.0, state.m_prop / (abs_mdot_main * dt))
        else:
            main_frac = 1.0

        abs_mdot_rcs = abs(float(mdot_rcs))
        if state.m_rcs <= 0.0:
            rcs_frac = 0.0
        elif abs_mdot_rcs > 0.0 and dt > 0.0:
            rcs_frac = min(1.0, state.m_rcs / (abs_mdot_rcs * dt))
        else:
            rcs_frac = 1.0

        k1 = self._derivatives(
            state, force_body, torque_body, mdot_main, mdot_rcs, t, gust_scale,
            aux_force_body, aux_torque_body, main_frac=main_frac, rcs_frac=rcs_frac,
        )

        s2 = SimState6DOF(
            r=state.r + 0.5 * dt * k1[0],
            v=state.v + 0.5 * dt * k1[1],
            q=quat_normalize(state.q + 0.5 * dt * k1[2]),
            omega=state.omega + 0.5 * dt * k1[3],
            m_prop=max(0.0, state.m_prop + 0.5 * dt * k1[4]),
            m_rcs=max(0.0, state.m_rcs + 0.5 * dt * k1[5]),
        )
        k2 = self._derivatives(
            s2, force_body, torque_body, mdot_main, mdot_rcs, t + 0.5 * dt, gust_scale,
            aux_force_body, aux_torque_body, main_frac=main_frac, rcs_frac=rcs_frac,
        )

        s3 = SimState6DOF(
            r=state.r + 0.5 * dt * k2[0],
            v=state.v + 0.5 * dt * k2[1],
            q=quat_normalize(state.q + 0.5 * dt * k2[2]),
            omega=state.omega + 0.5 * dt * k2[3],
            m_prop=max(0.0, state.m_prop + 0.5 * dt * k2[4]),
            m_rcs=max(0.0, state.m_rcs + 0.5 * dt * k2[5]),
        )
        k3 = self._derivatives(
            s3, force_body, torque_body, mdot_main, mdot_rcs, t + 0.5 * dt, gust_scale,
            aux_force_body, aux_torque_body, main_frac=main_frac, rcs_frac=rcs_frac,
        )

        s4 = SimState6DOF(
            r=state.r + dt * k3[0],
            v=state.v + dt * k3[1],
            q=quat_normalize(state.q + dt * k3[2]),
            omega=state.omega + dt * k3[3],
            m_prop=max(0.0, state.m_prop + dt * k3[4]),
            m_rcs=max(0.0, state.m_rcs + dt * k3[5]),
        )
        k4 = self._derivatives(
            s4, force_body, torque_body, mdot_main, mdot_rcs, t + dt, gust_scale,
            aux_force_body, aux_torque_body, main_frac=main_frac, rcs_frac=rcs_frac,
        )

        if state.m_prop <= 0.0 or (abs_mdot_main > 0.0 and dt > 0.0 and state.m_prop <= abs_mdot_main * dt):
            m_prop_next = 0.0
        else:
            m_prop_next = max(0.0, state.m_prop + (dt / 6.0) * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]))

        if state.m_rcs <= 0.0 or (abs_mdot_rcs > 0.0 and dt > 0.0 and state.m_rcs <= abs_mdot_rcs * dt):
            m_rcs_next = 0.0
        else:
            m_rcs_next = max(0.0, state.m_rcs + (dt / 6.0) * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5]))

        return SimState6DOF(
            r=state.r + (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            v=state.v + (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            q=quat_normalize(state.q + (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])),
            omega=state.omega + (dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
            m_prop=m_prop_next,
            m_rcs=m_rcs_next,
        )

    def stage_separation(self, state: SimState6DOF, jettison_mass_kg: float) -> SimState6DOF:
        """Jettison spent booster/fairing mass during multi-stage ascent or RTLS."""
        self.vehicle.dry_mass_kg = max(100.0, self.vehicle.dry_mass_kg - jettison_mass_kg)
        return state
