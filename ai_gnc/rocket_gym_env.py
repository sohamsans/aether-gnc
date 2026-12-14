"""Gymnasium-compatible 6-DOF Rocket Landing RL Environment with 56-dim obs and multi-mode physics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from actuators.aero_grid_fins import AeroGridFinsActuator
from actuators.base_actuator import BaseActuator, ControlAllocator
from actuators.cold_gas_rcs import ColdGasRCSActuator
from actuators.differential_throttle import DifferentialThrottleActuator
from actuators.tvc_gimbal import TVCGimbalActuator
from ai_gnc.guidance_profiles import FeasibleEnvelopeSampler, build_vehicle_parts
from ai_gnc.obs_spec import (
    ACT_DIM,
    LANDING_MODES,
    OBS_DIM,
    action_to_wrench,
    build_observation,
    resolve_mode_id,
)
from core.dynamics_6dof import Dynamics6DOF, SimState6DOF, quat_to_rot_matrix
from core.environment_hazards import EnvConfig, EnvironmentHazards
from core.vehicle_assembler import AssembledVehicle, VehicleAssembler


def build_allocator_for_vehicle(vehicle: AssembledVehicle) -> ControlAllocator:
    """Construct 2-stage ControlAllocator matching vehicle.actuator_mask."""
    actuators: List[BaseActuator] = []
    mask = vehicle.actuator_mask
    if mask[0]:
        actuators.append(
            TVCGimbalActuator(
                max_thrust_n=vehicle.max_thrust_n,
                min_throttle=vehicle.min_throttle,
                isp_vac_s=vehicle.isp_vac_s,
                max_gimbal_deg=max(float(vehicle.gimbal_deg), 1.0),
                slew_rate_deg_s=float(vehicle.slew_rate_deg_s),
            )
        )
    if mask[2]:
        actuators.append(
            DifferentialThrottleActuator(
                max_thrust_n=vehicle.max_thrust_n,
                min_throttle=vehicle.min_throttle,
                isp_vac_s=vehicle.isp_vac_s,
                cluster_radius_m=max(float(vehicle.cluster_radius_m), 0.5),
            )
        )
    if mask[3]:
        actuators.append(AeroGridFinsActuator(fin_area_m2=max(float(vehicle.fin_area_m2), 0.5)))
    if mask[1]:
        actuators.append(ColdGasRCSActuator())
    return ControlAllocator(actuators)


class RocketLanding6DOFEnv:
    """6-DOF powered descent environment with canonical 56-dim observation and 6-dim action."""

    def __init__(
        self,
        body: str = "Moon",
        dt: float = 0.02,
        randomize: bool = False,
        mode: Optional[Union[int, str]] = None,
        part_ids: Optional[List[str]] = None,
        env_config: Optional[EnvConfig] = None,
        payload_mass_kg: float = 1000.0,
    ) -> None:
        self.assembler = VehicleAssembler()
        self.sampler = FeasibleEnvelopeSampler()
        self.default_body = body
        self.default_part_ids = list(part_ids) if part_ids is not None else build_vehicle_parts("engine_lmde_apollo")
        self.default_env_config = env_config if env_config is not None else EnvConfig(body=body)
        self.explicit_mode_id: Optional[int] = resolve_mode_id(mode) if mode is not None else None
        self.default_mode_id = self.explicit_mode_id if self.explicit_mode_id is not None else 0
        self.payload_mass_kg = float(payload_mass_kg)
        self.randomize = bool(randomize)
        self.dt = float(dt)

        self.vehicle = self.assembler.assemble(self.default_part_ids, payload_mass_kg=self.payload_mass_kg)
        self.env = EnvironmentHazards(body, config=self.default_env_config)
        self.dyn = Dynamics6DOF(self.vehicle, self.env)
        self.allocator = build_allocator_for_vehicle(self.vehicle)

        self.mode_id: int = self.default_mode_id
        self.allow_cutoff: bool = LANDING_MODES[self.mode_id] == "HOVERSLAM"
        self.state: Optional[SimState6DOF] = None
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.t: float = 0.0
        self.steps: int = 0
        self.prev_shaping: Optional[float] = None

    def _get_tvc_angles(self) -> Tuple[float, float]:
        for act in self.allocator.actuators:
            if hasattr(act, "delta_p") and hasattr(act, "delta_y"):
                return float(act.delta_p), float(act.delta_y)
        return 0.0, 0.0

    def reset(
        self,
        seed: Optional[int] = None,
        randomize: Optional[bool] = None,
        mode: Optional[Union[int, str]] = None,
        body: Optional[str] = None,
        vehicle_id: Optional[str] = None,
        env_config: Optional[EnvConfig] = None,
        init_state: Optional[SimState6DOF] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        rng = np.random.default_rng(seed)
        do_rand = self.randomize if randomize is None else bool(randomize)

        info: Dict[str, Any] = {}
        if do_rand and init_state is None:
            req_mode = mode if mode is not None else self.explicit_mode_id
            sampled_body, parts, env_cfg, sampled_state, sampled_mode_id, report = self.sampler.sample(
                rng,
                mode=req_mode,
                body=body,
                vehicle_id=vehicle_id,
            )
            self.vehicle = self.assembler.assemble(parts, payload_mass_kg=self.payload_mass_kg)
            self.env.reset(seed=seed, config=env_cfg)
            self.dyn = Dynamics6DOF(self.vehicle, self.env)
            self.allocator = build_allocator_for_vehicle(self.vehicle)
            self.allocator.reset()
            self.mode_id = sampled_mode_id
            self.state = sampled_state
            info["feasibility"] = report
        else:
            if vehicle_id is not None:
                parts = build_vehicle_parts(vehicle_id)
                self.vehicle = self.assembler.assemble(parts, payload_mass_kg=self.payload_mass_kg)
                self.allocator = build_allocator_for_vehicle(self.vehicle)
            elif list(self.vehicle.part_ids) != self.default_part_ids:
                self.vehicle = self.assembler.assemble(self.default_part_ids, payload_mass_kg=self.payload_mass_kg)
                self.allocator = build_allocator_for_vehicle(self.vehicle)

            if env_config is not None:
                cfg = env_config
            elif body is not None:
                cfg = EnvConfig(body=body)
            else:
                cfg = self.default_env_config

            self.env.reset(seed=seed, config=cfg)
            self.dyn = Dynamics6DOF(self.vehicle, self.env)
            self.allocator.reset()

            if mode is not None:
                self.mode_id = resolve_mode_id(mode)
            else:
                self.mode_id = self.default_mode_id

            if init_state is not None:
                self.state = init_state
            else:
                rx = float(rng.uniform(-40.0, 40.0))
                ry = float(rng.uniform(-40.0, 40.0))
                z_terr0 = float(self.env.terrain_elevation(rx, ry))
                self.state = SimState6DOF(
                    r=np.array([rx, ry, z_terr0 + float(rng.uniform(300.0, 500.0))], dtype=np.float64),
                    v=np.array([float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-35.0, -15.0))], dtype=np.float64),
                    q=np.array([0.02, -0.02, 0.0, 0.9996], dtype=np.float64),
                    omega=np.zeros(3, dtype=np.float64),
                    m_prop=self.vehicle.propellant_capacity_kg,
                    m_rcs=self.vehicle.rcs_capacity_kg,
                )

        self.allow_cutoff = LANDING_MODES[self.mode_id] == "HOVERSLAM"
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.t = 0.0
        self.steps = 0
        self.prev_shaping = None

        z_terr = float(self.env.terrain_elevation(float(self.state.r[0]), float(self.state.r[1])))
        info.update(
            {
                "mode": LANDING_MODES[self.mode_id],
                "mode_id": self.mode_id,
                "body": self.env.body_name,
                "altitude_m": float(self.state.r[2]),
                "agl_m": float(self.state.r[2] - z_terr),
            }
        )
        return self._get_obs(), info

    def _get_obs(
        self,
        rot_cache: Optional[np.ndarray] = None,
        z_terr_cache: Optional[float] = None,
        mass_props_cache: Optional[Tuple[float, float, np.ndarray]] = None,
    ) -> np.ndarray:
        assert self.state is not None
        delta_p, delta_y = self._get_tvc_angles()
        air_vel_body, air_speed, rho, q_dyn = self.dyn.air_relative_state(self.state, t=self.t)
        wind = self.env.wind_velocity(self.state.r, t=self.t)
        ctx: Dict[str, Any] = {
            "t": self.t,
            "wind_inert": wind,
            "air_vel_body": air_vel_body,
            "air_speed_m_s": air_speed,
            "rho": rho,
            "q_dyn": q_dyn,
            "delta_p": delta_p,
            "delta_y": delta_y,
        }
        if rot_cache is not None:
            ctx["rot"] = rot_cache
        if z_terr_cache is not None:
            ctx["z_terr"] = z_terr_cache
        if mass_props_cache is not None:
            ctx["mass_props"] = mass_props_cache
        obs = build_observation(
            self.state,
            self.vehicle,
            self.env,
            ctx=ctx,
            prev_action=self.prev_action,
            mode_id=self.mode_id,
        )
        assert obs.shape == (OBS_DIM,)
        return obs

    @staticmethod
    def _vz_ref(agl_m: float) -> float:
        if agl_m < 15.0:
            return -float(np.clip(0.14 * agl_m + 0.45, 0.45, 2.55))
        return -float(np.clip(1.8 * math.sqrt(max(agl_m, 1.0)), 2.5, 45.0))

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.state is not None
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        z_terr_pre = float(self.env.terrain_elevation(float(self.state.r[0]), float(self.state.r[1])))
        agl_pre = max(0.0, float(self.state.r[2]) - z_terr_pre)

        prop_a = float(np.clip(self.state.m_prop / max(self.vehicle.propellant_capacity_kg, 1e-6), 0.0, 1.0))
        rcs_a = float(np.clip(self.state.m_rcs / max(self.vehicle.rcs_capacity_kg, 1e-6), 0.0, 1.0))
        _, z_cg, inertia = self.vehicle.mass_properties(prop_a, rcs_a)

        desired_wrench = action_to_wrench(
            a,
            self.vehicle,
            inertia=inertia,
            agl_m=agl_pre,
            allow_cutoff=self.allow_cutoff,
        )

        # Advance stochastic OU wind ONCE per outer simulation step dt
        self.env.step_wind(self.dt)
        air_vel_body, air_speed, rho, q_dyn = self.dyn.air_relative_state(self.state, t=self.t)

        ctx = {
            "cmd_thrust_n": float(desired_wrench[2]),
            "air_vel_body": air_vel_body,
            "air_speed_m_s": air_speed,
            "q_dyn": q_dyn,
            "rho": rho,
            "z_cg_m": z_cg,
            "nozzle_z_m": float(self.vehicle.nozzle_z_m),
            "total_height_m": float(self.vehicle.total_height_m),
            "m_prop": float(self.state.m_prop),
            "m_rcs": float(self.state.m_rcs),
            "allow_cutoff": self.allow_cutoff,
        }
        _, _, dm_m, dm_r, diag = self.allocator.allocate_and_apply(desired_wrench, ctx, self.dt)

        self.state = self.dyn.step(
            self.state,
            diag["f_main"],
            diag["tau_main"],
            dm_m,
            dm_r,
            dt=self.dt,
            t=self.t,
            aux_force_body=diag["f_aux"],
            aux_torque_body=diag["tau_aux"],
        )
        self.t += self.dt
        self.steps += 1

        z_terr_next = float(self.env.terrain_elevation(float(self.state.r[0]), float(self.state.r[1])))
        agl_next = float(self.state.r[2]) - z_terr_next
        rot_next = quat_to_rot_matrix(self.state.q)
        tilt_rad = math.acos(float(np.clip(rot_next[2, 2], -1.0, 1.0)))
        tilt_deg = math.degrees(tilt_rad)
        miss_m = float(np.linalg.norm(self.state.r[0:2]))
        vz_abs = abs(float(self.state.v[2]))
        vxy_norm = float(np.linalg.norm(self.state.v[0:2]))
        omega_norm = float(np.linalg.norm(self.state.omega))

        touchdown = bool(agl_next <= 0.1)
        flipped = bool(tilt_rad > math.radians(85.0) and agl_next > 1.0)
        diverged = bool(agl_next > 2500.0 or miss_m > 2000.0)
        terminated = bool(touchdown or flipped or diverged)
        truncated = bool((not terminated) and (self.steps >= 2500))

        safe = bool(
            touchdown
            and (miss_m < 5.0)
            and (vz_abs < 2.0)
            and (vxy_norm < 1.5)
            and (tilt_deg < 8.0)
            and (omega_norm < 0.25)
        )

        # Anti-reward-hacking potential shaping + smoothness/time penalty
        vz_err = abs(float(self.state.v[2]) - self._vz_ref(max(0.0, agl_next)))
        shaping = (
            -40.0 * (miss_m / 100.0)
            - 30.0 * (max(0.0, agl_next) / 200.0)
            - 30.0 * (vxy_norm / 20.0)
            - 25.0 * (vz_err / 15.0)
            - 40.0 * (1.0 - float(rot_next[2, 2]))
            - 15.0 * omega_norm
        )
        reward = (shaping - self.prev_shaping) if self.prev_shaping is not None else 0.0
        self.prev_shaping = shaping

        thr_norm = float(desired_wrench[2]) / max(float(self.vehicle.max_thrust_n), 1.0)
        act_jerk = float(np.linalg.norm(a - self.prev_action))
        reward -= 0.05 * thr_norm + 0.02 * act_jerk + 0.04

        if terminated:
            if safe:
                reward = 200.0 + 50.0 * max(0.0, 1.0 - miss_m / 5.0)
            else:
                reward = -200.0
        elif truncated:
            reward -= 50.0

        self.prev_action = a.astype(np.float32)

        info: Dict[str, Any] = {
            "altitude_m": float(self.state.r[2]),
            "agl_m": agl_next,
            "terrain_elevation_m": z_terr_next,
            "miss_m": miss_m,
            "vz_m_s": float(self.state.v[2]),
            "vxy_m_s": vxy_norm,
            "tilt_deg": tilt_deg,
            "omega_rad_s": omega_norm,
            "safe_landing": safe,
            "touchdown": touchdown,
            "flipped": flipped,
            "diverged": diverged,
            "mode": LANDING_MODES[self.mode_id],
            "body": self.env.body_name,
            "t_s": self.t,
        }
        return self._get_obs(rot_cache=rot_next, z_terr_cache=z_terr_next), float(reward), terminated, truncated, info
