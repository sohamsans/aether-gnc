"""Calibrated landing profile modes, analytical mission feasibility, and feasible envelope sampling."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from ai_gnc.obs_spec import LANDING_MODES, resolve_mode_id
from core.dynamics_6dof import G0, SimState6DOF, quat_normalize, quat_to_rot_matrix
from core.environment_hazards import EnvConfig, EnvironmentHazards
from core.vehicle_assembler import AssembledVehicle, VehicleAssembler

ALL_BODIES: Tuple[str, ...] = ("Moon", "Mars", "Earth", "Europa", "Titan")
ATMOSPHERIC_BODIES: Tuple[str, ...] = ("Earth", "Mars", "Titan")
ALL_ENGINES: Tuple[str, ...] = (
    "engine_lmde_apollo",
    "engine_rl10c",
    "engine_cluster_quad",
    "engine_merlin_1d",
    "engine_methalox_tvc",
)


def build_vehicle_parts(
    engine_id: str,
    tank_id: str = "tank_cryo_med",
    with_grid_fins: bool = False,
) -> List[str]:
    """Build a canonical valid part stack for any catalog engine."""
    parts = ["nosecone_aero", "payload_bay_std", tank_id]
    if with_grid_fins:
        parts.append("grid_fin_ti")
    parts.append("rcs_pod_n2")
    if engine_id != "engine_cluster_quad":
        parts.append("tvc_actuator_2axis")
    parts.extend([engine_id, "landing_legs_quad"])
    return parts


def is_mission_feasible(
    vehicle: AssembledVehicle,
    env_config: EnvConfig,
    init_state: SimState6DOF,
    mode_id: Union[int, str],
) -> Tuple[bool, Dict[str, Any]]:
    """Verify the 4 analytical physical feasibility inequality groups for a landing mission."""
    m_id = resolve_mode_id(mode_id)
    mode_name = LANDING_MODES[m_id]
    env = EnvironmentHazards(config=env_config)

    g_eff = float(-env.gravity_vec(0.0)[2])
    p0 = float(env.pressure_pa(0.0))
    rho0 = float(env.atmospheric_density(0.0))

    prop_a = float(np.clip(init_state.m_prop / max(vehicle.propellant_capacity_kg, 1e-6), 0.0, 1.0))
    rcs_a = float(np.clip(init_state.m_rcs / max(vehicle.rcs_capacity_kg, 1e-6), 0.0, 1.0))
    m0, _, inertia0 = vehicle.mass_properties(prop_a, rcs_a)
    m_dry = max(1.0, m0 - max(0.0, float(init_state.m_prop)))

    a_e = float(getattr(vehicle, "nozzle_exit_area_m2", 0.0))
    t_eff0 = max(0.0, float(vehicle.max_thrust_n) - p0 * a_e)
    twr_eff = t_eff0 / max(m0 * max(g_eff, 1e-6), 1e-6)
    twr_min_eff = float(vehicle.min_throttle) * twr_eff

    reasons: List[str] = []

    # 1. TWR feasibility
    twr_req = 1.50 if mode_name == "HOVERSLAM" else 1.25
    if twr_eff < twr_req:
        reasons.append(f"twr_eff={twr_eff:.3f} < {twr_req:.2f}")

    # 2. Mode-specific throttle & 50 Hz velocity-quantum bounds
    a_min_eff = max(0.0, float(vehicle.min_throttle) * t_eff0 / max(m0, 1.0) - g_eff)
    dv_50hz = a_min_eff * 0.02
    if mode_name in ("POWERED_PRECISION", "GLIDESLOPE_AERO", "DIVERT_PRECISION"):
        if twr_min_eff > 0.85:
            reasons.append(f"twr_min_eff={twr_min_eff:.3f} > 0.85 (cannot flare/hover)")
    if mode_name == "GLIDESLOPE_AERO":
        if not env.has_atmosphere or rho0 < 0.01:
            reasons.append(f"insufficient_atmosphere (has_atmo={env.has_atmosphere}, rho0={rho0:.4f})")
    if mode_name == "HOVERSLAM":
        if dv_50hz > 0.65:
            reasons.append(f"hoverslam_50hz_dv={dv_50hz:.3f} m/s > 0.65")

    # 3. Stopping altitude & lateral reachability
    a_net_up = (t_eff0 / max(m0, 1.0)) * math.cos(math.radians(25.0)) - g_eff
    if a_net_up <= 0.25 * g_eff:
        reasons.append(f"a_net_up={a_net_up:.3f} <= 0.25*g_eff ({0.25 * g_eff:.3f})")

    z_terr0 = float(env.terrain_elevation(float(init_state.r[0]), float(init_state.r[1])))
    agl0 = float(init_state.r[2]) - z_terr0
    vz0 = float(init_state.v[2])
    stop_dist0 = (max(0.0, -vz0) ** 2) / max(2.0 * max(a_net_up, 1e-3), 1e-6)
    agl_req = (1.15 * stop_dist0 + 25.0) if mode_name == "HOVERSLAM" else (1.35 * stop_dist0 + 40.0)
    if agl0 < agl_req:
        reasons.append(f"agl0={agl0:.2f} < agl_req={agl_req:.2f}")

    disc = max(0.0, vz0 * vz0 + 2.0 * max(g_eff, 1e-6) * max(agl0, 0.0))
    t_fall = max(0.5, (vz0 + math.sqrt(disc)) / max(g_eff, 1e-6))
    lat_miss_ballistic = float(np.linalg.norm(init_state.r[0:2] + init_state.v[0:2] * t_fall))
    lat_reach_max = 0.65 * 0.5 * (g_eff * math.tan(math.radians(25.0))) * (t_fall ** 2)
    if mode_name == "HOVERSLAM":
        a_tot_min = float(vehicle.min_throttle) * t_eff0 / max(m0, 1.0)
        a_z_tot_min = a_tot_min * math.cos(math.radians(22.0))
        v_ig_gnd = math.sqrt(vz0 * vz0 + 2.0 * max(g_eff, 1e-6) * max(agl0, 0.0))
        if a_z_tot_min > 1.05 * g_eff:
            h_ig_max = min(max(agl0, 0.0), 0.5 * (v_ig_gnd ** 2) / a_z_tot_min)
            vz_ig = math.sqrt(vz0 * vz0 + 2.0 * max(g_eff, 1e-6) * max(0.0, agl0 - h_ig_max))
            t_burn_max = min(t_fall, vz_ig / max(a_z_tot_min - g_eff, 0.5))
            t_coast = max(0.0, (vz_ig + vz0) / max(g_eff, 1e-6))
        else:
            t_burn_max = t_fall
            t_coast = 0.0
        t_slew = 1.2 if bool(vehicle.actuator_mask[0]) else 1.5
        t_lat_eff = max(0.0, t_burn_max - t_slew)
        a_lat_burn = max(a_tot_min, g_eff) * math.sin(math.radians(22.0))
        lat_miss_ballistic = float(
            np.linalg.norm(init_state.r[0:2] + init_state.v[0:2] * (t_coast + 0.5 * t_burn_max))
        )
        lat_reach_hs = 0.85 * 0.25 * a_lat_burn * (t_lat_eff ** 2)
        lat_reach_max = min(lat_reach_max, lat_reach_hs)
    if lat_miss_ballistic > lat_reach_max:
        reasons.append(f"lat_miss={lat_miss_ballistic:.2f} > lat_reach={lat_reach_max:.2f}")

    # 4. Propellant dv & coast RCS impulse
    isp_eff = float(vehicle.isp_vac_s) * (t_eff0 / max(float(vehicle.max_thrust_n), 1e-6))
    dv_avail = isp_eff * G0 * math.log(max(m0, m_dry) / m_dry)
    wind_mag = float(np.linalg.norm(env_config.wind_base_vec))
    dv_req = 1.25 * (float(np.linalg.norm(init_state.v)) + g_eff * t_fall + 1.5 * wind_mag)
    if dv_avail < dv_req:
        reasons.append(f"dv_avail={dv_avail:.1f} < dv_req={dv_req:.1f}")

    rot0 = quat_to_rot_matrix(init_state.q)
    tilt0 = math.acos(float(np.clip(rot0[2, 2], -1.0, 1.0)))
    i_max = max(float(inertia0[0, 0]), float(inertia0[1, 1]), 1.0)
    if mode_name == "HOVERSLAM" or int(vehicle.actuator_mask[0]) == 0:
        t_coast = max(1.0, (agl0 - stop_dist0) / max(-vz0, 10.0)) if mode_name == "HOVERSLAM" else max(1.0, t_fall)
        rcs_theta = 0.5 * (4500.0 / i_max) * (t_coast ** 2)
        if not bool(vehicle.actuator_mask[1]) or init_state.m_rcs <= 0.0 or rcs_theta < 2.0 * max(tilt0, 0.25):
            reasons.append(f"coast_rcs_insufficient (theta={rcs_theta:.3f}, req={2.0 * max(tilt0, 0.25):.3f})")

    # 5. Aerodynamic torque controllability against steady crosswind (primary actuators must hold wind without exhausting RCS)
    if env.has_atmosphere and rho0 > 0.05 and wind_mag > 0.5:
        _, z_cg0, _ = vehicle.mass_properties(prop_a, rcs_a)
        aero_lever = abs(float(getattr(vehicle, "z_cp_descent_m", z_cg0)) - z_cg0)
        a_ref = float(getattr(vehicle, "frontal_area_m2", 4.5))
        v_char = math.hypot(max(abs(vz0), 22.0), wind_mag)
        tau_aero_wind = aero_lever * 0.5 * rho0 * v_char * a_ref * 1.6 * wind_mag
        tau_prim_max = 0.0
        if bool(vehicle.actuator_mask[0]):
            tvc_lever = max(0.5, float(getattr(vehicle, "tvc_lever_arm_m", z_cg0 - vehicle.nozzle_z_m)))
            tau_prim_max += 0.85 * t_eff0 * tvc_lever * math.sin(math.radians(float(vehicle.gimbal_deg)))
        if bool(vehicle.actuator_mask[2]):
            tau_prim_max += 0.25 * 0.85 * t_eff0 * float(vehicle.cluster_radius_m) * max(0.0, 1.0 - float(vehicle.min_throttle))
        if bool(vehicle.actuator_mask[3]):
            fin_lever = max(1.0, float(vehicle.total_height_m) - z_cg0)
            tau_prim_max += fin_lever * 0.5 * rho0 * (v_char ** 2) * float(vehicle.fin_area_m2) * 1.8 * math.radians(20.0)
        if tau_prim_max < 1.25 * tau_aero_wind:
            reasons.append(f"aero_wind_torque_exceeds_authority ({tau_aero_wind:.0f} > {tau_prim_max / 1.25:.0f} Nm)")

    feasible = len(reasons) == 0
    report: Dict[str, Any] = {
        "feasible": feasible,
        "mode": mode_name,
        "mode_id": m_id,
        "body": env_config.body,
        "reasons": reasons,
        "g_eff": g_eff,
        "p0_pa": p0,
        "rho0_kg_m3": rho0,
        "m0_kg": m0,
        "t_eff0_n": t_eff0,
        "twr_eff": twr_eff,
        "twr_min_eff": twr_min_eff,
        "a_min_eff_dv_50hz": dv_50hz,
        "agl0": agl0,
        "stop_dist0": stop_dist0,
        "t_fall_s": t_fall,
        "lat_miss_ballistic_m": lat_miss_ballistic,
        "lat_reach_max_m": lat_reach_max,
        "dv_avail_m_s": dv_avail,
        "dv_req_m_s": dv_req,
    }
    return feasible, report


class FeasibleEnvelopeSampler:
    """Samples domain-randomized, analytically feasible (body, vehicle, env, init_state, mode) missions."""

    def __init__(self) -> None:
        self.assembler = VehicleAssembler()
        self._vehicle_cache: Dict[Tuple[str, str, bool], AssembledVehicle] = {}

    def _get_vehicle(self, engine_id: str, tank_id: str, with_grid_fins: bool) -> Tuple[List[str], AssembledVehicle]:
        key = (engine_id, tank_id, with_grid_fins)
        parts = build_vehicle_parts(engine_id, tank_id=tank_id, with_grid_fins=with_grid_fins)
        if key not in self._vehicle_cache:
            self._vehicle_cache[key] = self.assembler.assemble(parts)
        return list(parts), self._vehicle_cache[key]

    @staticmethod
    def _euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
        cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
        cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        q = np.array(
            [
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            ],
            dtype=np.float64,
        )
        return quat_normalize(q)

    def _candidate_pairs(
        self,
        mode_name: str,
        body: Optional[str],
        vehicle_id: Optional[str],
    ) -> List[Tuple[str, str, str, Tuple[float, float]]]:
        """Return candidate (body, engine_id, tank_id, prop_alpha_range) tuples."""
        # Validated physics pairings from catalog thermodynamics & TWR bounds
        powered_pairs = [
            ("Moon", "engine_lmde_apollo", "tank_cryo_med", (0.35, 1.00)),
            ("Europa", "engine_lmde_apollo", "tank_cryo_med", (0.35, 1.00)),
            ("Titan", "engine_lmde_apollo", "tank_cryo_med", (0.35, 1.00)),
            ("Mars", "engine_lmde_apollo", "tank_cryo_med", (0.25, 0.50)),
            ("Moon", "engine_rl10c", "tank_cryo_med", (0.35, 1.00)),
            ("Europa", "engine_rl10c", "tank_cryo_med", (0.35, 1.00)),
            ("Mars", "engine_rl10c", "tank_cryo_med", (0.35, 1.00)),
            ("Titan", "engine_rl10c", "tank_cryo_med", (0.35, 1.00)),
            ("Earth", "engine_cluster_quad", "tank_cryo_med", (0.45, 1.00)),
        ]
        hoverslam_pairs = [
            ("Earth", "engine_merlin_1d", "tank_cryo_med", (0.55, 1.00)),
            ("Earth", "engine_methalox_tvc", "tank_cryo_med", (0.60, 1.00)),
            ("Earth", "engine_methalox_tvc", "tank_cryo_large", (0.50, 1.00)),
            ("Moon", "engine_cluster_quad", "tank_cryo_med", (0.45, 1.00)),
            ("Mars", "engine_cluster_quad", "tank_cryo_med", (0.45, 1.00)),
            ("Titan", "engine_cluster_quad", "tank_cryo_med", (0.45, 1.00)),
            ("Europa", "engine_cluster_quad", "tank_cryo_med", (0.45, 1.00)),
            ("Moon", "engine_merlin_1d", "tank_cryo_med", (0.80, 1.00)),
            ("Mars", "engine_merlin_1d", "tank_cryo_med", (0.75, 1.00)),
            ("Moon", "engine_methalox_tvc", "tank_cryo_large", (0.65, 1.00)),
            ("Mars", "engine_methalox_tvc", "tank_cryo_large", (0.60, 1.00)),
            ("Titan", "engine_methalox_tvc", "tank_cryo_large", (0.65, 1.00)),
        ]
        pool = hoverslam_pairs if mode_name == "HOVERSLAM" else powered_pairs
        if mode_name == "GLIDESLOPE_AERO":
            pool = [p for p in pool if p[0] in ATMOSPHERIC_BODIES]
        if body is not None:
            pool = [p for p in pool if p[0] == body]
        if vehicle_id is not None:
            pool = [p for p in pool if p[1] == vehicle_id]
        return pool

    def sample(
        self,
        rng: np.random.Generator,
        mode: Optional[Union[int, str]] = None,
        body: Optional[str] = None,
        vehicle_id: Optional[str] = None,
    ) -> Tuple[str, List[str], EnvConfig, SimState6DOF, int, Dict[str, Any]]:
        """Sample a domain-randomized feasible mission tuple."""
        if mode is None:
            valid_modes = list(LANDING_MODES)
            if body is not None and body not in ATMOSPHERIC_BODIES:
                valid_modes = [m for m in valid_modes if m != "GLIDESLOPE_AERO"]
            valid_modes = [m for m in valid_modes if self._candidate_pairs(m, body, vehicle_id)]
        else:
            valid_modes = [LANDING_MODES[resolve_mode_id(mode)]]
        if not valid_modes:
            raise ValueError(
                f"No feasible catalog configuration for mode={mode}, body={body}, vehicle_id={vehicle_id}."
            )

        last_report: Dict[str, Any] = {}
        for _ in range(96):
            mode_name = valid_modes[int(rng.integers(0, len(valid_modes)))]
            mode_id = resolve_mode_id(mode_name)
            candidates = self._candidate_pairs(mode_name, body, vehicle_id)
            if not candidates:
                raise ValueError(
                    f"No feasible catalog configuration for mode={mode_name}, body={body}, vehicle_id={vehicle_id}."
                )

            c_body, c_engine, c_tank, (pa_lo, pa_hi) = candidates[int(rng.integers(0, len(candidates)))]
            with_fins = (c_body in ATMOSPHERIC_BODIES) and (
                mode_name == "GLIDESLOPE_AERO" or bool(rng.random() < 0.5)
            )
            parts, vehicle = self._get_vehicle(c_engine, c_tank, with_fins)

            has_atmo = c_body in ATMOSPHERIC_BODIES
            g_scale = float(rng.uniform(0.80, 1.20))
            if has_atmo:
                w_cap = 4.5 if c_body == "Titan" else 14.0
                w_speed = float(rng.uniform(0.0, w_cap))
                w_az = float(rng.uniform(0.0, 2.0 * math.pi))
                wind_base = (w_speed * math.cos(w_az), w_speed * math.sin(w_az), 0.0)
                gust_scale = float(rng.uniform(0.0, 0.6 if c_body == "Titan" else 1.0))
                cd_scale = float(rng.uniform(0.65, 1.50))
                rho_scale = float(rng.uniform(0.80, 1.25))
            else:
                wind_base = (0.0, 0.0, 0.0)
                gust_scale = 0.0
                cd_scale = float(rng.uniform(0.65, 1.50))
                rho_scale = 1.0

            terrain_amp = float(rng.uniform(0.0, 5.0))
            terrain_seed = int(rng.integers(0, 10000))
            env_cfg = EnvConfig(
                body=c_body,
                gravity_scale=g_scale,
                wind_base_vec=wind_base,
                gust_scale=gust_scale,
                cd_scale=cd_scale,
                rho_scale=rho_scale,
                terrain_amp_m=terrain_amp,
                terrain_seed=terrain_seed,
            )

            env_tmp = EnvironmentHazards(config=env_cfg)
            if mode_name == "HOVERSLAM":
                agl0 = float(rng.uniform(420.0, 880.0))
                xy_lim = (
                    35.0
                    if (c_engine == "engine_methalox_tvc" and (c_body != "Earth" or c_tank == "tank_cryo_med"))
                    else (45.0 if c_body == "Earth" else 60.0)
                )
                rx = float(rng.uniform(-xy_lim, xy_lim))
                ry = float(rng.uniform(-xy_lim, xy_lim))
                vx = float(rng.uniform(-4.0, 4.0))
                vy = float(rng.uniform(-4.0, 4.0))
                vz = float(rng.uniform(-35.0, -18.0))
                max_tilt_deg = 9.0
            elif mode_name == "DIVERT_PRECISION":
                agl0 = float(rng.uniform(420.0, 820.0))
                rad = float(rng.uniform(40.0, 115.0))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                rx = rad * math.cos(ang)
                ry = rad * math.sin(ang)
                vx = float(rng.uniform(-6.0, 6.0))
                vy = float(rng.uniform(-6.0, 6.0))
                vz = float(rng.uniform(-28.0, -12.0))
                max_tilt_deg = 12.0
            elif mode_name == "GLIDESLOPE_AERO":
                agl0 = float(rng.uniform(360.0, 820.0))
                rx = float(rng.uniform(-90.0, 90.0))
                ry = float(rng.uniform(-90.0, 90.0))
                vx = float(rng.uniform(-6.0, 6.0))
                vy = float(rng.uniform(-6.0, 6.0))
                vz = float(rng.uniform(-32.0, -14.0))
                max_tilt_deg = 12.0
            else:
                agl0 = float(rng.uniform(300.0, 720.0))
                rx = float(rng.uniform(-80.0, 80.0))
                ry = float(rng.uniform(-80.0, 80.0))
                vx = float(rng.uniform(-5.0, 5.0))
                vy = float(rng.uniform(-5.0, 5.0))
                vz = float(rng.uniform(-30.0, -12.0))
                max_tilt_deg = 12.0

            z_terr0 = float(env_tmp.terrain_elevation(rx, ry))
            r0 = np.array([rx, ry, z_terr0 + agl0], dtype=np.float64)
            v0 = np.array([vx, vy, vz], dtype=np.float64)

            roll = float(rng.uniform(-math.radians(max_tilt_deg), math.radians(max_tilt_deg)) * 0.7)
            pitch = float(rng.uniform(-math.radians(max_tilt_deg), math.radians(max_tilt_deg)) * 0.7)
            yaw = float(rng.uniform(-math.pi, math.pi))
            q0 = self._euler_to_quat(roll, pitch, yaw)
            omega0 = rng.uniform(-0.12, 0.12, size=3).astype(np.float64)

            prop_alpha = float(rng.uniform(pa_lo, pa_hi))
            rcs_alpha = float(rng.uniform(0.75, 1.00))
            init_state = SimState6DOF(
                r=r0,
                v=v0,
                q=q0,
                omega=omega0,
                m_prop=vehicle.propellant_capacity_kg * prop_alpha,
                m_rcs=vehicle.rcs_capacity_kg * rcs_alpha,
            )

            feasible, report = is_mission_feasible(vehicle, env_cfg, init_state, mode_id)
            last_report = report
            if feasible:
                return c_body, parts, env_cfg, init_state, mode_id, report

        raise RuntimeError(
            f"FeasibleEnvelopeSampler failed to find a feasible mission after 96 attempts; last={last_report}"
        )
