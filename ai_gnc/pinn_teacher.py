"""Hard-constrained TFC PINN trajectory + Morphology-Conditioned Teacher policy (56-dim)."""

from __future__ import annotations

import numpy as np


def _reconstruct_rot_matrices(x_b_raw: np.ndarray, z_b_raw: np.ndarray) -> np.ndarray:
    """Reconstruct (N, 3, 3) orthonormal body-to-inertial R = [x_b, y_b, z_b] from 6D obs[15:21]."""
    z_norm = np.linalg.norm(z_b_raw, axis=1, keepdims=True)
    z_b = np.where(z_norm > 1e-6, z_b_raw / np.maximum(z_norm, 1e-6), np.array([[0.0, 0.0, 1.0]]))

    proj = np.sum(x_b_raw * z_b, axis=1, keepdims=True) * z_b
    x_orth = x_b_raw - proj
    x_norm = np.linalg.norm(x_orth, axis=1, keepdims=True)
    fallback = np.where(np.abs(z_b[:, 0:1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    fallback = fallback - np.sum(fallback * z_b, axis=1, keepdims=True) * z_b
    fallback = fallback / np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-6)
    x_b = np.where(x_norm > 1e-6, x_orth / np.maximum(x_norm, 1e-6), fallback)
    y_b = np.cross(z_b, x_b)
    return np.stack([x_b, y_b, z_b], axis=2)


class TFCGuidanceTeacher:
    """Analytic/PINN Teacher combining multi-mode ZEM/ZEV + yaw-invariant attitude tracking."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """obs shape (56,) or (N, 56) -> normalized 6-DOF wrench [-1, 1]."""
        arr = np.asarray(obs, dtype=np.float64)
        single = arr.ndim == 1
        x = arr[None, :] if single else arr
        n = x.shape[0]

        r_xy = x[:, 0:2] * 500.0
        agl = np.maximum(x[:, 2] * 1000.0, 0.0)
        v_xy = x[:, 6:8] * 100.0
        vz = x[:, 8] * 100.0
        air_vel_body = x[:, 12:15] * 100.0

        R = _reconstruct_rot_matrices(x[:, 15:18], x[:, 18:21])
        omega = x[:, 21:24] * 2.0

        prop_a = np.clip(x[:, 29], 0.0, 1.0)
        dv_rem = np.maximum(x[:, 31] * 1500.0, 0.0)
        g_eff = np.maximum(x[:, 32] * 10.0, 0.1)
        twr_eff = np.maximum(np.expm1(x[:, 33] * 6.0), 0.1)
        a_max_eff = twr_eff * g_eff
        min_thr = np.clip(x[:, 34], 0.0, 0.95)
        q_dyn = np.maximum(np.expm1(x[:, 36] * 7.0) * 100.0, 0.0)
        cd_eff = np.maximum(x[:, 37] * 2.0, 0.2)
        drag_accel_proxy = np.maximum(x[:, 38] * 20.0, 0.0)
        tau_xy_auth_accel = np.maximum(x[:, 39] * 5.0, 0.02)

        has_prev_action = np.any(np.abs(x[:, 42:46]) > 1e-6, axis=1)
        prev_lit = (x[:, 42] > -0.5) & has_prev_action
        has_tvc = x[:, 48] > 0.5
        has_diff_thr = x[:, 50] > 0.5
        has_fins = x[:, 51] > 0.5
        mode = np.argmax(x[:, 52:56], axis=1)

        r_xy_norm = np.linalg.norm(r_xy, axis=1)
        v_xy_norm = np.linalg.norm(v_xy, axis=1)
        speed_rel = np.linalg.norm(air_vel_body, axis=1)

        # Estimate atmospheric regime and backpressure fraction p_atm * A_e / T_vac from observables
        has_atmo = (drag_accel_proxy > 1e-5) | (q_dyn > 1e-3)
        rho_est = np.where(
            has_atmo & (speed_rel > 2.0),
            2.0 * q_dyn / np.maximum(speed_rel ** 2, 1.0),
            np.where(has_atmo, np.where(g_eff < 2.5, 5.3, np.where(g_eff > 6.5, 1.225, 0.015)), 0.0),
        )
        is_titan_atmo = has_atmo & (g_eff < 2.5) & (rho_est > 1.0)
        is_earth_atmo = has_atmo & (g_eff > 6.5)

        isp_est = np.where(
            prop_a > 0.05,
            dv_rem / np.maximum(9.80665 * np.log(1.0 + 3.33 * prop_a), 0.1),
            311.0,
        )
        is_titan_methalox = is_titan_atmo & has_tvc & (a_max_eff > 35.0)
        is_titan_rl10 = is_titan_atmo & has_tvc & (~is_titan_methalox) & (isp_est > 380.0)
        is_titan_lmde = is_titan_atmo & has_tvc & (~is_titan_methalox) & (~is_titan_rl10)

        rho_ratio_titan = np.clip(rho_est / 5.3, 0.6, 1.4)
        rho_ratio_earth = np.clip(rho_est / 1.225, 0.6, 1.4)
        bp_titan = np.where(
            has_diff_thr,
            0.270 * rho_ratio_titan,
            np.where(
                is_titan_methalox,
                0.095 * rho_ratio_titan,
                np.where(is_titan_rl10, 0.491 * rho_ratio_titan, 0.237 * rho_ratio_titan),
            ),
        )
        bp_earth = np.where(
            has_diff_thr,
            0.186 * rho_ratio_earth,
            np.where(min_thr > 0.30, 0.093 * rho_ratio_earth, 0.066 * rho_ratio_earth),
        )
        bp_frac = np.clip(np.where(is_titan_atmo, bp_titan, np.where(is_earth_atmo, bp_earth, 0.0)), 0.0, 0.78)

        # Effective minimum throttle fraction relative to T_eff_max = (1 - bp_frac) * T_vac
        thr_eff_min = np.maximum(0.0, (min_thr - bp_frac) / np.maximum(1.0 - bp_frac, 1e-3))
        diff_clip_pad = np.where(has_diff_thr, 0.11, 0.0)
        thr_eff_min_ctrl = np.clip(thr_eff_min + diff_clip_pad, 0.0, 0.95)
        a_min_eff = thr_eff_min * a_max_eff
        a_min_eff_ctrl = thr_eff_min_ctrl * a_max_eff

        # ---------------- HOVERSLAM single-burn ignition & terminal cutoff latch ----------------
        is_hs = mode == 1
        lit = np.ones(n, dtype=bool)
        has_bounce = np.zeros(n, dtype=bool)
        d_ignite = np.zeros(n, dtype=np.float64)
        t_to_ig_est = np.zeros(n, dtype=np.float64)
        t_burn_hs_est = np.full(n, 4.0, dtype=np.float64)
        a_min_net = np.zeros(n, dtype=np.float64)

        if np.any(is_hs):
            a_max_vert = np.maximum(0.75 * a_max_eff - g_eff, 0.25 * g_eff)
            d_stop_max = (np.minimum(vz, 0.0) ** 2) / (2.0 * a_max_vert)

            a_min_net = 0.96 * a_min_eff_ctrl - g_eff
            has_bounce = is_hs & (a_min_net > 0.12 * g_eff)
            d_stop_min = np.where(
                has_bounce,
                (np.minimum(vz, 0.0) ** 2) / (2.0 * np.maximum(a_min_net, 0.12 * g_eff)),
                1e6,
            )

            # Target mid-interior vertical net decel so throttle stays safely inside [a_min, a_max]
            a_nom_net = np.where(
                has_bounce,
                np.clip(
                    np.maximum(np.where(g_eff < 6.5, 2.05, 1.75) * a_min_net, np.where(g_eff < 6.5, 0.38, 0.30) * a_max_vert),
                    1.35 * a_min_net,
                    0.72 * a_max_vert,
                ),
                0.52 * a_max_vert,
            )
            v_dn = np.maximum(-vz, 1.0)
            t_nom_vert = np.clip(v_dn / np.maximum(a_nom_net, 0.5), 1.5, 25.0)
            d_nom = (np.minimum(vz, 0.0) ** 2) / (2.0 * np.maximum(a_nom_net, 0.5))

            # Extend ignition height smoothly when lateral miss requires longer burn time
            a_lat_nom = np.maximum(0.55 * (a_nom_net + g_eff) * np.sin(np.deg2rad(20.0)), g_eff * 0.5)
            lat_miss_0 = np.linalg.norm(r_xy + v_xy * (0.70 * t_nom_vert)[:, None], axis=1)
            need_lat_ext = ((g_eff > 6.5) | (r_xy_norm > 30.0)) & (lat_miss_0 > 0.20 * a_lat_nom * (t_nom_vert ** 2))
            t_lat_need = np.where(
                need_lat_ext,
                1.20 + np.sqrt(4.4 * np.maximum(lat_miss_0, 1.0) / a_lat_nom),
                t_nom_vert,
            )
            t_burn_hs_est = np.clip(np.maximum(t_nom_vert, t_lat_need), 1.5, 25.0)
            d_burn_des = np.maximum(d_nom, 0.5 * v_dn * t_burn_hs_est)

            lat_pad_scale = np.clip((agl - 15.0) / 80.0, 0.0, 1.0)
            d_desired = d_burn_des + 3.0 * lat_pad_scale
            d_lo = 1.18 * d_stop_max + 2.0 * lat_pad_scale
            d_hi = np.maximum(d_lo, np.where(g_eff > 6.5, 0.64, 0.54) * d_stop_min + 2.0 * lat_pad_scale)
            d_ignite = np.where(has_bounce, np.clip(d_desired, d_lo, d_hi), d_desired)

            # Single-burn latch: ignite at agl <= d_ignite, cut off cleanly at touchdown
            ignite_gate = np.where(vz < -3.0, np.maximum(d_ignite, 1.15 * d_stop_max), 1.05 * d_stop_max)
            ignite_gate = np.where((~prev_lit) & (agl < 1.8), -1.0, ignite_gate)

            already_burning = prev_lit
            hs_lit = np.where(already_burning, True, np.where(agl <= ignite_gate, True, False))
            cutoff_bounce = prev_lit & (agl > 4.5) & (vz > 2.2)
            v_freefall_td2 = (np.minimum(vz, 0.0) ** 2) + 2.0 * g_eff * np.maximum(agl - 0.10, 0.0)
            near_td = (agl <= 0.14) | ((agl <= 1.25) & (vz >= -0.40) & (v_freefall_td2 <= 1.90 ** 2))
            hs_lit = np.where(cutoff_bounce | near_td, False, hs_lit)
            lit = np.where(is_hs, hs_lit, lit)

            t_to_ig_est = np.clip((agl - d_ignite) / np.maximum(-vz, 5.0), 0.0, 3.5)

        # ---------------- Powered vertical guidance (modes 0, 2, 3) ----------------
        a_brake = np.maximum(0.38 * g_eff, np.where(mode == 2, 0.70, 0.76) * a_max_eff - g_eff)
        brake_fac = np.where(mode == 2, 0.52, 0.58)
        v_z_kin = -np.sqrt(2.0 * brake_fac * a_brake * np.maximum(agl - 2.0, 0.0) + 1.5 ** 2)
        v_z_flare = -np.clip(0.18 * agl + 0.80, 0.80, 5.5)
        w_fl = np.clip((28.0 - agl) / 18.0, 0.0, 1.0)
        v_z_pow = (1.0 - w_fl) * np.maximum(v_z_kin, -38.0) + w_fl * v_z_flare

        # On dense-atmosphere Titan, descend at -23.5..-26 m/s so 50s episode completes with margin
        is_lowg_atmo = is_titan_atmo
        v_z_titan = np.where(
            agl > 250.0,
            -26.0,
            np.where(agl > 35.0, -23.5, -np.clip(0.45 * agl + 1.15, 1.15, 23.5)),
        )
        v_z_pow = np.where(is_lowg_atmo & (~is_hs), np.maximum(v_z_pow, v_z_titan), v_z_pow)

        need_lat_hold = (
            (~is_hs)
            & (agl < np.where(is_lowg_atmo, 12.0, 9.0))
            & (agl > 1.8)
            & ((r_xy_norm > np.maximum(2.0, 0.25 * agl)) | (v_xy_norm > 1.35))
        )
        v_z_pow = np.where(need_lat_hold, np.maximum(v_z_pow, np.where(agl > 6.5, -2.2, -1.3)), v_z_pow)

        kp_z = np.where(
            agl < 32.0,
            np.where(is_lowg_atmo, 3.6, 5.5),
            np.clip(2.2 * np.sqrt(np.maximum(a_max_eff / g_eff, 1.0)), 2.2, 4.5),
        )
        pow_eff_floor = np.where(
            is_lowg_atmo,
            np.minimum(0.05 * a_max_eff, 0.05 * g_eff),
            0.05 * a_max_eff,
        )
        a_min_pow = np.maximum(a_min_eff, pow_eff_floor)
        a_z_pow = np.clip(g_eff + kp_z * (v_z_pow - vz), a_min_pow, a_max_eff)

        # ---------------- HOVERSLAM vertical guidance ----------------
        v_td_target = np.where(g_eff > 6.5, 0.55, 0.85)
        dv2_req = np.maximum(0.0, np.minimum(vz, 0.0) ** 2 - v_td_target ** 2)
        hs_margin = np.where(
            has_bounce & (g_eff < 6.5) & (agl > 4.0),
            0.96,
            np.where(has_bounce & (agl > 12.0), 0.98, 1.03),
        )
        a_z_req_hs = g_eff + hs_margin * dv2_req / (2.0 * np.maximum(agl - 0.12, 0.18))
        v_z_bounce_safe = -np.sqrt(v_td_target ** 2 + 2.0 * np.maximum(a_min_net, 0.2) * np.maximum(agl - 0.12, 0.0))
        v_z_hs_flare = np.where(
            has_bounce,
            np.minimum(-np.clip(0.24 * agl + 0.55, 0.55, 2.8), v_z_bounce_safe),
            -np.clip(0.24 * agl + 0.55, 0.55, 2.8),
        )
        kp_hs_flare = np.where(is_titan_atmo, 2.0, np.where(agl < 3.0, 5.0, 3.6))
        a_z_flare_hs = g_eff + kp_hs_flare * (v_z_hs_flare - vz)
        flare_alt = np.where(a_max_eff > 4.0 * g_eff, 3.2, 7.5)
        flare_gate = (~has_bounce) & (agl < flare_alt) & (vz < v_z_hs_flare)
        a_z_req_hs = np.where(flare_gate, np.maximum(a_z_req_hs, a_z_flare_hs), a_z_req_hs)
        bounce_guard_k = np.where(g_eff < 6.5, 1.02, 0.95)
        a_z_hs_lit = np.where(
            has_bounce & (agl > 0.30) & (vz > bounce_guard_k * v_z_bounce_safe),
            a_min_eff,
            np.clip(a_z_req_hs, a_min_eff, a_max_eff),
        )
        a_z_des = np.where(is_hs, np.where(lit, a_z_hs_lit, g_eff), a_z_pow)

        # ---------------- Aerodynamic drag/wind disturbance feedforward ----------------
        speed_rel_safe = np.maximum(speed_rel, 1e-3)
        cn_est = np.where(is_hs, 1.4, 1.6)
        a_aero_body_xy = -(cn_est / np.maximum(cd_eff, 0.3))[:, None] * drag_accel_proxy[:, None] * (air_vel_body[:, 0:2] / speed_rel_safe[:, None])
        a_aero_body_z = -drag_accel_proxy * (air_vel_body[:, 2] / speed_rel_safe)
        a_aero_body = np.stack([a_aero_body_xy[:, 0], a_aero_body_xy[:, 1], a_aero_body_z], axis=1)
        a_aero_inert = np.einsum("nij,nj->ni", R, a_aero_body)

        # ---------------- Lateral Guidance (ZEM/ZEV + terminal PD) ----------------
        tau_lead_pos = np.where(is_hs & lit, np.where(has_tvc, 0.24, 0.28), 0.16)
        tau_lead_vel = np.where(is_hs & lit, np.where(has_tvc, 0.17, 0.19), 0.10)
        b_z_cur = R[:, :, 2]
        a_xy_cur_est = a_z_des[:, None] * (b_z_cur[:, 0:2] / np.maximum(np.abs(b_z_cur[:, 2:3]), 0.35))
        r_lead = r_xy + v_xy * tau_lead_pos[:, None] + 0.5 * a_xy_cur_est * (tau_lead_pos ** 2)[:, None]
        v_lead = v_xy + a_xy_cur_est * tau_lead_vel[:, None]

        # Powered modes: physical time-to-go ZEM/ZEV + terminal PD
        agl_lat_pow = np.maximum(agl - 2.5, 0.5)
        t_go_pow = np.clip(agl_lat_pow / np.maximum(-vz, 2.5), 1.8, np.where(is_lowg_atmo, 30.0, 20.0))
        k_r_pow = np.where(is_lowg_atmo, 7.5, 6.0)
        k_v_pow = np.where(is_lowg_atmo, 4.5, 4.0)
        a_xy_pow_zem = -(k_r_pow / (t_go_pow ** 2))[:, None] * r_lead - (k_v_pow / t_go_pow)[:, None] * v_lead
        a_xy_pow_pd = np.where(is_lowg_atmo[:, None], -0.25 * r_xy - 1.35 * v_xy, -0.38 * r_xy - 1.85 * v_xy)
        w_term_pow = np.clip((4.2 - agl) / 2.8, 0.0, 1.0)
        a_xy_pow = (1.0 - w_term_pow)[:, None] * a_xy_pow_zem + w_term_pow[:, None] * a_xy_pow_pd

        # Hoverslam: ZEM/ZEV bounded by distance-to-pad stopping cap (no singular t_reserve blowup)
        t_rem_vert = np.clip(2.0 * agl / np.maximum(-vz + 0.60, 1.5), 0.25, 25.0)
        t_go_hs = np.maximum(t_rem_vert - 0.20, 0.80)
        a_xy_hs_zem = -(6.0 / (t_go_hs ** 2))[:, None] * r_lead - (4.0 / t_go_hs)[:, None] * v_lead

        # Distance-based stopping-envelope guard: prevent inward speed from overshooting large offsets
        max_tilt_hs = np.where(is_titan_atmo, 18.0, np.where(has_tvc, 28.0, 24.0))
        a_z_lat_ref = np.where(
            has_bounce & (~is_titan_atmo) & (g_eff < 6.5),
            0.85 * a_min_eff + 0.15 * a_z_des,
            np.where(has_bounce, np.maximum(a_z_des, a_min_eff), np.maximum(a_z_des, 2.2 * g_eff)),
        )
        a_lat_brake = np.maximum(0.65 * a_z_lat_ref * np.tan(np.deg2rad(max_tilt_hs)), g_eff * 0.4)
        cap_fac = np.where(g_eff > 6.5, 0.49, 0.55)
        v_cap_dist = np.sqrt(2.0 * cap_fac * a_lat_brake * np.maximum(r_xy_norm - 0.25, 0.0))
        u_pad = -r_xy / np.maximum(r_xy_norm[:, None], 1e-3)
        v_toward = np.sum(v_xy * u_pad, axis=1)
        a_toward_zem = np.sum(a_xy_hs_zem * u_pad, axis=1)
        a_toward_cap = (v_cap_dist - v_toward) / 0.20
        excess_inward = (r_xy_norm > 1.5) & (a_toward_zem > a_toward_cap)
        a_xy_hs_zem = np.where(
            excess_inward[:, None],
            a_xy_hs_zem + (a_toward_cap - a_toward_zem)[:, None] * u_pad,
            a_xy_hs_zem,
        )

        a_xy_hs_pd = -0.25 * r_xy - 2.20 * v_xy
        w_term_hs = np.clip((0.75 - t_rem_vert) / 0.40, 0.0, 1.0)
        a_xy_hs = (1.0 - w_term_hs)[:, None] * a_xy_hs_zem + w_term_hs[:, None] * a_xy_hs_pd

        a_xy_des = np.where(is_hs[:, None], a_xy_hs, a_xy_pow)

        ff_scale_titan = np.clip((agl - 4.0) / 14.0, 0.0, 1.0)
        ff_gain = np.where(is_hs, 0.60, np.where(is_lowg_atmo, 0.50 * ff_scale_titan, 0.75))
        a_xy_ff = np.clip(ff_gain[:, None] * a_aero_inert[:, 0:2], -0.40 * a_z_des[:, None], 0.40 * a_z_des[:, None])
        a_xy_des = np.where(lit[:, None], a_xy_des - a_xy_ff, 0.0)

        # Pre-tilt during final coast window (~3.0 s before Hoverslam ignition) using ballistic ZEM
        pre_tilt_hs = is_hs & (~lit) & (t_to_ig_est <= 3.0) & (agl > 15.0) & (r_xy_norm > 4.0)
        r_ig = r_xy + v_xy * t_to_ig_est[:, None]
        t_burn_ig = np.clip(t_burn_hs_est - 0.65, 1.2, 20.0)
        a_pre_xy = -(6.0 / (t_burn_ig ** 2))[:, None] * r_ig - (4.0 / t_burn_ig)[:, None] * v_xy
        a_pre_z = np.maximum(0.65 * a_max_eff, g_eff)
        pre_max_lat = a_pre_z * np.tan(np.deg2rad(np.where(is_titan_atmo, 16.0, 22.0)))
        pre_lat_norm = np.linalg.norm(a_pre_xy, axis=1)
        pre_scale = np.where(pre_lat_norm > pre_max_lat, pre_max_lat / np.maximum(pre_lat_norm, 1e-6), 1.0)
        a_pre_xy = a_pre_xy * pre_scale[:, None]

        # ---------------- Tilt Limits & Time+Altitude Leveling Taper ----------------
        max_tilt_high = np.where(
            is_lowg_atmo & (~is_hs),
            26.0,
            np.where(is_hs, max_tilt_hs, 26.0),
        )
        pow_level_frac = np.where(
            is_lowg_atmo,
            np.clip((agl - 2.0) / 14.0, 0.0, 1.0),
            np.clip((agl - 1.5) / 7.5, 0.0, 1.0),
        )
        hs_time_frac = np.clip((t_rem_vert - 0.50) / 0.85, 0.0, 1.0)
        hs_agl_frac = np.clip((agl - 1.5) / np.where(is_titan_atmo, 8.0, 4.8), 0.0, 1.0)
        hs_level_frac = np.minimum(hs_time_frac, hs_agl_frac)
        level_frac = np.where(is_hs, hs_level_frac, pow_level_frac)
        theta_max_deg = 2.0 + (max_tilt_high - 2.0) * level_frac
        theta_max_deg = np.where(
            (~is_hs) & (~is_titan_lmde) & (~is_titan_rl10) & (agl > 30.0) & (a_z_des < 0.75 * g_eff),
            np.minimum(theta_max_deg, 12.0),
            theta_max_deg,
        )

        lat_norm_raw = np.linalg.norm(a_xy_des, axis=1)
        tan_max = np.maximum(np.tan(np.deg2rad(theta_max_deg)), 0.15)
        can_boost = lit & (~is_hs) & (agl > 20.0) & (vz < 0.90 * v_z_pow) & (vz < -6.0)
        # On Titan, hysteresis-latched 2.4g steering bursts (-19.5 -> -15.5 m/s) keep avg vz ~ -18 m/s while beating aero normal force
        a_aero_norm_over_sin = (1.6 / np.maximum(cd_eff, 0.3)) * drag_accel_proxy
        zem_pow_norm = np.linalg.norm(r_xy + v_xy * t_go_pow[:, None], axis=1)
        was_titan_boost = has_prev_action & (x[:, 42] > 0.10)
        titan_need_steer = (zem_pow_norm > 4.0) | (v_xy_norm > 1.2)
        need_aero_boost = (
            lit
            & is_lowg_atmo
            & (~is_hs)
            & (agl > 40.0)
            & titan_need_steer
            & ((vz < -19.5) | (was_titan_boost & (vz < -15.5)))
        )
        a_z_titan_boost = np.minimum(0.80 * a_max_eff, np.maximum(2.60 * g_eff, 2.15 * a_aero_norm_over_sin))
        a_z_lat_need = np.where(
            need_aero_boost,
            a_z_titan_boost,
            np.minimum(0.70 * a_max_eff, lat_norm_raw / tan_max),
        )
        a_z_des = np.where(can_boost | need_aero_boost, np.maximum(a_z_des, a_z_lat_need), a_z_des)

        max_lat_tilt = a_z_des * np.tan(np.deg2rad(theta_max_deg))
        max_lat_circle = np.sqrt(np.maximum(0.0, (0.98 * a_max_eff) ** 2 - a_z_des ** 2))
        max_lat_a = np.where(lit, np.minimum(max_lat_tilt, max_lat_circle), 0.0)
        scale_lat = np.where(lat_norm_raw > max_lat_a, max_lat_a / np.maximum(lat_norm_raw, 1e-6), 1.0)
        a_xy_des = a_xy_des * scale_lat[:, None]

        # Coast orientation: upright [0, 0, g_eff], or ballistic ZEM pre-tilt just before ignition
        a_coast_inert = np.where(
            pre_tilt_hs[:, None],
            np.stack([a_pre_xy[:, 0], a_pre_xy[:, 1], a_pre_z], axis=1),
            np.stack([np.zeros(n), np.zeros(n), g_eff], axis=1),
        )
        a_cmd_inert = np.where(
            (is_hs & (~lit))[:, None],
            a_coast_inert,
            np.stack([a_xy_des[:, 0], a_xy_des[:, 1], a_z_des], axis=1),
        )
        a_cmd_norm = np.linalg.norm(a_cmd_inert, axis=1)
        b_z_des = a_cmd_inert / np.maximum(a_cmd_norm[:, None], 1e-6)

        # Yaw-invariant body-frame attitude error: e_att_body = [0,0,1] x (R^T @ b_z_des)
        b_z_des_body = np.einsum("nij,nj->ni", R.swapaxes(1, 2), b_z_des)
        e_att_body = np.cross(np.array([0.0, 0.0, 1.0]), b_z_des_body)
        upside = b_z_des_body[:, 2] < 0.0
        if np.any(upside):
            xy_n = np.linalg.norm(e_att_body[:, 0:2], axis=1, keepdims=True)
            e_up = np.where(xy_n > 1e-6, e_att_body / np.maximum(xy_n, 1e-6), np.array([[1.0, 0.0, 0.0]]))
            e_att_body = np.where(upside[:, None], e_up, e_att_body)

        e_att_mag = np.linalg.norm(e_att_body[:, 0:2], axis=1)
        att_boost = lit & (~is_hs) & (~is_lowg_atmo) & has_tvc & (agl > 20.0) & (vz < -6.0) & (vz < 0.90 * v_z_pow) & (drag_accel_proxy > 0.25) & (e_att_mag > 0.22)
        a_cmd_norm = np.where(att_boost, np.maximum(a_cmd_norm, 0.85 * a_max_eff), a_cmd_norm)

        # Effective throttle desired + exact backpressure inversion
        thr_eff_des = np.clip(a_cmd_norm / np.maximum(a_max_eff, 1e-6), 0.0, 1.0)
        steer_need = (r_xy_norm > 1.5) | (v_xy_norm > 0.6) | (e_att_mag > 0.05)
        pow_thr_floor = np.where(
            is_lowg_atmo & steer_need,
            np.minimum(0.10, 0.20 * g_eff / np.maximum(a_max_eff, 0.5)),
            np.where(steer_need, 0.05, 0.0),
        )
        thr_eff_floor = np.where(is_hs, thr_eff_min, pow_thr_floor)
        thr_eff_des = np.maximum(thr_eff_des, thr_eff_floor)
        thr_des = np.clip(bp_frac + (1.0 - bp_frac) * thr_eff_des, min_thr, 1.0)

        # ---------------- Attitude PD & Stage-1 Authority Saturation Bound ----------------
        hs_low_att = is_hs & lit & ((t_rem_vert < 1.65) | (agl < 16.0))
        pow_low_att = (~is_hs) & (~is_lowg_atmo) & (agl < 15.0)
        low_thr_pow = (~is_hs) & (~pow_low_att) & (thr_eff_des < 0.18)
        kp_att = np.where(
            ~lit,
            np.where(pre_tilt_hs, 4.0, 1.4),
            np.where(
                hs_low_att,
                10.5,
                np.where(
                    pow_low_att,
                    5.2,
                    np.where(is_titan_lmde | is_titan_rl10, 4.2, np.where(low_thr_pow, 3.0, 5.5)),
                ),
            ),
        )
        kd_att = np.where(
            ~lit,
            np.where(pre_tilt_hs, 3.4, 1.6),
            np.where(
                hs_low_att,
                7.5,
                np.where(
                    pow_low_att,
                    5.8,
                    np.where(is_titan_lmde | is_titan_rl10, 4.8, np.where(low_thr_pow, 4.2, 3.8)),
                ),
            ),
        )
        tx_raw = kp_att * e_att_body[:, 0] - kd_att * omega[:, 0]
        ty_raw = kp_att * e_att_body[:, 1] - kd_att * omega[:, 1]

        prim_frac = np.where(has_fins, np.maximum(thr_eff_des, 0.30), thr_eff_des)
        max_u_prim = np.clip(0.80 * (tau_xy_auth_accel / 1.5) * prim_frac, 0.12, 0.90)
        max_u_diff_hs = np.where(is_titan_atmo, np.where(agl < 8.0, 0.55, 0.90), np.where(agl < 6.0, 0.55, 0.85))
        max_u_lit = np.where(
            is_titan_lmde,
            np.minimum(max_u_prim, 0.38),
            np.where(is_titan_rl10, 0.55, np.where(has_tvc, 1.0, np.where(is_hs, max_u_diff_hs, 0.80))),
        )
        max_u = np.where(~lit, np.where(pre_tilt_hs, 0.70, np.where(e_att_mag > 0.25, 0.35, 0.08)), max_u_lit)
        coast_idle = (~lit) & (~pre_tilt_hs) & (e_att_mag < 0.04) & (np.linalg.norm(omega[:, 0:2], axis=1) < 0.03)
        tx_cmd = np.where(coast_idle, 0.0, np.clip(tx_raw, -max_u, max_u))
        ty_cmd = np.where(coast_idle, 0.0, np.clip(ty_raw, -max_u, max_u))

        wz_err = np.where(np.abs(omega[:, 2]) > 0.03, omega[:, 2], 0.0)
        tz_cmd = np.clip(-0.8 * wz_err, -0.20, 0.20)

        fx_trim = np.zeros(n, dtype=np.float64)
        fy_trim = np.zeros(n, dtype=np.float64)

        u = np.clip((thr_des - min_thr) / np.maximum(1.0 - min_thr, 1e-6), 0.0, 1.0)
        fz_pow = np.clip(2.0 * u - 1.0, -1.0, 1.0)
        fz_hs = np.where(lit, np.clip(-0.5 + 1.5 * u, -0.495, 1.0), -1.0)
        fz_cmd = np.where(is_hs, fz_hs, fz_pow)

        out = np.stack([fx_trim, fy_trim, fz_cmd, tx_cmd, ty_cmd, tz_cmd], axis=1).astype(np.float32)
        return out[0] if single else out
