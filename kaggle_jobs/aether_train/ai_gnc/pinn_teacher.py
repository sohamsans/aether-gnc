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
        stop_margin = x[:, 27]

        g_eff = np.maximum(x[:, 32] * 10.0, 0.1)
        twr_eff = np.maximum(np.expm1(x[:, 33] * 6.0), 0.1)
        a_max_eff = twr_eff * g_eff
        min_thr = np.clip(x[:, 34], 0.0, 0.95)
        drag_accel_proxy = np.maximum(x[:, 38] * 20.0, 0.0)
        wind_xy = x[:, 40:42] * 30.0
        prev_lit = x[:, 42] > -0.5
        mode = np.argmax(x[:, 52:56], axis=1)

        # Hoverslam ignition hysteresis (prevents step==0 false latch and 50 Hz chattering)
        is_hs = mode == 1
        lit = np.ones(n, dtype=bool)
        if np.any(is_hs):
            # Ignite at stop_margin <= 0.30 with > 0.38 step==0 guard
            hs_lit = np.where(stop_margin > 0.38, False, np.where(stop_margin <= 0.30, True, prev_lit))
            near_td = (agl <= 0.20) | ((agl < 1.2) & (vz >= -0.35))
            hs_lit = np.where(near_td, False, hs_lit)
            lit = np.where(is_hs, hs_lit, lit)

        # Powered descent vertical velocity reference (modes 0, 2, 3)
        # Keep sufficient braking reserve (0.28 * a_brake) so Earth/Titan arrive smoothly at flare
        a_brake = np.maximum(0.25 * g_eff, 0.78 * a_max_eff - g_eff)
        v_z_kin = -np.sqrt(2.0 * 0.28 * a_brake * np.maximum(agl - 2.0, 0.0) + 1.2 ** 2)
        v_z_flare = -np.clip(0.09 * agl + 0.45, 0.45, 1.8)
        w_fl = np.clip((30.0 - agl) / 20.0, 0.0, 1.0)
        v_z_pow = (1.0 - w_fl) * np.maximum(v_z_kin, -32.0) + w_fl * v_z_flare

        # Hold vertical descent if large lateral miss remains close to the ground (e.g., wind/divert)
        r_xy_norm = np.linalg.norm(r_xy, axis=1)
        need_lat_hold = (~is_hs) & (agl < 65.0) & (r_xy_norm > np.maximum(4.0, 0.25 * agl))
        v_z_pow = np.where(need_lat_hold, np.maximum(v_z_pow, -2.0), v_z_pow)

        kp_z = np.clip(1.6 * np.sqrt(np.maximum(a_max_eff / g_eff, 1.0)), 1.6, 3.6)
        a_z_pow = np.clip(g_eff + kp_z * (v_z_pow - vz), min_thr * a_max_eff, a_max_eff)

        # Hoverslam vertical guidance
        a_z_req_hs = g_eff + (np.minimum(vz, 0.0) ** 2) / (2.0 * np.maximum(agl - 0.12, 0.25))
        v_z_hs_flare = -np.clip(0.12 * agl + 0.35, 0.35, 1.8)
        a_z_hs_lit = np.where(
            agl > 8.0,
            a_z_req_hs,
            np.maximum(a_z_req_hs, g_eff + 2.5 * (v_z_hs_flare - vz)),
        )
        a_z_hs_lit = np.clip(a_z_hs_lit, min_thr * a_max_eff, a_max_eff)
        a_z_des = np.where(is_hs, np.where(lit, a_z_hs_lit, g_eff), a_z_pow)

        # Lateral ZEM/ZEV steering + aerodynamic drag/wind disturbance feedforward
        t_go_xy = np.clip(
            np.maximum(agl, 4.0) / np.maximum(-vz, 2.5),
            np.where(is_hs, 2.8, 2.2),
            26.0,
        )
        a_xy_des = -(6.0 / (t_go_xy ** 2))[:, None] * r_xy - (4.0 / t_go_xy)[:, None] * v_xy

        # Compensate estimated lateral aerodynamic drag/wind force (from obs air_vel_body + drag_accel_proxy)
        v_rel_inert = np.einsum("nij,nj->ni", R, air_vel_body)
        v_rel_norm = np.maximum(np.linalg.norm(v_rel_inert, axis=1, keepdims=True), 1e-3)
        a_aero_est_xy = -drag_accel_proxy[:, None] * (v_rel_inert[:, 0:2] / v_rel_norm)
        # Apply feedforward against wind drift in powered modes (especially Titan/Earth)
        ff_gain = np.where(drag_accel_proxy > 0.5, 1.0, 0.65)
        a_xy_des = np.where((~is_hs)[:, None], a_xy_des - ff_gain[:, None] * a_aero_est_xy, a_xy_des)

        theta_max_deg = np.where(
            agl > 35.0,
            np.where(is_hs, 18.0, np.where(drag_accel_proxy > 0.5, 28.0, 22.0)),
            np.where(agl > 6.0, 3.0 + (np.where(is_hs, 15.0, 19.0)) * (agl - 6.0) / 29.0, 2.5),
        )
        # During Hoverslam coast (engine off), allow gentle pre-alignment above 40m
        theta_max_deg = np.where(is_hs & (~lit), np.where(agl > 40.0, 10.0, 2.0), theta_max_deg)

        # Respect both tilt envelope AND thrust circle sqrt(a_max^2 - a_z^2) so lateral steering never starves vertical stopping
        max_lat_tilt = a_z_des * np.tan(np.deg2rad(theta_max_deg))
        max_lat_circle = np.sqrt(np.maximum(0.0, (0.98 * a_max_eff) ** 2 - a_z_des ** 2))
        max_lat_a = np.where(is_hs & (~lit), max_lat_tilt, np.minimum(max_lat_tilt, max_lat_circle))

        lat_norm = np.linalg.norm(a_xy_des, axis=1)
        scale_lat = np.where(lat_norm > max_lat_a, max_lat_a / np.maximum(lat_norm, 1e-6), 1.0)
        a_xy_des = a_xy_des * scale_lat[:, None]

        a_cmd_inert = np.stack([a_xy_des[:, 0], a_xy_des[:, 1], a_z_des], axis=1)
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

        kp_att = 4.2
        kd_att = 3.6
        tx_cmd = np.clip(kp_att * e_att_body[:, 0] - kd_att * omega[:, 0], -1.0, 1.0)
        ty_cmd = np.clip(kp_att * e_att_body[:, 1] - kd_att * omega[:, 1], -1.0, 1.0)

        # Deadband on roll rate avoids wasting RCS on sub-threshold numerical noise
        wz_err = np.where(np.abs(omega[:, 2]) > 0.12, omega[:, 2], 0.0)
        tz_cmd = np.clip(-0.5 * wz_err, -0.4, 0.4)

        # Zero lateral RCS burn in flight; all lateral control via attitude tilt
        fx_trim = np.zeros(n, dtype=np.float64)
        fy_trim = np.zeros(n, dtype=np.float64)

        thr_des = np.clip(a_cmd_norm / np.maximum(a_max_eff, 1e-6), min_thr, 1.0)
        u = np.clip((thr_des - min_thr) / np.maximum(1.0 - min_thr, 1e-6), 0.0, 1.0)
        fz_pow = np.clip(2.0 * u - 1.0, -1.0, 1.0)
        fz_hs = np.where(lit, np.clip(-0.5 + 1.5 * u, -0.45, 1.0), -1.0)
        fz_cmd = np.where(is_hs, fz_hs, fz_pow)

        out = np.stack([fx_trim, fy_trim, fz_cmd, tx_cmd, ty_cmd, tz_cmd], axis=1).astype(np.float32)
        return out[0] if single else out
