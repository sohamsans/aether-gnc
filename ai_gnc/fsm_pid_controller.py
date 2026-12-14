"""Classical FSM + Cascade PID Flight Controller Baseline (56-dim obs)."""

from __future__ import annotations

import numpy as np

from ai_gnc.pinn_teacher import _reconstruct_rot_matrices


class FSMPIDController:
    """Deterministic 3-phase FSM + Cascade PID baseline for benchmarking against PINN/ONNX."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """obs shape (56,) or (N, 56) -> normalized 6-DOF wrench [-1, 1]."""
        arr = np.asarray(obs, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            # Fast single-sample path for low-latency 50 Hz loops
            r_xy = arr[0:2] * 500.0
            agl = max(float(arr[2]) * 1000.0, 0.0)
            v_xy = arr[6:8] * 100.0
            vz = float(arr[8]) * 100.0

            R = _reconstruct_rot_matrices(arr[15:18][None, :], arr[18:21][None, :])[0]
            omega = arr[21:24] * 2.0
            stop_margin = float(arr[27])

            g_eff = max(float(arr[32]) * 10.0, 0.1)
            twr_eff = max(float(np.expm1(arr[33] * 6.0)), 0.1)
            a_max_eff = twr_eff * g_eff
            min_thr = float(np.clip(arr[34], 0.0, 0.95))
            tau_auth_accel = max(float(arr[39]) * 5.0, 0.02)
            prev_lit = bool(arr[42] > -0.5)
            has_tvc = bool(arr[48] > 0.5)
            mode = int(np.argmax(arr[52:56]))
            is_hs = mode == 1

            if agl > 150.0:
                v_target_z = -22.0
            elif agl >= 15.0:
                v_target_z = -float(np.clip(0.14 * agl + 2.0, 3.0, 18.0))
            else:
                v_target_z = -float(np.clip(0.12 * agl + 0.5, 0.5, 2.5))

            lit = True
            if is_hs:
                if stop_margin > 0.35:
                    lit = False
                elif stop_margin <= 0.10:
                    lit = True
                else:
                    lit = prev_lit
                if agl <= 0.25 or (agl < 0.8 and vz >= -0.25):
                    lit = False

            a_z_des = float(np.clip(g_eff + 1.5 * (v_target_z - vz), min_thr * a_max_eff, a_max_eff))
            if is_hs and not lit:
                a_z_des = g_eff
                a_xy_des = np.zeros(2, dtype=np.float64)
            else:
                a_xy_des = np.clip(-0.04 * r_xy - 0.35 * v_xy, -0.35 * a_z_des, 0.35 * a_z_des)

            a_cmd_inert = np.array([a_xy_des[0], a_xy_des[1], a_z_des], dtype=np.float64)
            a_norm = float(np.linalg.norm(a_cmd_inert))
            b_z_des = a_cmd_inert / max(a_norm, 1e-6)
            b_z_body = R.T @ b_z_des
            e_att = np.array([-b_z_body[1], b_z_body[0], 0.0], dtype=np.float64)
            if b_z_body[2] < 0.0:
                xy_n = float(np.linalg.norm(e_att[0:2]))
                e_att = (e_att / xy_n) if xy_n > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

            thr_des = float(np.clip(a_norm / max(a_max_eff, 1e-6), min_thr, 1.0))
            max_u = 0.12 if not lit else (float(np.clip(0.95 * (tau_auth_accel * thr_des) / 1.5, 0.12, 1.0)) if has_tvc else 0.30)
            tx_cmd = float(np.clip(3.8 * e_att[0] - 3.2 * omega[0], -max_u, max_u))
            ty_cmd = float(np.clip(3.8 * e_att[1] - 3.2 * omega[1], -max_u, max_u))
            wz_err = float(omega[2]) if abs(float(omega[2])) > 0.025 else 0.0
            tz_cmd = float(np.clip(-0.8 * wz_err, -0.25, 0.25))

            u = float(np.clip((thr_des - min_thr) / max(1.0 - min_thr, 1e-6), 0.0, 1.0))
            if is_hs:
                fz_cmd = float(np.clip(-0.5 + 1.5 * u, -0.45, 1.0)) if lit else -1.0
            else:
                fz_cmd = float(np.clip(2.0 * u - 1.0, -1.0, 1.0))
            return np.array([0.0, 0.0, fz_cmd, tx_cmd, ty_cmd, tz_cmd], dtype=np.float32)

        x = arr
        n = x.shape[0]
        r_xy = x[:, 0:2] * 500.0
        agl = np.maximum(x[:, 2] * 1000.0, 0.0)
        v_xy = x[:, 6:8] * 100.0
        vz = x[:, 8] * 100.0

        R = _reconstruct_rot_matrices(x[:, 15:18], x[:, 18:21])
        omega = x[:, 21:24] * 2.0
        stop_margin = x[:, 27]

        g_eff = np.maximum(x[:, 32] * 10.0, 0.1)
        twr_eff = np.maximum(np.expm1(x[:, 33] * 6.0), 0.1)
        a_max_eff = twr_eff * g_eff
        min_thr = np.clip(x[:, 34], 0.0, 0.95)
        tau_auth_accel = np.maximum(x[:, 39] * 5.0, 0.02)
        prev_lit = x[:, 42] > -0.5
        has_tvc = x[:, 48] > 0.5
        mode = np.argmax(x[:, 52:56], axis=1)
        is_hs = mode == 1

        v_target_z = np.where(
            agl > 150.0,
            -22.0,
            np.where(agl >= 15.0, -np.clip(0.14 * agl + 2.0, 3.0, 18.0), -np.clip(0.12 * agl + 0.5, 0.5, 2.5)),
        )
        lit = np.ones(n, dtype=bool)
        if np.any(is_hs):
            hs_lit = np.where(stop_margin > 0.35, False, np.where(stop_margin <= 0.10, True, prev_lit))
            hs_lit = np.where((agl <= 0.25) | ((agl < 0.8) & (vz >= -0.25)), False, hs_lit)
            lit = np.where(is_hs, hs_lit, lit)

        a_z_des = np.clip(g_eff + 1.5 * (v_target_z - vz), min_thr * a_max_eff, a_max_eff)
        a_z_des = np.where(is_hs & (~lit), g_eff, a_z_des)

        a_xy_des = np.where(
            (is_hs & (~lit))[:, None],
            0.0,
            np.clip(-0.04 * r_xy - 0.35 * v_xy, -0.35 * a_z_des[:, None], 0.35 * a_z_des[:, None]),
        )
        a_cmd_inert = np.stack([a_xy_des[:, 0], a_xy_des[:, 1], a_z_des], axis=1)
        a_norm = np.linalg.norm(a_cmd_inert, axis=1)
        b_z_des = a_cmd_inert / np.maximum(a_norm[:, None], 1e-6)

        b_z_des_body = np.einsum("nij,nj->ni", R.swapaxes(1, 2), b_z_des)
        e_att_body = np.cross(np.array([0.0, 0.0, 1.0]), b_z_des_body)
        upside = b_z_des_body[:, 2] < 0.0
        if np.any(upside):
            xy_n = np.linalg.norm(e_att_body[:, 0:2], axis=1, keepdims=True)
            e_up = np.where(xy_n > 1e-6, e_att_body / np.maximum(xy_n, 1e-6), np.array([[1.0, 0.0, 0.0]]))
            e_att_body = np.where(upside[:, None], e_up, e_att_body)

        thr_des = np.clip(a_norm / np.maximum(a_max_eff, 1e-6), min_thr, 1.0)
        max_u = np.where(~lit, 0.12, np.where(has_tvc, np.clip(0.95 * (tau_auth_accel * thr_des) / 1.5, 0.12, 1.0), 0.30))
        tx_cmd = np.clip(3.8 * e_att_body[:, 0] - 3.2 * omega[:, 0], -max_u, max_u)
        ty_cmd = np.clip(3.8 * e_att_body[:, 1] - 3.2 * omega[:, 1], -max_u, max_u)
        wz_err = np.where(np.abs(omega[:, 2]) > 0.025, omega[:, 2], 0.0)
        tz_cmd = np.clip(-0.8 * wz_err, -0.25, 0.25)

        fx_trim = np.zeros(n, dtype=np.float64)
        fy_trim = np.zeros(n, dtype=np.float64)

        u = np.clip((thr_des - min_thr) / np.maximum(1.0 - min_thr, 1e-6), 0.0, 1.0)
        fz_pow = np.clip(2.0 * u - 1.0, -1.0, 1.0)
        fz_hs = np.where(lit, np.clip(-0.5 + 1.5 * u, -0.45, 1.0), -1.0)
        fz_cmd = np.where(is_hs, fz_hs, fz_pow)

        return np.stack([fx_trim, fy_trim, fz_cmd, tx_cmd, ty_cmd, tz_cmd], axis=1).astype(np.float32)

    act = predict
