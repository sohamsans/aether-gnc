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
        x = arr[None, :] if single else arr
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
        prev_lit = x[:, 42] > -0.5
        mode = np.argmax(x[:, 52:56], axis=1)
        is_hs = mode == 1

        # 3-phase vertical FSM: BRAKE (agl > 150) -> GLIDE (15 <= agl <= 150) -> TERMINAL_FLARE (< 15)
        v_target_z = np.where(
            agl > 150.0,
            -22.0,
            np.where(agl >= 15.0, -np.clip(0.14 * agl + 2.0, 3.0, 18.0), -np.clip(0.12 * agl + 0.5, 0.5, 2.5)),
        )
        lit = np.ones(n, dtype=bool)
        if np.any(is_hs):
            hs_lit = np.where(stop_margin > 0.35, False, np.where(stop_margin <= 0.10, True, prev_lit))
            hs_lit = np.where((agl <= 0.22) | ((agl < 1.2) & (vz >= -0.35)), False, hs_lit)
            lit = np.where(is_hs, hs_lit, lit)

        a_z_des = np.clip(g_eff + 1.2 * (v_target_z - vz), min_thr * a_max_eff, a_max_eff)
        a_z_des = np.where(is_hs & (~lit), g_eff, a_z_des)

        # Cascade lateral PID -> desired tilt vector
        a_xy_des = np.clip(-0.04 * r_xy - 0.35 * v_xy, -0.35 * a_z_des[:, None], 0.35 * a_z_des[:, None])
        a_cmd_inert = np.stack([a_xy_des[:, 0], a_xy_des[:, 1], a_z_des], axis=1)
        a_norm = np.linalg.norm(a_cmd_inert, axis=1)
        b_z_des = a_cmd_inert / np.maximum(a_norm[:, None], 1e-6)

        b_z_des_body = np.einsum("nij,nj->ni", R.swapaxes(1, 2), b_z_des)
        e_att_body = np.cross(np.array([0.0, 0.0, 1.0]), b_z_des_body)

        tx_cmd = np.clip(3.8 * e_att_body[:, 0] - 3.2 * omega[:, 0], -1.0, 1.0)
        ty_cmd = np.clip(3.8 * e_att_body[:, 1] - 3.2 * omega[:, 1], -1.0, 1.0)
        wz_err = np.where(np.abs(omega[:, 2]) > 0.02, omega[:, 2], 0.0)
        tz_cmd = np.clip(-1.5 * wz_err, -1.0, 1.0)

        fx_trim = np.zeros(n, dtype=np.float64)
        fy_trim = np.zeros(n, dtype=np.float64)

        thr_des = np.clip(a_norm / np.maximum(a_max_eff, 1e-6), min_thr, 1.0)
        u = np.clip((thr_des - min_thr) / np.maximum(1.0 - min_thr, 1e-6), 0.0, 1.0)
        fz_pow = np.clip(2.0 * u - 1.0, -1.0, 1.0)
        fz_hs = np.where(lit, np.clip(-0.5 + 1.5 * u, -0.45, 1.0), -1.0)
        fz_cmd = np.where(is_hs, fz_hs, fz_pow)

        out = np.stack([fx_trim, fy_trim, fz_cmd, tx_cmd, ty_cmd, tz_cmd], axis=1).astype(np.float32)
        return out[0] if single else out

    act = predict
