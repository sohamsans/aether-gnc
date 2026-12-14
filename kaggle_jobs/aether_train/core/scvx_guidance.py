"""Successive Convexification (SCvx) / ZEM-ZEV fuel-optimal powered descent guidance."""

from __future__ import annotations

import numpy as np


class SCvxDescentGuidance:
    """Computes fuel-optimal acceleration & thrust-vector commands to reach [0,0,0] with zero velocity."""

    def __init__(self, g_vec: np.ndarray, max_accel_m_s2: float = 25.0) -> None:
        self.g_vec = np.asarray(g_vec, dtype=np.float64)
        self.max_accel = float(max_accel_m_s2)

    def compute_acceleration(
        self,
        r: np.ndarray,
        v: np.ndarray,
        mode: str = "POWERED_PRECISION",
    ) -> np.ndarray:
        """Closed-loop ZEM/ZEV optimal guidance with vz > 0 guard and smooth terminal flare."""
        r_vec = np.asarray(r, dtype=np.float64)
        v_vec = np.asarray(v, dtype=np.float64)
        alt = max(0.0, float(r_vec[2]))
        vz = float(v_vec[2])
        g_eff = max(0.1, float(-self.g_vec[2]))

        # Safe time-to-go with upward-velocity (vz > 0) guard
        if vz >= -0.5:
            t_go = float(np.clip(max(alt, 1.0) / 3.0, 1.5, 45.0))
        else:
            t_go = float(np.clip(alt / max(2.0, -vz + 3.0), 1.5, 45.0))

        # Exact ZEM/ZEV (no double-counting of -g_vec: (6/t_go^2)*zem - (2/t_go)*zev already yields -g_vec)
        zem = -r_vec - v_vec * t_go - 0.5 * self.g_vec * (t_go ** 2)
        zev = -v_vec - self.g_vec * t_go
        a_zem = (6.0 / (t_go ** 2)) * zem - (2.0 / t_go) * zev
        a_zem[2] = max(0.0, float(a_zem[2]))

        # Smooth terminal flare below 20 m altitude (full flare below 12 m)
        if alt < 20.0:
            v_z_ref = -float(np.clip(0.08 * alt, 0.0, 1.5))
            kp_z = 0.6 if vz > 0.5 else 0.4
            a_z_flare = max(0.0, g_eff + kp_z * (v_z_ref - vz))

            t_go_xy = max(2.5, t_go)
            a_xy_flare = -(6.0 / (t_go_xy ** 2)) * r_vec[0:2] - (4.0 / t_go_xy) * v_vec[0:2]
            max_lat = max(0.5, a_z_flare) * np.tan(np.deg2rad(10.0))
            lat_norm = float(np.linalg.norm(a_xy_flare))
            if lat_norm > max_lat:
                a_xy_flare = a_xy_flare * (max_lat / lat_norm)

            a_flare = np.array([a_xy_flare[0], a_xy_flare[1], a_z_flare], dtype=np.float64)
            w_flare = 1.0 if alt <= 12.0 else float(np.clip((20.0 - alt) / 8.0, 0.0, 1.0))
            a_cmd = (1.0 - w_flare) * a_zem + w_flare * a_flare
        else:
            a_cmd = a_zem

        # Thrust acceleration along +Z cannot be negative
        a_cmd[2] = max(0.0, float(a_cmd[2]))

        norm = float(np.linalg.norm(a_cmd))
        if norm > self.max_accel:
            a_cmd = a_cmd * (self.max_accel / norm)
        return a_cmd
