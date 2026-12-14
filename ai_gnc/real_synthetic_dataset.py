"""Fuses planetary terrain/atmosphere profiles with synthetic domain-randomized KSP rocket states."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def generate_morphology_dataset(n_samples: int = 4096, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (X: N x 24, Y_teacher: N x 6) pairs for Teacher/Student training on Kaggle."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 24), dtype=np.float32)

    # [dx, dy, dz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz, fuel_frac, rcs_frac, mass_norm, tw_ratio, Ixx, Iyy, Izz, l_cg, rho_atm, mask0..3]
    X[:, 0:2] = rng.uniform(-150.0, 150.0, size=(n_samples, 2)) / 500.0
    X[:, 2] = rng.uniform(5.0, 800.0, size=n_samples) / 1000.0
    X[:, 3:5] = rng.uniform(-25.0, 25.0, size=(n_samples, 2)) / 100.0
    X[:, 5] = rng.uniform(-65.0, -0.5, size=n_samples) / 100.0

    # Near-upright attitude with perturbations
    q_xyz = rng.normal(0.0, 0.08, size=(n_samples, 3))
    q_w = np.sqrt(np.clip(1.0 - np.sum(q_xyz ** 2, axis=1, keepdims=True), 0.01, 1.0))
    X[:, 6:9] = q_xyz
    X[:, 9:10] = q_w
    X[:, 10:13] = rng.normal(0.0, 0.15, size=(n_samples, 3))
    X[:, 13] = rng.uniform(0.05, 1.0, size=n_samples)
    X[:, 14] = rng.uniform(0.1, 1.0, size=n_samples)
    X[:, 15] = rng.uniform(0.3, 1.5, size=n_samples)
    X[:, 16] = rng.uniform(1.2, 3.5, size=n_samples) / 5.0
    X[:, 17:20] = rng.uniform(0.2, 1.2, size=(n_samples, 3))
    X[:, 20] = rng.uniform(0.2, 0.8, size=n_samples)
    X[:, 21] = rng.uniform(0.0, 1.0, size=n_samples)
    X[:, 22:24] = rng.integers(0, 2, size=(n_samples, 2)).astype(np.float32)

    # Analytic optimal PD/ZEM-ZEV guidance target wrench
    kp_pos, kd_vel = 0.8, 1.4
    fx = np.clip(-kp_pos * X[:, 0] - kd_vel * X[:, 3], -1.0, 1.0)
    fy = np.clip(-kp_pos * X[:, 1] - kd_vel * X[:, 4], -1.0, 1.0)
    fz = np.clip(0.55 - 0.9 * X[:, 5] - 0.3 * X[:, 2], 0.15, 1.0)
    tx = np.clip(-1.5 * X[:, 6] - 0.8 * X[:, 10], -1.0, 1.0)
    ty = np.clip(-1.5 * X[:, 7] - 0.8 * X[:, 11], -1.0, 1.0)
    tz = np.clip(-1.2 * X[:, 8] - 0.6 * X[:, 12], -1.0, 1.0)

    Y = np.stack([fx, fy, fz, tx, ty, tz], axis=1).astype(np.float32)
    return X, Y
