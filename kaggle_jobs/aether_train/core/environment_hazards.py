"""Planetary environment, atmospheric density, wind gusts, and terrain elevation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@dataclass
class EnvConfig:
    body: str = "Moon"
    gravity_scale: float = 1.0
    wind_base_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gust_scale: float = 0.0
    wind_shear_alpha: float = 0.14
    cd_scale: float = 1.0
    rho_scale: float = 1.0
    terrain_amp_m: float = 0.0
    terrain_seed: int = 0
    tau_gust_s: float = 3.0
    sigma_gust_m_s: float = 2.0


class EnvironmentHazards:
    """Provides gravity, atmospheric density, wind disturbances, and terrain height."""

    def __init__(
        self,
        body_name: str = "Moon",
        config: Optional[EnvConfig] = None,
        seed: int = 42,
    ) -> None:
        with open(CONFIG_DIR / "celestial_bodies.json", "r", encoding="utf-8") as f:
            self._bodies = json.load(f)

        if config is None:
            cfg = EnvConfig(body=body_name)
        else:
            if body_name != "Moon" and config.body == "Moon":
                target_body = body_name
            else:
                target_body = config.body
            cfg = replace(config, body=target_body)

        self._seed = seed
        self.rng = np.random.default_rng(seed)
        self._gust_unit = np.zeros(3, dtype=np.float64)
        self._terrain_phase_x = 0.0
        self._terrain_phase_y = 0.0
        self._apply_config(cfg)

    def _apply_config(self, cfg: EnvConfig) -> None:
        if cfg.body not in self._bodies:
            raise ValueError(f"Unknown body: {cfg.body}")
        self.config = cfg
        self.body_name = cfg.body
        self.body = self._bodies[cfg.body]
        self.g0 = float(self.body["g0"])
        self.radius_m = float(self.body.get("radius_m", 1737400.0))
        self.has_atmosphere = bool(self.body["has_atmosphere"])
        self.surface_pressure_pa = float(self.body.get("surface_pressure_pa", 0.0))
        self.rho0 = float(self.body["surface_density_kg_m3"])
        self.scale_height = float(self.body["scale_height_m"])
        self.gas_constant = float(self.body.get("gas_constant_j_kg_k", 287.05 if self.has_atmosphere else 0.0))
        self.surface_temp_k = float(self.body.get("surface_temp_k", 288.15 if self.has_atmosphere else 100.0))
        self.gamma = float(self.body.get("gamma", 1.40))
        t_rng = np.random.default_rng(int(self.config.terrain_seed))
        self._terrain_phase_x = float(t_rng.uniform(0.0, 2.0 * math.pi))
        self._terrain_phase_y = float(t_rng.uniform(0.0, 2.0 * math.pi))

    def reset(
        self,
        seed: Optional[int] = None,
        config: Optional[EnvConfig] = None,
    ) -> None:
        if seed is not None:
            self._seed = seed
            self.rng = np.random.default_rng(seed)
        self._gust_unit = np.zeros(3, dtype=np.float64)
        cfg = self.config if config is None else config
        self._apply_config(cfg)

    def gravity_vec(self, altitude_m: float = 0.0) -> np.ndarray:
        alt = max(0.0, float(altitude_m))
        r_ratio = self.radius_m / (self.radius_m + alt)
        g_eff = self.g0 * float(self.config.gravity_scale) * (r_ratio * r_ratio)
        return np.array([0.0, 0.0, -g_eff], dtype=np.float64)

    def _base_density(self, altitude_m: float) -> float:
        if not self.has_atmosphere:
            return 0.0
        alt = max(0.0, float(altitude_m))
        if self.body_name == "Earth":
            # Multi-layer US Standard 1976 approximation (troposphere + stratosphere + mesosphere)
            if alt <= 11000.0:
                return 1.225 * ((1.0 - 2.25577e-5 * alt) ** 4.25588)
            if alt <= 25000.0:
                return 0.36391 * math.exp(-(alt - 11000.0) / 6341.62)
            return 0.04008 * math.exp(-(alt - 25000.0) / 7200.0)
        return self.rho0 * math.exp(-alt / max(self.scale_height, 1.0))

    def atmospheric_density(self, altitude_m: float) -> float:
        rho_scale = max(0.0, float(self.config.rho_scale))
        if not self.has_atmosphere or rho_scale <= 0.0:
            return 0.0
        return self._base_density(altitude_m) * rho_scale

    def atmosphere_density(self, altitude_m: float) -> float:
        return self.atmospheric_density(altitude_m)

    def pressure_pa(self, altitude_m: float = 0.0) -> float:
        rho_scale = max(0.0, float(self.config.rho_scale))
        if not self.has_atmosphere or self.rho0 <= 0.0 or rho_scale <= 0.0:
            return 0.0
        rho_scaled = self.atmospheric_density(altitude_m)
        return (self.surface_pressure_pa * rho_scale) * (rho_scaled / (self.rho0 * rho_scale))

    def speed_of_sound(self, altitude_m: float = 0.0) -> float:
        if not self.has_atmosphere or self.gas_constant <= 0.0 or self.gamma <= 0.0:
            return 340.0
        alt = max(0.0, float(altitude_m))
        if self.body_name == "Earth":
            t_eff = max(216.65, self.surface_temp_k - 0.0065 * min(alt, 11000.0))
        else:
            t_eff = self.surface_temp_k
        return float(max(50.0, math.sqrt(self.gamma * self.gas_constant * t_eff)))

    def terrain_elevation(self, x_m: float, y_m: float) -> float:
        """Smooth synthetic DEM crater/ridge field (0 m at landing pad (0,0))."""
        amp = float(self.config.terrain_amp_m)
        if amp <= 0.0:
            return 0.0
        r2 = x_m * x_m + y_m * y_m
        if r2 < 25.0:
            return 0.0
        return amp * math.sin(0.02 * x_m + self._terrain_phase_x) * math.cos(0.02 * y_m + self._terrain_phase_y)

    def step_wind(self, dt: float) -> np.ndarray:
        """Advance OU gust vector once per outer simulation step dt."""
        if not self.has_atmosphere:
            self._gust_unit = np.zeros(3, dtype=np.float64)
            return np.zeros(3, dtype=np.float64)
        if dt <= 0.0:
            return self._gust_unit * float(self.config.gust_scale)
        tau = max(float(self.config.tau_gust_s), 1e-3)
        sigma = max(0.0, float(self.config.sigma_gust_m_s))
        decay = math.exp(-dt / tau)
        diff_std = math.sqrt(max(0.0, 1.0 - decay * decay)) * sigma
        noise = self.rng.normal(0.0, 1.0, size=3)
        noise[2] *= 0.2
        self._gust_unit = decay * self._gust_unit + diff_std * noise
        return self._gust_unit * float(self.config.gust_scale)

    def wind_velocity(
        self,
        r_or_alt: Union[np.ndarray, float],
        t: float = 0.0,
        gust_scale: Optional[float] = None,
    ) -> np.ndarray:
        """Pure/deterministic wind evaluation safe inside RK4 substeps."""
        if not self.has_atmosphere:
            return np.zeros(3, dtype=np.float64)
        z = float(r_or_alt[2]) if np.ndim(r_or_alt) > 0 else float(r_or_alt)
        alpha = float(self.config.wind_shear_alpha)
        shear = float(np.clip((max(z, 1.0) / 100.0) ** alpha, 0.5, 2.0))
        base = np.asarray(self.config.wind_base_vec, dtype=np.float64) * shear
        g_scale = float(self.config.gust_scale) if gust_scale is None else float(gust_scale)
        gust = self._gust_unit * g_scale
        return base + gust
