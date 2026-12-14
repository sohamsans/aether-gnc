"""Mission specification & rocket propulsion sizing solver."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
G0 = 9.80665


def _load_json(name: str) -> dict:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class MissionSpecRequest:
    target_body: str = "Moon"
    landing_lat: float = 0.0
    landing_lon: float = 0.0
    payload_mass_kg: float = 1200.0
    payload_volume_m3: float = 4.0
    propellant_id: str = "LOX_LCH4"
    material_id: str = "CARBON_CARBON_TPS"
    contingency_fraction: float = 0.10
    weather_severity: float = 0.2
    debris_density_factor: float = 0.2


@dataclass
class MissionSpecResult:
    target_body: str
    delta_v_total_m_s: float
    delta_v_descent_m_s: float
    wet_mass_kg: float
    dry_mass_kg: float
    propellant_mass_kg: float
    contingency_fuel_kg: float
    tank_volume_m3: float
    required_thrust_n: float
    peak_q_pa: float
    stagnation_temp_k: float
    warnings: List[str] = field(default_factory=list)
    recommended_parts_list: List[str] = field(default_factory=list)


class MissionSpecSolver:
    """Sizes propellant, tanks, thrust, and thermal/structural margins."""

    def __init__(self) -> None:
        self.bodies = _load_json("celestial_bodies.json")
        self.propellants = _load_json("propellants.json")
        self.materials = _load_json("materials.json")

    def solve(self, req: MissionSpecRequest) -> MissionSpecResult:
        if req.target_body not in self.bodies:
            raise ValueError(f"Unknown target body: {req.target_body}")
        if req.propellant_id not in self.propellants:
            raise ValueError(f"Unknown propellant: {req.propellant_id}")
        if req.material_id not in self.materials:
            raise ValueError(f"Unknown material: {req.material_id}")

        body = self.bodies[req.target_body]
        prop = self.propellants[req.propellant_id]
        mat = self.materials[req.material_id]

        dv_transfer = float(body["transfer_dv_m_s"])
        dv_capture = float(body["capture_dv_m_s"])
        dv_deorbit = 120.0
        dv_descent_base = float(body["descent_dv_m_s"])
        dv_descent = dv_descent_base * (1.0 + req.contingency_fraction + 0.08 * req.weather_severity)
        dv_debris = 45.0 * req.debris_density_factor

        # For powered descent sizing, use descent + deorbit + contingency
        dv_lander = dv_deorbit + dv_descent + dv_debris
        dv_total = dv_transfer + dv_capture + dv_lander

        ve = float(prop["isp_vac_s"]) * G0
        eps = float(mat["inert_mass_fraction"])

        # Inverse Tsiolkovsky with structural inert mass fraction eps:
        # m_wet / m_dry = exp(dv / ve); m_dry = m_pay + eps * m_prop
        mass_ratio = math.exp(dv_lander / ve)
        # m_prop = (m_pay * (mass_ratio - 1)) / (1 - eps * (mass_ratio - 1))
        denom = 1.0 - eps * (mass_ratio - 1.0)
        if denom <= 0.05:
            denom = 0.05
        m_prop = (req.payload_mass_kg * (mass_ratio - 1.0)) / denom
        m_dry = req.payload_mass_kg + eps * m_prop
        m_wet = m_dry + m_prop

        contingency_fuel_kg = m_prop * (req.contingency_fraction / (1.0 + req.contingency_fraction))
        tank_volume_m3 = m_prop / float(prop["bulk_density_kg_m3"])

        # Enforce safe terminal T/W >= 1.8 on target body
        g_body = float(body["g0"])
        required_thrust_n = max(1.8 * m_wet * g_body, 1.35 * m_wet * G0 * 0.25)

        # Estimate Max-Q and Sutton-Graves stagnation temperature during entry
        rho_surf = float(body["surface_density_kg_m3"])
        v_entry = dv_descent_base * 1.15
        peak_q_pa = 0.5 * (rho_surf * 0.35) * (v_entry * 0.45) ** 2 if body["has_atmosphere"] else 0.0
        k_sg = float(body["sutton_graves_k"])
        q_dot = k_sg * math.sqrt(max(rho_surf * 0.2, 1e-9) / 1.1) * (v_entry ** 3) if body["has_atmosphere"] else 0.0
        # Stefan-Boltzmann radiative equilibrium estimate
        stagnation_temp_k = (q_dot / 5.670374e-8) ** 0.25 if q_dot > 0 else 290.0

        warnings: List[str] = []
        if peak_q_pa > float(mat["max_q_pa"]):
            warnings.append(
                f"Max-Q ({peak_q_pa/1000:.1f} kPa) exceeds {mat['name']} limit ({mat['max_q_pa']/1000:.1f} kPa)."
            )
        if stagnation_temp_k > float(mat["max_temp_k"]):
            warnings.append(
                f"Entry stagnation temp ({stagnation_temp_k:.0f} K) exceeds {mat['name']} limit ({mat['max_temp_k']:.0f} K)."
            )

        recommended = [
            "nosecone_aero",
            "payload_bay_std",
            "tank_cryo_large" if m_prop > 9000.0 else "tank_cryo_med",
            "rcs_pod_n2",
            "tvc_actuator_2axis",
            "engine_methalox_tvc",
            "landing_legs_quad",
        ]
        if body["has_atmosphere"]:
            recommended.insert(2, "grid_fin_ti")

        return MissionSpecResult(
            target_body=req.target_body,
            delta_v_total_m_s=round(dv_total, 2),
            delta_v_descent_m_s=round(dv_lander, 2),
            wet_mass_kg=round(m_wet, 2),
            dry_mass_kg=round(m_dry, 2),
            propellant_mass_kg=round(m_prop, 2),
            contingency_fuel_kg=round(contingency_fuel_kg, 2),
            tank_volume_m3=round(tank_volume_m3, 3),
            required_thrust_n=round(required_thrust_n, 2),
            peak_q_pa=round(peak_q_pa, 2),
            stagnation_temp_k=round(stagnation_temp_k, 1),
            warnings=warnings,
            recommended_parts_list=recommended,
        )
