"""KSP-style modular vehicle assembler: computes mass, shifting CG(t), and Inertia Tensor I(t)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _load_parts_catalog() -> Dict[str, dict]:
    with open(CONFIG_DIR / "parts_catalog.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return {p["id"]: p for p in data["parts"]}


@dataclass
class AssembledVehicle:
    part_ids: List[str]
    total_height_m: float
    dry_mass_kg: float
    propellant_capacity_kg: float
    rcs_capacity_kg: float
    max_thrust_n: float
    min_throttle: float
    isp_vac_s: float
    isp_sl_s: float
    gimbal_deg: float
    slew_rate_deg_s: float
    num_engines: int
    cluster_radius_m: float
    fin_area_m2: float
    nozzle_z_m: float
    actuator_mask: List[int]  # [has_tvc, has_rcs, has_diff_throttle, has_grid_fins]
    warnings: List[str]
    part_stations: List[dict]
    diameter_m: float = 2.4
    frontal_area_m2: float = math.pi * 1.2 * 1.2
    nozzle_exit_area_m2: float = 0.0
    cd_base: float = 0.45
    z_cp_ascent_m: float = 0.0
    z_cp_descent_m: float = 0.0
    tvc_lever_arm_m: float = 1.0

    def mass_properties(self, prop_alpha: float = 1.0, rcs_alpha: float = 1.0) -> Tuple[float, float, np.ndarray]:
        """Return (total_mass_kg, z_cg_m, inertia_tensor_3x3) at fill fractions."""
        prop_alpha = float(np.clip(prop_alpha, 0.0, 1.0))
        rcs_alpha = float(np.clip(rcs_alpha, 0.0, 1.0))

        total_mass = 0.0
        weighted_z = 0.0
        masses_and_stations = []

        for st in self.part_stations:
            m = st["dry_mass_kg"] + prop_alpha * st["prop_kg"] + rcs_alpha * st["rcs_kg"]
            total_mass += m
            weighted_z += m * st["z_center_m"]
            masses_and_stations.append((m, st["z_center_m"], st["radius_m"], st["height_m"]))

        z_cg = weighted_z / max(total_mass, 1e-6)

        ixx = 0.0
        iyy = 0.0
        izz = 0.0
        for m, z_c, r, h in masses_and_stations:
            # Solid cylinder approximation + parallel-axis theorem
            i_local_xy = (1.0 / 12.0) * m * (3.0 * r * r + h * h)
            i_local_z = 0.5 * m * r * r
            dz = z_c - z_cg
            ixx += i_local_xy + m * dz * dz
            iyy += i_local_xy + m * dz * dz
            izz += i_local_z

        inertia = np.diag([max(ixx, 10.0), max(iyy, 10.0), max(izz, 5.0)])
        return float(total_mass), float(z_cg), inertia

    def stability_margin_calibers(self, prop_alpha: float = 1.0) -> Tuple[float, float]:
        """Return (z_cp_m, static_margin_calibers) using Barrowman-style station weighting."""
        _, z_cg, _ = self.mass_properties(prop_alpha, 1.0)
        # Nosecone & grid fins dominate CP; fins shift CP aft (toward z=0)
        has_fins = bool(self.actuator_mask[3])
        z_cp = self.z_cp_ascent_m if self.z_cp_ascent_m > 0.0 else (0.28 if has_fins else 0.42) * self.total_height_m
        max_d = max((st["radius_m"] * 2.0 for st in self.part_stations), default=2.2)
        margin = (z_cg - z_cp) / max(max_d, 0.1)
        return float(z_cp), float(margin)


class VehicleAssembler:
    """Stacks KSP-style parts from bottom (z=0) to top and computes invariants."""

    def __init__(self) -> None:
        self.catalog = _load_parts_catalog()

    def assemble(self, part_ids: List[str], payload_mass_kg: float = 1000.0) -> AssembledVehicle:
        if not part_ids:
            raise ValueError("Vehicle must contain at least one part.")

        z_cursor = 0.0
        part_stations: List[dict] = []
        dry_mass = 0.0
        prop_cap = 0.0
        rcs_cap = 0.0
        max_thrust = 0.0
        weighted_isp_vac = 0.0
        weighted_isp_sl = 0.0
        weighted_min_thr = 0.0
        weighted_nozzle_z = 0.0
        total_nozzle_area = 0.0
        engine_count = 0
        min_throttle = 0.25
        isp_vac = 350.0
        isp_sl = 310.0
        gimbal_deg = 0.0
        slew_rate = 40.0
        num_engines = 1
        cluster_radius = 0.0
        fin_area = 0.0
        nozzle_z = 0.0
        max_diameter = 0.0
        struct_cds: List[float] = []
        cd_delta = 0.0

        has_tvc = 0
        has_rcs = 0
        has_diff_throttle = 0
        has_grid_fins = 0

        # Stack from bottom (last in list) to top (first in list)
        for pid in reversed(part_ids):
            if pid not in self.catalog:
                raise ValueError(f"Unknown part id: {pid}")
            p = self.catalog[pid]
            h = float(p["height_m"])
            diam = float(p["diameter_m"])
            r = 0.5 * diam
            max_diameter = max(max_diameter, diam)
            m_dry = float(p["dry_mass_kg"])
            if p["category"] == "payload_bay":
                m_dry += payload_mass_kg

            p_cap = float(p.get("propellant_capacity_kg", 0.0))
            r_cap = float(p.get("rcs_capacity_kg", 0.0))

            z_center = z_cursor + 0.5 * h
            part_stations.append(
                {
                    "id": pid,
                    "category": p["category"],
                    "dry_mass_kg": m_dry,
                    "prop_kg": p_cap,
                    "rcs_kg": r_cap,
                    "z_center_m": z_center,
                    "height_m": h,
                    "radius_m": r,
                }
            )

            dry_mass += m_dry
            prop_cap += p_cap
            rcs_cap += r_cap

            if p["category"] in ("nosecone", "payload_bay", "tank") and "cd_base" in p:
                struct_cds.append(float(p["cd_base"]))
            elif p["category"] in ("grid_fin", "landing_leg") and "cd_base" in p:
                cd_delta += float(p["cd_base"])

            if p["category"] == "engine":
                t_p = float(p["max_thrust_n"])
                max_thrust += t_p
                weighted_isp_vac += t_p * float(p["isp_vac_s"])
                weighted_isp_sl += t_p * float(p["isp_sl_s"])
                weighted_min_thr += t_p * float(p.get("min_throttle", 0.25))
                weighted_nozzle_z += t_p * z_cursor
                total_nozzle_area += float(p.get("nozzle_exit_area_m2", 0.45))
                engine_count += int(p.get("num_engines", 1))
                if float(p.get("gimbal_deg", 0.0)) > 0.0:
                    has_tvc = 1
                    gimbal_deg = max(gimbal_deg, float(p["gimbal_deg"]))
                if int(p.get("num_engines", 1)) >= 3:
                    has_diff_throttle = 1
                    cluster_radius = float(p.get("cluster_radius_m", 0.75))
            elif p["category"] == "tvc":
                has_tvc = 1
                gimbal_deg = max(gimbal_deg, float(p.get("gimbal_deg", 8.0)))
                slew_rate = float(p.get("slew_rate_deg_s", 40.0))
            elif p["category"] == "rcs_pod":
                has_rcs = 1
            elif p["category"] == "grid_fin":
                has_grid_fins = 1
                fin_area += float(p.get("fin_area_m2", 1.4))

            z_cursor += h

        if max_thrust > 0.0:
            min_throttle = weighted_min_thr / max_thrust
            isp_vac = weighted_isp_vac / max_thrust
            isp_sl = weighted_isp_sl / max_thrust
            nozzle_z = weighted_nozzle_z / max_thrust
        if engine_count > 0:
            num_engines = engine_count

        diameter_m = max(max_diameter, 0.1)
        frontal_area_m2 = math.pi * (0.5 * diameter_m) ** 2
        cd_base = (float(np.mean(struct_cds)) if struct_cds else 0.45) + cd_delta
        total_height_m = round(z_cursor, 3)
        z_cp_ascent_m = (0.28 if has_grid_fins else 0.42) * total_height_m
        z_cp_descent_m = (0.85 if has_grid_fins else 0.58) * total_height_m

        warnings: List[str] = []
        if has_tvc and not has_rcs and num_engines == 1:
            warnings.append("Single-engine TVC without RCS lacks roll control authority.")
        if max_thrust <= 0.0:
            warnings.append("Vehicle has no main engine attached.")

        vehicle = AssembledVehicle(
            part_ids=part_ids,
            total_height_m=total_height_m,
            dry_mass_kg=round(dry_mass, 2),
            propellant_capacity_kg=round(prop_cap, 2),
            rcs_capacity_kg=round(rcs_cap, 2),
            max_thrust_n=round(max_thrust, 2),
            min_throttle=min_throttle,
            isp_vac_s=isp_vac,
            isp_sl_s=isp_sl,
            gimbal_deg=gimbal_deg,
            slew_rate_deg_s=slew_rate,
            num_engines=num_engines,
            cluster_radius_m=cluster_radius,
            fin_area_m2=fin_area,
            nozzle_z_m=nozzle_z,
            actuator_mask=[has_tvc, has_rcs, has_diff_throttle, has_grid_fins],
            warnings=warnings,
            part_stations=part_stations,
            diameter_m=diameter_m,
            frontal_area_m2=frontal_area_m2,
            nozzle_exit_area_m2=total_nozzle_area,
            cd_base=cd_base,
            z_cp_ascent_m=z_cp_ascent_m,
            z_cp_descent_m=z_cp_descent_m,
            tvc_lever_arm_m=1.0,
        )
        _, z_cg_wet, _ = vehicle.mass_properties(1.0, 1.0)
        vehicle.tvc_lever_arm_m = max(0.5, z_cg_wet - nozzle_z)
        return vehicle
