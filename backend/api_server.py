"""Lightweight FastAPI + 60 Hz WebSocket simulation server."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from actuators.aero_grid_fins import AeroGridFinsActuator
from actuators.base_actuator import ControlAllocator
from actuators.cold_gas_rcs import ColdGasRCSActuator
from actuators.differential_throttle import DifferentialThrottleActuator
from actuators.tvc_gimbal import TVCGimbalActuator
from ai_gnc.embedded_inference import EmbeddedFlightController
from ai_gnc.pinn_teacher import TFCGuidanceTeacher
from core.dynamics_6dof import Dynamics6DOF, SimState6DOF
from core.environment_hazards import EnvironmentHazards
from core.mission_spec_solver import MissionSpecRequest, MissionSpecSolver
from core.stk_astrodynamics import STKAstrodynamics
from core.vehicle_assembler import VehicleAssembler

app = FastAPI(title="AETHER-GNC Mission Control API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

solver = MissionSpecSolver()
stk = STKAstrodynamics()
assembler = VehicleAssembler()
teacher = TFCGuidanceTeacher()
onnx_path = Path(__file__).resolve().parent.parent / "artifacts" / "flight_student.onnx"
flight_ctrl = EmbeddedFlightController(onnx_path) if onnx_path.exists() else teacher


class MissionSizingPayload(BaseModel):
    target_body: str = "Moon"
    payload_mass_kg: float = 1200.0
    payload_volume_m3: float = 4.0
    propellant_id: str = "LOX_LCH4"
    material_id: str = "CARBON_CARBON_TPS"
    contingency_fraction: float = 0.10
    weather_severity: float = 0.2
    debris_density_factor: float = 0.2


class AssemblePayload(BaseModel):
    part_ids: List[str]
    payload_mass_kg: float = 1200.0


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "AETHER-GNC"}


@app.get("/api/parts")
def get_parts() -> dict:
    return {"parts": list(assembler.catalog.values())}


@app.get("/api/bodies")
def get_bodies() -> dict:
    return {"bodies": solver.bodies}


@app.post("/api/mission/size")
def size_mission(payload: MissionSizingPayload) -> dict:
    req = MissionSpecRequest(**payload.model_dump())
    return asdict(solver.solve(req))


@app.get("/api/stk/transfer")
def plan_transfer(origin: str = "Earth", destination: str = "Mars", debris_avoid_km: float = 420.0) -> dict:
    return asdict(stk.solve_transfer(origin, destination, debris_avoid_km))


@app.post("/api/vehicle/assemble")
def assemble_vehicle(payload: AssemblePayload) -> dict:
    v = assembler.assemble(payload.part_ids, payload.payload_mass_kg)
    m_wet, z_cg, inertia = v.mass_properties(1.0, 1.0)
    return {
        "total_height_m": v.total_height_m,
        "wet_mass_kg": round(m_wet, 2),
        "dry_mass_kg": v.dry_mass_kg,
        "z_cg_m": round(z_cg, 3),
        "inertia_diag": np.diag(inertia).round(2).tolist(),
        "actuator_mask": v.actuator_mask,
        "warnings": v.warnings,
    }


@app.websocket("/ws/sim")
async def sim_stream(ws: WebSocket) -> None:
    await ws.accept()
    try:
        cfg = await ws.receive_json()
        body = cfg.get("target_body", "Moon")
        part_ids = cfg.get("part_ids", ["nosecone_aero", "payload_bay_std", "tank_cryo_med", "rcs_pod_n2", "tvc_actuator_2axis", "engine_methalox_tvc", "landing_legs_quad"])
        v = assembler.assemble(part_ids, float(cfg.get("payload_mass_kg", 1200.0)))
        env = EnvironmentHazards(body)
        dyn = Dynamics6DOF(v, env)

        acts = []
        if v.actuator_mask[0]:
            acts.append(TVCGimbalActuator(v.max_thrust_n, v.min_throttle, v.isp_vac_s, v.gimbal_deg, v.slew_rate_deg_s))
        if v.actuator_mask[1]:
            acts.append(ColdGasRCSActuator())
        if v.actuator_mask[2]:
            acts.append(DifferentialThrottleActuator(v.max_thrust_n, v.min_throttle, v.isp_vac_s, v.cluster_radius_m))
        if v.actuator_mask[3]:
            acts.append(AeroGridFinsActuator(v.fin_area_m2))
        allocator = ControlAllocator(acts)

        state = SimState6DOF(
            r=np.array([45.0, -30.0, 420.0], dtype=np.float64),
            v=np.array([-4.0, 3.0, -28.0], dtype=np.float64),
            q=np.array([0.02, -0.02, 0.0, 0.9996], dtype=np.float64),
            omega=np.zeros(3, dtype=np.float64),
            m_prop=v.propellant_capacity_kg,
            m_rcs=v.rcs_capacity_kg,
        )

        dt = 0.02
        for step in range(900):
            if state.r[2] <= 0.1 and abs(state.v[2]) < 1.5:
                break
            prop_a = state.m_prop / max(v.propellant_capacity_kg, 1e-6)
            rcs_a = state.m_rcs / max(v.rcs_capacity_kg, 1e-6)
            mass, z_cg, inertia = v.mass_properties(prop_a, rcs_a)
            rho = env.atmospheric_density(state.r[2])
            obs = np.zeros(24, dtype=np.float32)
            obs[0:2] = state.r[0:2] / 500.0
            obs[2] = state.r[2] / 1000.0
            obs[3:6] = state.v / 100.0
            obs[6:10] = state.q
            obs[10:13] = state.omega
            obs[13] = prop_a
            obs[14] = rcs_a
            obs[15] = mass / 15000.0
            obs[16] = v.max_thrust_n / max(mass * env.g0, 1.0) / 5.0
            obs[17:20] = np.diag(inertia) / 50000.0
            obs[20] = z_cg / 15.0
            obs[21] = rho
            obs[22:24] = v.actuator_mask[0:2]

            w_norm = flight_ctrl.predict(obs)
            desired_wrench = np.array([
                w_norm[0] * v.max_thrust_n * 0.25,
                w_norm[1] * v.max_thrust_n * 0.25,
                max(0.15, w_norm[2]) * v.max_thrust_n,
                w_norm[3] * 12000.0,
                w_norm[4] * 12000.0,
                w_norm[5] * 6000.0,
            ], dtype=np.float64)

            ctx = {
                "z_cg_m": z_cg,
                "nozzle_z_m": v.nozzle_z_m,
                "total_height_m": v.total_height_m,
                "m_prop": state.m_prop,
                "m_rcs": state.m_rcs,
                "rho_atm": rho,
                "speed_m_s": float(np.linalg.norm(state.v)),
            }
            f_b, tau_b, dm_m, dm_r, _ = allocator.allocate_and_apply(desired_wrench, ctx, dt)
            state = dyn.step(state, f_b, tau_b, dm_m, dm_r, dt=dt)

            q_dyn = 0.5 * rho * float(np.dot(state.v, state.v))
            await ws.send_json({
                "t": round(step * dt, 2),
                "r": state.r.round(2).tolist(),
                "v": state.v.round(2).tolist(),
                "q": state.q.round(4).tolist(),
                "throttle": round(float(np.clip(f_b[2] / max(v.max_thrust_n, 1.0), 0.0, 1.0)), 3),
                "q_kpa": round(q_dyn / 1000.0, 2),
                "fuel_pct": round(100.0 * state.m_prop / max(v.propellant_capacity_kg, 1e-6), 1),
                "rcs_pct": round(100.0 * state.m_rcs / max(v.rcs_capacity_kg, 1e-6), 1),
            })
            await asyncio.sleep(0.016)
    except WebSocketDisconnect:
        pass


frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
