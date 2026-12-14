"""Phase 1 Gate Check: Tsiolkovsky propellant conservation & quaternion norm preservation."""

import numpy as np
from core.dynamics_6dof import Dynamics6DOF, SimState6DOF
from core.environment_hazards import EnvironmentHazards
from core.mission_spec_solver import MissionSpecRequest, MissionSpecSolver
from core.vehicle_assembler import VehicleAssembler


def test_mission_spec_solver_and_tsiolkovsky() -> None:
    solver = MissionSpecSolver()
    res = solver.solve(MissionSpecRequest(target_body="Moon", payload_mass_kg=1200.0))
    assert res.wet_mass_kg > res.dry_mass_kg > 1200.0
    assert res.propellant_mass_kg > 0.0
    assert "engine_methalox_tvc" in res.recommended_parts_list


def test_6dof_mass_conservation_and_quaternion_norm() -> None:
    assembler = VehicleAssembler()
    v = assembler.assemble(["nosecone_aero", "payload_bay_std", "tank_cryo_med", "engine_methalox_tvc"])
    env = EnvironmentHazards("Moon")
    dyn = Dynamics6DOF(v, env)

    state = SimState6DOF(
        r=np.array([0.0, 0.0, 500.0]),
        v=np.array([0.0, 0.0, -20.0]),
        q=np.array([0.05, -0.03, 0.01, 0.9982]),
        omega=np.array([0.1, -0.05, 0.02]),
        m_prop=v.propellant_capacity_kg,
        m_rcs=v.rcs_capacity_kg,
    )
    mdot = 40.0
    dt = 0.02
    for _ in range(50):
        state = dyn.step(state, np.array([0.0, 0.0, 120000.0]), np.array([10.0, -5.0, 2.0]), mdot, 0.0, dt=dt)

    expected_prop = v.propellant_capacity_kg - mdot * dt * 50
    rel_err = abs(state.m_prop - expected_prop) / expected_prop
    assert rel_err < 1e-6
    assert abs(np.linalg.norm(state.q) - 1.0) < 1e-6
