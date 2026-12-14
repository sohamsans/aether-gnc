"""Phase 2 Gate Check: Independent 3-axis actuator allocation & STK transfer."""

import numpy as np
from actuators.aero_grid_fins import AeroGridFinsActuator
from actuators.base_actuator import ControlAllocator
from actuators.cold_gas_rcs import ColdGasRCSActuator
from actuators.differential_throttle import DifferentialThrottleActuator
from actuators.tvc_gimbal import TVCGimbalActuator
from core.stk_astrodynamics import STKAstrodynamics


def test_independent_actuators() -> None:
    ctx = {"z_cg_m": 4.5, "nozzle_z_m": 0.0, "total_height_m": 12.0, "m_prop": 5000.0, "m_rcs": 100.0, "rho_atm": 0.5, "speed_m_s": 120.0}
    wrench = np.array([0.0, 0.0, 120000.0, 500.0, -400.0, 150.0])

    for act in [
        [TVCGimbalActuator(240000.0), ColdGasRCSActuator()],
        [ColdGasRCSActuator()],
        [DifferentialThrottleActuator(280000.0)],
        [AeroGridFinsActuator(1.4)],
    ]:
        alloc = ControlAllocator(act)
        f, tau, dm_m, dm_r, _ = alloc.allocate_and_apply(wrench, ctx, dt=0.02)
        assert np.all(np.isfinite(f))
        assert np.all(np.isfinite(tau))
        assert dm_m >= 0.0 and dm_r >= 0.0


def test_stk_transfer_and_gmat_export() -> None:
    stk = STKAstrodynamics()
    plan = stk.solve_transfer("Earth", "Mars", debris_avoid_km=450.0)
    assert plan.tof_days > 200.0
    assert "BeginMissionSequence;" in plan.gmat_script
