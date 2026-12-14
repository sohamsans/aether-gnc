"""Milestone 1 TDD Tests (Task 1.3): 2-Stage Thrust-Aware ControlAllocator & Actuators."""

from __future__ import annotations

import numpy as np

from actuators.aero_grid_fins import AeroGridFinsActuator
from actuators.base_actuator import ControlAllocator
from actuators.cold_gas_rcs import ColdGasRCSActuator
from actuators.differential_throttle import DifferentialThrottleActuator
from actuators.tvc_gimbal import TVCGimbalActuator


def test_tvc_sign_conventions_and_reset() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=100000.0, min_throttle=0.10, max_gimbal_deg=10.0, slew_rate_deg_s=200.0)
    ctx = {"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 1000.0, "cmd_thrust_n": 60000.0}
    B = tvc.effectiveness_columns(ctx)
    # +dy -> +Fx, -Ty
    assert B[0, 2] > 0.0 and B[4, 2] < 0.0
    # +dp -> -Fy, -Tx
    assert B[1, 1] < 0.0 and B[3, 1] < 0.0

    f_p, tau_p, _, _ = tvc.apply(np.array([0.6, 0.05, 0.0]), ctx, dt=1.0)
    assert f_p[1] < 0.0 and tau_p[0] < 0.0
    tvc.reset()
    assert tvc.delta_p == 0.0 and tvc.delta_y == 0.0

    f_y, tau_y, _, _ = tvc.apply(np.array([0.6, 0.0, 0.05]), ctx, dt=1.0)
    assert f_y[0] > 0.0 and tau_y[1] < 0.0

    alloc = ControlAllocator([tvc, ColdGasRCSActuator()])
    alloc.reset()
    assert tvc.delta_p == 0.0 and tvc.delta_y == 0.0


def test_tvc_effectiveness_linearizes_around_cmd_thrust() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=100000.0, min_throttle=0.10)
    B_low = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 500.0, "cmd_thrust_n": 20000.0})
    B_high = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 500.0, "cmd_thrust_n": 90000.0})
    B_off = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 500.0, "cmd_thrust_n": 0.0})

    assert np.isclose(B_high[3, 1] / B_low[3, 1], 4.5, rtol=1e-6)
    assert np.allclose(B_off[:, 1:], 0.0, atol=1e-9)


def test_lmde_tvc_rcs_zero_antagonism() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=45040.0, min_throttle=0.10, isp_vac_s=311.0, max_gimbal_deg=6.0, slew_rate_deg_s=60.0)
    rcs = ColdGasRCSActuator(max_torque_nm=4500.0, max_force_n=2400.0, isp_s=70.0)
    alloc = ControlAllocator([tvc, rcs])
    ctx = {
        "cmd_thrust_n": 15000.0,
        "z_cg_m": 3.0,
        "nozzle_z_m": 0.0,
        "total_height_m": 7.0,
        "m_prop": 2000.0,
        "m_rcs": 100.0,
        "rho": 0.0,
        "air_speed_m_s": 0.0,
        "allow_cutoff": True,
    }
    wrench = np.array([0.0, 0.0, 15000.0, 500.0, -500.0, 0.0])
    f, tau, dm_m, dm_r, diag = alloc.allocate_and_apply(wrench, ctx, dt=0.02)

    assert dm_m > 0.0
    assert dm_r < 0.01
    assert np.allclose(tau, [500.0, -500.0, 0.0], atol=15.0)
    assert np.allclose(diag["f_aux"], 0.0, atol=1e-3)
    assert np.allclose(diag["tau_aux"], 0.0, atol=15.0)


def test_tvc_rcs_roll_and_coast_routing() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=45040.0, min_throttle=0.10, isp_vac_s=311.0)
    rcs = ColdGasRCSActuator()
    alloc = ControlAllocator([tvc, rcs])

    # During burn: roll Tz goes to Stage-2 RCS
    ctx_burn = {"cmd_thrust_n": 20000.0, "z_cg_m": 3.0, "nozzle_z_m": 0.0, "m_prop": 2000.0, "m_rcs": 100.0, "allow_cutoff": True}
    _, tau_burn, dm_m_burn, dm_r_burn, diag_burn = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 20000.0, 0.0, 0.0, 300.0]), ctx_burn, dt=0.02
    )
    assert dm_m_burn > 0.0 and dm_r_burn > 0.0
    assert np.isclose(diag_burn["tau_aux"][2], 300.0, atol=1.0)
    assert np.isclose(tau_burn[2], 300.0, atol=1.0)

    # During coast (Fz=0, allow_cutoff=True): TVC shuts off cleanly, attitude torques route to RCS
    alloc.reset()
    ctx_coast = {"cmd_thrust_n": 0.0, "z_cg_m": 3.0, "nozzle_z_m": 0.0, "m_prop": 2000.0, "m_rcs": 100.0, "allow_cutoff": True}
    f_c, tau_c, dm_m_c, dm_r_c, diag_c = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 0.0, 400.0, -300.0, 200.0]), ctx_coast, dt=0.02
    )
    assert dm_m_c == 0.0
    assert dm_r_c > 0.0
    assert np.allclose(diag_c["f_main"], 0.0, atol=1e-9)
    assert np.allclose(diag_c["tau_main"], 0.0, atol=1e-9)
    assert np.allclose(f_c, 0.0, atol=1e-9)
    assert np.allclose(tau_c, [400.0, -300.0, 200.0], atol=1e-3)


def test_diff_throttle_cutoff_and_quadsd_stage2() -> None:
    diff = DifferentialThrottleActuator(max_thrust_n=284000.0, min_throttle=0.15, isp_vac_s=295.0, cluster_radius_m=0.85)
    rcs = ColdGasRCSActuator(max_torque_nm=4500.0, max_force_n=2400.0)
    alloc = ControlAllocator([diff, rcs])

    # allow_cutoff=True and Fz_des=0 -> 0 thrust and 0 mdot_main, attitude goes to RCS
    ctx_coast = {"cmd_thrust_n": 0.0, "m_prop": 1500.0, "m_rcs": 100.0, "allow_cutoff": True}
    f_0, tau_0, dm_m_0, dm_r_0, diag_0 = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 0.0, 600.0, -400.0, 250.0]), ctx_coast, dt=0.02
    )
    assert dm_m_0 == 0.0
    assert dm_r_0 > 0.0
    assert np.allclose(diag_0["f_main"], 0.0, atol=1e-9)
    assert np.allclose(tau_0, [600.0, -400.0, 250.0], atol=1e-3)

    # allow_cutoff=False preserves min_throttle
    f_min, _, dm_m_min, _ = diff.apply(np.zeros(4), {"m_prop": 1500.0, "allow_cutoff": False}, dt=0.02)
    assert np.isclose(f_min[2], 0.15 * 284000.0, rtol=1e-6)
    assert dm_m_min > 0.0

    # Residual saturation backup: huge Tx beyond diff-throttle authority routes residual to Stage-2 RCS
    ctx_burn = {"cmd_thrust_n": 284000.0, "m_prop": 1500.0, "m_rcs": 100.0, "allow_cutoff": True}
    _, tau_sat, _, dm_r_sat, diag_sat = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 284000.0, 12000.0, 0.0, 100.0]), ctx_burn, dt=0.02
    )
    assert dm_r_sat > 0.0
    assert diag_sat["tau_aux"][0] > 0.0
    assert tau_sat[0] > diag_sat["tau_main"][0]


def test_aero_grid_fins_canonical_and_fallback_keys_plus_roll() -> None:
    fins = AeroGridFinsActuator(fin_area_m2=1.6, max_deflection_deg=20.0)
    ctx_canon = {"rho": 1.2, "air_speed_m_s": 100.0, "total_height_m": 15.0, "z_cg_m": 5.0}
    ctx_legacy = {"rho_atm": 1.2, "speed_m_s": 100.0, "total_height_m": 15.0, "z_cg_m": 5.0}

    B_canon = fins.effectiveness_columns(ctx_canon)
    B_legacy = fins.effectiveness_columns(ctx_legacy)
    assert np.allclose(B_canon, B_legacy, atol=0.0)

    # q_dyn fallback and zero B when q <= 1e-3
    B_qdyn = fins.effectiveness_columns({"q_dyn": 0.5 * 1.2 * 100.0 * 100.0, "total_height_m": 15.0, "z_cg_m": 5.0})
    assert np.allclose(B_qdyn, B_canon, atol=0.0)
    B_zero = fins.effectiveness_columns({"rho": 0.0, "air_speed_m_s": 0.0, "total_height_m": 15.0, "z_cg_m": 5.0})
    assert np.allclose(B_zero, 0.0, atol=0.0)

    # Without ColdGasRCS, Stage 1 allocates roll Tz to AeroGridFins
    alloc = ControlAllocator([fins])
    _, tau, dm_m, dm_r, diag = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 0.0, 1500.0, -800.0, 400.0]), ctx_canon, dt=0.02
    )
    assert dm_m == 0.0 and dm_r == 0.0
    assert np.allclose(tau, [1500.0, -800.0, 400.0], atol=1e-3)
    assert "aero_grid_fins" in diag


def test_diag_main_aux_split_and_legacy_ctx_compat() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=100000.0, min_throttle=0.10)
    fins = AeroGridFinsActuator(fin_area_m2=1.4)
    rcs = ColdGasRCSActuator()
    alloc = ControlAllocator([tvc, fins, rcs])

    # Legacy ctx omits cmd_thrust_n, allow_cutoff, rho, air_speed_m_s, q_dyn
    legacy_ctx = {"z_cg_m": 4.5, "nozzle_z_m": 0.0, "total_height_m": 12.0, "m_prop": 5000.0, "m_rcs": 100.0, "rho_atm": 0.5, "speed_m_s": 120.0}
    f, tau, _, _, diag = alloc.allocate_and_apply(np.array([0.0, 0.0, 50000.0, 400.0, -300.0, 150.0]), legacy_ctx, dt=0.02)

    assert np.allclose(diag["f_main"] + diag["f_aux"], f, atol=1e-9)
    assert np.allclose(diag["tau_main"] + diag["tau_aux"], tau, atol=1e-9)
    for k in ("f_main", "tau_main", "f_aux", "tau_aux", "f_prim", "tau_prim", "tau_rem", "tvc_gimbal", "aero_grid_fins", "cold_gas_rcs"):
        assert k in diag


def test_propellant_exhaustion_and_empty_allocator() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=100000.0, min_throttle=0.10)
    rcs = ColdGasRCSActuator()
    alloc = ControlAllocator([tvc, rcs])

    # m_prop == 0 -> main thrust zeroed, RCS auxiliary torque preserved
    f1, tau1, dm_m1, dm_r1, diag1 = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 50000.0, 300.0, -200.0, 100.0]),
        {"cmd_thrust_n": 50000.0, "m_prop": 0.0, "m_rcs": 50.0, "allow_cutoff": True},
        dt=0.02,
    )
    assert dm_m1 == 0.0 and dm_r1 > 0.0
    assert np.allclose(diag1["f_main"], 0.0, atol=1e-9)
    assert np.allclose(tau1, [300.0, -200.0, 100.0], atol=1e-3)

    # m_rcs == 0 -> RCS disabled
    _, _, _, dm_r2, diag2 = alloc.allocate_and_apply(
        np.array([0.0, 0.0, 50000.0, 0.0, 0.0, 100.0]),
        {"cmd_thrust_n": 50000.0, "m_prop": 500.0, "m_rcs": 0.0, "allow_cutoff": True},
        dt=0.02,
    )
    assert dm_r2 == 0.0
    assert np.allclose(diag2["tau_aux"], 0.0, atol=1e-9)

    # Empty allocator
    empty_alloc = ControlAllocator([])
    f0, t0, dm0, dr0, d0 = empty_alloc.allocate_and_apply(np.ones(6), {}, dt=0.02)
    assert np.allclose(f0, 0.0) and np.allclose(t0, 0.0) and dm0 == 0.0 and dr0 == 0.0
    for k in ("f_main", "tau_main", "f_aux", "tau_aux"):
        assert k in d0 and np.allclose(d0[k], 0.0)


def test_tvc_sub_min_throttle_and_max_thrust_linearization_bounds() -> None:
    # Merlin-class TVC (min_throttle=0.39) commanded at 0.05 * max_thrust_n must not trigger RCS fighting
    tvc = TVCGimbalActuator(max_thrust_n=845000.0, min_throttle=0.39, isp_vac_s=311.0, max_gimbal_deg=6.0, slew_rate_deg_s=60.0)
    rcs = ColdGasRCSActuator(max_torque_nm=4500.0, max_force_n=2400.0, isp_s=70.0)
    alloc = ControlAllocator([tvc, rcs])

    cmd_thrust = 0.05 * 845000.0
    ctx = {
        "cmd_thrust_n": cmd_thrust,
        "z_cg_m": 4.0,
        "nozzle_z_m": 0.0,
        "m_prop": 5000.0,
        "m_rcs": 100.0,
        "allow_cutoff": True,
    }
    wrench = np.array([0.0, 0.0, cmd_thrust, 500.0, -500.0, 0.0])
    _, tau, dm_m, dm_r, diag = alloc.allocate_and_apply(wrench, ctx, dt=0.02)

    assert dm_m > 0.0
    assert dm_r < 0.01
    assert np.allclose(diag["tau_main"][:2], [500.0, -500.0], atol=5.0)
    assert np.allclose(tau, [500.0, -500.0, 0.0], atol=5.0)

    # None cmd_thrust_n uses max(min_throttle, 0.05) * max_thrust_n; > max_thrust_n clamps to max_thrust_n
    B_none = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 5000.0})
    B_sub = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 5000.0, "cmd_thrust_n": cmd_thrust})
    B_over = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 5000.0, "cmd_thrust_n": 2.0 * 845000.0})
    B_max = tvc.effectiveness_columns({"z_cg_m": 4.0, "nozzle_z_m": 0.0, "m_prop": 5000.0, "cmd_thrust_n": 845000.0})

    assert np.isclose(B_none[0, 2], 0.39 * 845000.0, rtol=1e-6)
    assert np.isclose(B_sub[0, 2], 0.39 * 845000.0, rtol=1e-6)
    assert np.allclose(B_over, B_max, atol=1e-9)


def test_low_q_aero_grid_fins_roll_preserved_with_active_tvc() -> None:
    tvc = TVCGimbalActuator(max_thrust_n=2260000.0, min_throttle=0.20, isp_vac_s=363.0)
    fins = AeroGridFinsActuator(fin_area_m2=1.6, max_deflection_deg=20.0)
    alloc = ControlAllocator([tvc, fins])

    ctx = {
        "cmd_thrust_n": 0.0,
        "allow_cutoff": False,
        "q_dyn": 0.002,
        "z_cg_m": 5.0,
        "nozzle_z_m": 0.0,
        "total_height_m": 15.0,
        "m_prop": 5000.0,
    }
    wrench = np.array([0.0, 0.0, 0.0, 0.02, -0.02, 0.001])
    _, _, _, dm_r, diag = alloc.allocate_and_apply(wrench, ctx, dt=0.02)

    assert dm_r == 0.0
    assert np.isclose(diag["tau_aux"][2], 0.001, atol=1e-5)
    assert np.allclose(diag["tau_aux"][:2], [0.02, -0.02], atol=1e-5)
