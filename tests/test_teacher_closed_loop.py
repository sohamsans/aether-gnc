"""TDD tests for fixed-sign SCvx guidance, TFCGuidanceTeacher closed-loop landings, FSM-PID, and dynamic ONNX."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from ai_gnc.embedded_inference import EmbeddedFlightController
from ai_gnc.fsm_pid_controller import FSMPIDController
from ai_gnc.obs_spec import LANDING_MODES, OBS_DIM
from ai_gnc.pinn_teacher import TFCGuidanceTeacher
from ai_gnc.rocket_gym_env import RocketLanding6DOFEnv
from core.scvx_guidance import SCvxDescentGuidance


def test_scvx_hover_gravity_no_double_counting() -> None:
    g0 = 1.62
    scvx = SCvxDescentGuidance(np.array([0.0, 0.0, -g0]))

    a_hover_10 = scvx.compute_acceleration(np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, 0.0]))
    assert a_hover_10.shape == (3,)
    assert np.all(np.isfinite(a_hover_10))
    assert abs(a_hover_10[0]) < 1e-6 and abs(a_hover_10[1]) < 1e-6
    assert 0.5 * g0 <= a_hover_10[2] <= 1.35 * g0, f"Expected ~1g hover accel, got {a_hover_10[2]}"

    a_hover_0 = scvx.compute_acceleration(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(a_hover_0, [0.0, 0.0, g0], atol=0.35)

    # Upward velocity vz > 0 guard must remain finite and well-behaved
    a_up = scvx.compute_acceleration(np.array([10.0, -10.0, 50.0]), np.array([1.0, -1.0, 8.0]))
    assert np.all(np.isfinite(a_up))
    assert a_up[2] < g0  # should allow gravity to arrest upward bounce


def test_tfc_teacher_closed_loop_all_modes_and_yaw() -> None:
    env = RocketLanding6DOFEnv(randomize=True)
    teacher = TFCGuidanceTeacher()

    # Verify batch and single shapes
    obs0, _ = env.reset(seed=10, mode="POWERED_PRECISION")
    act_single = teacher.predict(obs0)
    act_batch = teacher.predict(np.stack([obs0, obs0], axis=0))
    assert act_single.shape == (6,) and act_single.dtype == np.float32
    assert act_batch.shape == (2, 6) and act_batch.dtype == np.float32
    np.testing.assert_allclose(act_batch[0], act_single, atol=1e-6)

    n_per_mode = 6
    total = 0
    passes = 0
    rcs_burnouts = 0
    failures = []

    for mode_idx, mode in enumerate(LANDING_MODES):
        for ep in range(n_per_mode):
            seed = 1000 + mode_idx * 100 + ep
            obs, info = env.reset(seed=seed, mode=mode)
            rcs_start = float(env.state.m_rcs)
            term = False
            trunc = False
            step_info = {}
            for _ in range(2500):
                act = teacher.predict(obs)
                obs, _, term, trunc, step_info = env.step(act)
                if term or trunc:
                    break
            total += 1
            if float(env.state.m_rcs) <= 0.0 and rcs_start > 0.0:
                rcs_burnouts += 1
            if term and step_info.get("safe_landing", False):
                passes += 1
            else:
                failures.append(
                    f"seed={seed} mode={mode} body={info.get('body')} term={term} trunc={trunc} "
                    f"miss={step_info.get('miss_m', -1):.2f} vz={step_info.get('vz_m_s', -1):.2f} "
                    f"vxy={step_info.get('vxy_m_s', -1):.2f} tilt={step_info.get('tilt_deg', -1):.2f} "
                    f"w={step_info.get('omega_rad_s', -1):.3f} agl={step_info.get('agl_m', -1):.2f} "
                    f"m_prop={env.state.m_prop:.1f} m_rcs={env.state.m_rcs:.1f}"
                )

    assert rcs_burnouts == 0, f"RCS burnout occurred in {rcs_burnouts} episodes: {failures}"
    pass_rate = passes / total
    assert pass_rate >= 0.85, f"Pass rate {passes}/{total} ({pass_rate:.1%}) < 85%: {failures}"


def _build_dummy_onnx(path: Path, obs_dim: int, dynamic_batch: bool) -> None:
    batch_dim = "batch" if dynamic_batch else 1
    x_info = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [batch_dim, obs_dim])
    y_info = helper.make_tensor_value_info("wrench", TensorProto.FLOAT, [batch_dim, 6])
    w_init = helper.make_tensor(
        "W", TensorProto.FLOAT, [obs_dim, 6], np.zeros((obs_dim, 6), dtype=np.float32).flatten().tolist()
    )
    b_init = helper.make_tensor("b", TensorProto.FLOAT, [6], np.zeros(6, dtype=np.float32).tolist())
    mm = helper.make_node("MatMul", ["obs", "W"], ["mm"])
    add = helper.make_node("Add", ["mm", "b"], ["pre"])
    tanh = helper.make_node("Tanh", ["pre"], ["wrench"])
    graph = helper.make_graph([mm, add, tanh], "dummy_gnc", [x_info], [y_info], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_fsm_pid_and_dynamic_onnx_controller(tmp_path: Path) -> None:
    pid = FSMPIDController()
    assert hasattr(pid, "act")
    obs56 = np.zeros(OBS_DIM, dtype=np.float32)
    obs56[2] = 0.25
    obs56[20] = 1.0
    obs56[15] = 1.0
    obs56[32] = 0.162
    obs56[33] = np.log1p(2.5) / 6.0
    obs56[34] = 0.1
    obs56[52] = 1.0

    p1 = pid.predict(obs56)
    p2 = pid.act(obs56)
    assert p1.shape == (6,) and p1.dtype == np.float32
    np.testing.assert_allclose(p1, p2, atol=1e-7)

    onnx_24 = tmp_path / "m24.onnx"
    onnx_56 = tmp_path / "m56.onnx"
    _build_dummy_onnx(onnx_24, 24, dynamic_batch=False)
    _build_dummy_onnx(onnx_56, 56, dynamic_batch=True)

    c24 = EmbeddedFlightController(onnx_24)
    assert c24.obs_dim == 24
    assert c24.predict(np.zeros(24, dtype=np.float32)).shape == (6,)
    assert c24.predict(np.zeros((4, 24), dtype=np.float32)).shape == (4, 6)
    empty24 = c24.predict(np.zeros((0, 24), dtype=np.float32))
    assert empty24.shape == (0, 6) and empty24.dtype == np.float32
    with pytest.raises(ValueError, match="24"):
        c24.predict(np.zeros(10, dtype=np.float32))

    c56 = EmbeddedFlightController(onnx_56)
    assert c56.obs_dim == 56
    assert c56.predict(np.zeros(56, dtype=np.float32)).shape == (6,)
    assert c56.predict(np.zeros((8, 56), dtype=np.float32)).shape == (8, 6)
    empty56 = c56.predict(np.zeros((0, 56), dtype=np.float32))
    assert empty56.shape == (0, 6) and empty56.dtype == np.float32
    with pytest.raises(ValueError, match="56"):
        c56.predict(np.zeros(10, dtype=np.float32))

    # FSMPIDController upside-down cross-product normalization (b_z_body[2] < 0) & 1D/2D parity
    for z_body in (np.array([0.0, 0.0, -1.0], dtype=np.float32), np.array([0.0, 0.01, -0.99995], dtype=np.float32)):
        obs_inv = obs56.copy()
        obs_inv[15:18] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        obs_inv[18:21] = z_body
        obs_inv[21:24] = 0.0
        act_1d = pid.predict(obs_inv)
        act_2d = pid.predict(np.stack([obs_inv, obs_inv], axis=0))
        assert np.linalg.norm(act_1d[3:5]) > 0.1, f"Expected non-zero recovery torque for z_b={z_body}, got {act_1d}"
        np.testing.assert_allclose(act_2d[0], act_1d, atol=1e-6)


def test_tfc_teacher_unseen_seeds_no_chatter_no_rcs_burnout() -> None:
    env = RocketLanding6DOFEnv(randomize=True)
    teacher = TFCGuidanceTeacher()

    seed_groups = [
        (0, list(range(5000, 5008))),
        (1, list(range(5100, 5108)) + [6003]),
        (2, list(range(5200, 5208))),
        (3, list(range(5300, 5308))),
    ]

    total = 0
    passes = 0
    hs_total = 0
    hs_passes = 0
    rcs_burnouts = 0
    max_hs_transitions = 0
    failures = []

    for mode_idx, seeds in seed_groups:
        mode = LANDING_MODES[mode_idx]
        for seed in seeds:
            obs, info = env.reset(seed=seed, mode=mode)
            rcs_start = float(env.state.m_rcs)
            term = False
            trunc = False
            step_info = {}
            transitions = 0
            prev_lit = False
            for st in range(2500):
                act = teacher.predict(obs)
                lit = bool(act[2] > -0.5)
                if st > 0 and lit != prev_lit:
                    transitions += 1
                prev_lit = lit
                obs, _, term, trunc, step_info = env.step(act)
                if term or trunc:
                    break

            total += 1
            if mode == "HOVERSLAM":
                hs_total += 1
                max_hs_transitions = max(max_hs_transitions, transitions)
            if float(env.state.m_rcs) <= 0.0 and rcs_start > 0.0:
                rcs_burnouts += 1
            safe = bool(term and step_info.get("safe_landing", False))
            if safe:
                passes += 1
                if mode == "HOVERSLAM":
                    hs_passes += 1
            else:
                failures.append(
                    f"seed={seed} mode={mode} body={info.get('body')} term={term} trunc={trunc} "
                    f"miss={step_info.get('miss_m', -1):.2f} vz={step_info.get('vz_m_s', -1):.2f} "
                    f"vxy={step_info.get('vxy_m_s', -1):.2f} tilt={step_info.get('tilt_deg', -1):.2f} "
                    f"w={step_info.get('omega_rad_s', -1):.3f} agl={step_info.get('agl_m', -1):.2f} "
                    f"m_rcs={env.state.m_rcs:.1f} trans={transitions}"
                )

    assert rcs_burnouts == 0, f"RCS burnout occurred in {rcs_burnouts} episodes: {failures}"
    assert max_hs_transitions <= 2, f"HOVERSLAM ignition chatter detected (max transitions={max_hs_transitions}): {failures}"
    assert hs_passes / hs_total >= 0.80, f"HOVERSLAM pass rate {hs_passes}/{hs_total} < 80%: {failures}"
    assert passes / total >= 0.85, f"Overall unseen pass rate {passes}/{total} < 85%: {failures}"

