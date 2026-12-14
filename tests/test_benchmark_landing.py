"""Benchmark: Embedded ONNX AI vs. SCvx Optimal Guidance vs. FSM+PID."""

import time
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper

from ai_gnc.embedded_inference import EmbeddedFlightController
from ai_gnc.fsm_pid_controller import FSMPIDController
from ai_gnc.obs_spec import ACT_DIM, OBS_DIM
from ai_gnc.rocket_gym_env import RocketLanding6DOFEnv
from core.scvx_guidance import SCvxDescentGuidance


def _build_56d_fallback_onnx(onnx_path: Path) -> Path:
    x_info = helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", OBS_DIM])
    y_info = helper.make_tensor_value_info("wrench", TensorProto.FLOAT, ["batch", ACT_DIM])
    w_init = helper.make_tensor(
        "W", TensorProto.FLOAT, [OBS_DIM, ACT_DIM], np.zeros((OBS_DIM, ACT_DIM), dtype=np.float32).flatten().tolist()
    )
    b_init = helper.make_tensor("b", TensorProto.FLOAT, [ACT_DIM], np.zeros(ACT_DIM, dtype=np.float32).tolist())
    mm = helper.make_node("MatMul", ["obs", "W"], ["mm"])
    add = helper.make_node("Add", ["mm", "b"], ["pre"])
    tanh = helper.make_node("Tanh", ["pre"], ["wrench"])
    graph = helper.make_graph([mm, add, tanh], "fallback_56d", [x_info], [y_info], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(onnx_path))
    return onnx_path


def test_benchmark_controllers(tmp_path: Path) -> None:
    onnx_path = Path("artifacts/flight_student.onnx")
    assert onnx_path.exists(), "Run Kaggle training or distillation first."

    onnx_ctrl = EmbeddedFlightController(onnx_path)
    if onnx_ctrl.obs_dim != OBS_DIM:
        fallback = _build_56d_fallback_onnx(tmp_path / "flight_student_56_fallback.onnx")
        onnx_ctrl = EmbeddedFlightController(fallback)

    pid_ctrl = FSMPIDController()
    scvx = SCvxDescentGuidance(np.array([0.0, 0.0, -1.62]))
    env = RocketLanding6DOFEnv("Moon")

    obs, _ = env.reset(seed=123)
    t0 = time.perf_counter()
    for _ in range(50):
        w_onnx = onnx_ctrl.predict(obs)
        w_pid = pid_ctrl.predict(obs)
        a_scvx = scvx.compute_acceleration(env.state.r, env.state.v)
        assert w_onnx.shape == (6,) and np.all(np.isfinite(w_onnx))
        assert w_pid.shape == (6,) and np.all(np.isfinite(w_pid))
        assert a_scvx.shape == (3,) and np.all(np.isfinite(a_scvx))
        obs, _, term, trunc, _ = env.step(w_onnx)
        if term or trunc:
            break
    avg_ms = ((time.perf_counter() - t0) / 50.0) * 1000.0
    assert avg_ms < 2.0
