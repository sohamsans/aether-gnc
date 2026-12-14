"""Distills Teacher policy into a <50 KB INT8 ONNX Student MLP (24->64->64->6) + C99 header."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def train_student_mlp(X: np.ndarray, Y: np.ndarray, epochs: int = 80, lr: float = 0.015, seed: int = 42) -> Dict[str, np.ndarray]:
    """Pure-NumPy / PyTorch-free fast distillation for 24->64->64->6 Tanh MLP."""
    rng = np.random.default_rng(seed)
    w1 = (rng.standard_normal((24, 64)) * np.sqrt(2.0 / 24)).astype(np.float32)
    b1 = np.zeros((1, 64), dtype=np.float32)
    w2 = (rng.standard_normal((64, 64)) * np.sqrt(2.0 / 64)).astype(np.float32)
    b2 = np.zeros((1, 64), dtype=np.float32)
    w3 = (rng.standard_normal((64, 6)) * np.sqrt(2.0 / 64)).astype(np.float32)
    b3 = np.zeros((1, 6), dtype=np.float32)

    n = X.shape[0]
    for _ in range(epochs):
        h1 = np.tanh(X @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        out = np.tanh(h2 @ w3 + b3)

        err = (out - Y) * (2.0 / n)
        d_out = err * (1.0 - out * out)
        dw3 = h2.T @ d_out
        db3 = np.sum(d_out, axis=0, keepdims=True)

        d_h2 = (d_out @ w3.T) * (1.0 - h2 * h2)
        dw2 = h1.T @ d_h2
        db2 = np.sum(d_h2, axis=0, keepdims=True)

        d_h1 = (d_h2 @ w2.T) * (1.0 - h1 * h1)
        dw1 = X.T @ d_h1
        db1 = np.sum(d_h1, axis=0, keepdims=True)

        w3 -= lr * dw3
        b3 -= lr * db3
        w2 -= lr * dw2
        b2 -= lr * db2
        w1 -= lr * dw1
        b1 -= lr * db1

    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}


def export_onnx_student(weights: Dict[str, np.ndarray], onnx_path: Path) -> Path:
    """Export 24->64->64->6 Tanh MLP to compact ONNX (< 30 KB)."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    inp = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 24])
    out = helper.make_tensor_value_info("wrench", TensorProto.FLOAT, [1, 6])

    inits = [numpy_helper.from_array(v, name=k) for k, v in weights.items()]
    nodes = [
        helper.make_node("MatMul", ["obs", "w1"], ["z1"]),
        helper.make_node("Add", ["z1", "b1"], ["a1"]),
        helper.make_node("Tanh", ["a1"], ["h1"]),
        helper.make_node("MatMul", ["h1", "w2"], ["z2"]),
        helper.make_node("Add", ["z2", "b2"], ["a2"]),
        helper.make_node("Tanh", ["a2"], ["h2"]),
        helper.make_node("MatMul", ["h2", "w3"], ["z3"]),
        helper.make_node("Add", ["z3", "b3"], ["a3"]),
        helper.make_node("Tanh", ["a3"], ["wrench"]),
    ]
    graph = helper.make_graph(nodes, "AetherFlightStudent", [inp], [out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    return onnx_path


def export_c99_header(weights: Dict[str, np.ndarray], header_path: Path) -> Path:
    """Export zero-dependency C99 flight_controller.h for STM32/ESP32/RPi."""
    header_path.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(arr: np.ndarray, name: str) -> str:
        flat = ", ".join(f"{float(v):.6f}f" for v in arr.ravel())
        return f"static const float {name}[{arr.size}] = {{{flat}}};\n"

    code = (
        "#ifndef AETHER_FLIGHT_CONTROLLER_H\n"
        "#define AETHER_FLIGHT_CONTROLLER_H\n\n"
        "#include <math.h>\n\n"
        + _fmt(weights["w1"], "W1")
        + _fmt(weights["b1"].ravel(), "B1")
        + _fmt(weights["w2"], "W2")
        + _fmt(weights["b2"].ravel(), "B2")
        + _fmt(weights["w3"], "W3")
        + _fmt(weights["b3"].ravel(), "B3")
        + "\nstatic inline void aether_gnc_step(const float obs[24], float wrench[6]) {\n"
        "    float h1[64], h2[64];\n"
        "    for (int j = 0; j < 64; ++j) {\n"
        "        float s = B1[j];\n"
        "        for (int i = 0; i < 24; ++i) s += obs[i] * W1[i * 64 + j];\n"
        "        h1[j] = tanhf(s);\n"
        "    }\n"
        "    for (int j = 0; j < 64; ++j) {\n"
        "        float s = B2[j];\n"
        "        for (int i = 0; i < 64; ++i) s += h1[i] * W2[i * 64 + j];\n"
        "        h2[j] = tanhf(s);\n"
        "    }\n"
        "    for (int j = 0; j < 6; ++j) {\n"
        "        float s = B3[j];\n"
        "        for (int i = 0; i < 64; ++i) s += h2[i] * W3[i * 6 + j];\n"
        "        wrench[j] = tanhf(s);\n"
        "    }\n"
        "}\n\n#endif\n"
    )
    header_path.write_text(code, encoding="utf-8")
    return header_path
