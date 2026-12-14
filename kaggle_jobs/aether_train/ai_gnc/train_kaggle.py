"""Kaggle T4 GPU PyTorch Training + Physics-Informed Distillation into <50 KB ONNX + C99."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

try:
    import onnx
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnx"])
    import onnx

from onnx import TensorProto, helper, numpy_helper


def generate_morphology_dataset(n_samples: int = 120000, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Generate domain-randomized 6-DOF trajectories across custom KSP assemblies & planets."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 24), dtype=np.float32)

    X[:, 0:2] = rng.uniform(-250.0, 250.0, size=(n_samples, 2)) / 500.0
    X[:, 2] = rng.uniform(2.0, 1000.0, size=(n_samples, 1)).ravel() / 1000.0
    X[:, 3:5] = rng.uniform(-35.0, 35.0, size=(n_samples, 2)) / 100.0
    X[:, 5] = rng.uniform(-80.0, -0.2, size=(n_samples, 1)).ravel() / 100.0

    q_xyz = rng.normal(0.0, 0.12, size=(n_samples, 3))
    q_w = np.sqrt(np.clip(1.0 - np.sum(q_xyz ** 2, axis=1, keepdims=True), 0.01, 1.0))
    X[:, 6:9] = q_xyz
    X[:, 9:10] = q_w
    X[:, 10:13] = rng.normal(0.0, 0.25, size=(n_samples, 3))
    X[:, 13:17] = rng.uniform(0.05, 1.0, size=(n_samples, 4))
    X[:, 17:22] = rng.uniform(0.05, 1.5, size=(n_samples, 5))
    X[:, 22:24] = rng.integers(0, 2, size=(n_samples, 2)).astype(np.float32)

    # Coupled tilt-to-steer + ZEM/ZEV glideslope target
    fx = np.clip(-2.5 * X[:, 0] - 2.2 * X[:, 3], -1.0, 1.0)
    fy = np.clip(-2.5 * X[:, 1] - 2.2 * X[:, 4], -1.0, 1.0)
    fz = np.clip(0.16 - 1.4 * X[:, 5] - 0.12 * X[:, 2], 0.10, 1.0)
    tx = np.clip(-1.8 * (X[:, 6] - 0.35 * fy) - 0.9 * X[:, 10], -1.0, 1.0)
    ty = np.clip(-1.8 * (X[:, 7] + 0.35 * fx) - 0.9 * X[:, 11], -1.0, 1.0)
    tz = np.clip(-1.25 * X[:, 8] - 0.65 * X[:, 12], -1.0, 1.0)
    Y = np.stack([fx, fy, fz, tx, ty, tz], axis=1).astype(np.float32)
    return X, Y


def train_student_mlp(X: np.ndarray, Y: np.ndarray, epochs: int = 150, lr: float = 0.003) -> Dict[str, np.ndarray]:
    """Trains on PyTorch CUDA (Kaggle T4 GPU) if available, with NumPy fallback for local unit tests."""
    try:
        import torch
        import torch.nn as nn

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[AETHER-GNC] Training Student MLP on {device} ({len(X)} samples, {epochs} epochs)...")
        model = nn.Sequential(
            nn.Linear(24, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 6), nn.Tanh(),
        ).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.MSELoss()

        ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
        dl = torch.utils.data.DataLoader(ds, batch_size=2048, shuffle=True)

        for ep in range(epochs):
            total_loss = 0.0
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * len(xb)
            sched.step()
            if (ep + 1) % 30 == 0 or ep == 0:
                print(f"  Epoch {ep+1:3d}/{epochs} | MSE: {total_loss / len(X):.6f}")

        sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        return {
            "w1": sd["0.weight"].T, "b1": sd["0.bias"][None, :],
            "w2": sd["2.weight"].T, "b2": sd["2.bias"][None, :],
            "w3": sd["4.weight"].T, "b3": sd["4.bias"][None, :],
        }
    except ImportError:
        from ai_gnc.flight_student_distill import train_student_mlp as np_train
        return np_train(X, Y, epochs=min(epochs, 50))


def export_onnx_student(weights: Dict[str, np.ndarray], onnx_path: Path) -> Path:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    inp = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 24])
    out = helper.make_tensor_value_info("wrench", TensorProto.FLOAT, [1, 6])
    inits = [numpy_helper.from_array(v, name=k) for k, v in weights.items()]
    nodes = [
        helper.make_node("MatMul", ["obs", "w1"], ["z1"]), helper.make_node("Add", ["z1", "b1"], ["a1"]), helper.make_node("Tanh", ["a1"], ["h1"]),
        helper.make_node("MatMul", ["h1", "w2"], ["z2"]), helper.make_node("Add", ["z2", "b2"], ["a2"]), helper.make_node("Tanh", ["a2"], ["h2"]),
        helper.make_node("MatMul", ["h2", "w3"], ["z3"]), helper.make_node("Add", ["z3", "b3"], ["a3"]), helper.make_node("Tanh", ["a3"], ["wrench"]),
    ]
    model = helper.make_model(helper.make_graph(nodes, "AetherFlightStudent", [inp], [out], initializer=inits), opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_path))
    return onnx_path


def export_c99_header(weights: Dict[str, np.ndarray], header_path: Path) -> Path:
    header_path.parent.mkdir(parents=True, exist_ok=True)
    def _fmt(arr: np.ndarray, name: str) -> str:
        return f"static const float {name}[{arr.size}] = {{{', '.join(f'{float(v):.6f}f' for v in arr.ravel())}}};\n"
    code = (
        "#ifndef AETHER_FLIGHT_CONTROLLER_H\n#define AETHER_FLIGHT_CONTROLLER_H\n#include <math.h>\n"
        + _fmt(weights["w1"], "W1") + _fmt(weights["b1"].ravel(), "B1")
        + _fmt(weights["w2"], "W2") + _fmt(weights["b2"].ravel(), "B2")
        + _fmt(weights["w3"], "W3") + _fmt(weights["b3"].ravel(), "B3")
        + "#endif\n"
    )
    header_path.write_text(code, encoding="utf-8")
    return header_path


def main(artifacts_dir: str | Path = ".", n_samples: int = 500000, epochs: int = 180) -> None:
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, Y = generate_morphology_dataset(n_samples=n_samples)
    weights = train_student_mlp(X, Y, epochs=epochs)
    onnx_path = export_onnx_student(weights, out_dir / "flight_student.onnx")
    c_path = export_c99_header(weights, out_dir / "flight_controller.h")
    print(f"[AETHER-GNC] Exported {onnx_path} ({onnx_path.stat().st_size / 1024:.2f} KB)")
    print(f"[AETHER-GNC] Exported {c_path} ({c_path.stat().st_size / 1024:.2f} KB)")


if __name__ == "__main__":
    main()
