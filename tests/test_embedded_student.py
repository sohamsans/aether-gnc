"""Phase 3 Gate Check: <50 KB ONNX Student model, <0.2 ms CPU latency, and C99 header export."""

import time
from pathlib import Path
import numpy as np

from ai_gnc.embedded_inference import EmbeddedFlightController
from ai_gnc.train_kaggle import main as run_distill


def test_embedded_student_size_and_latency(tmp_path: Path) -> None:
    run_distill(artifacts_dir=tmp_path, n_samples=512, epochs=25)
    onnx_path = tmp_path / "flight_student.onnx"
    c_path = tmp_path / "flight_controller.h"

    assert onnx_path.exists()
    assert c_path.exists()
    assert onnx_path.stat().st_size < 50 * 1024  # < 50 KB

    ctrl = EmbeddedFlightController(onnx_path)
    obs = np.zeros(24, dtype=np.float32)

    # Warmup
    for _ in range(10):
        ctrl.predict(obs)

    t0 = time.perf_counter()
    for _ in range(200):
        out = ctrl.predict(obs)
    elapsed_ms = ((time.perf_counter() - t0) / 200.0) * 1000.0

    assert out.shape == (6,)
    assert elapsed_ms < 0.2, f"Inference latency {elapsed_ms:.3f} ms exceeded 0.2 ms"
