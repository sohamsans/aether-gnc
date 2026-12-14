"""Lightweight <0.2 ms CPU ONNX runtime wrapper for real-time 50 Hz GNC loop."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnxruntime as ort

from ai_gnc.obs_spec import OBS_DIM


class EmbeddedFlightController:
    """Loads ONNX student model for sub-millisecond single and batched CPU inference."""

    def __init__(self, onnx_path: str | Path = "artifacts/flight_student.onnx") -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.obs_dim = int(shape[1]) if len(shape) >= 2 and isinstance(shape[1], int) else OBS_DIM
        out_shape = self.session.get_outputs()[0].shape
        self.act_dim = int(out_shape[1]) if len(out_shape) >= 2 and isinstance(out_shape[1], int) else 6
        self.dynamic_batch = bool(len(shape) >= 1 and (shape[0] is None or isinstance(shape[0], str)))

    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        if x.ndim == 1:
            if x.shape[0] != self.obs_dim:
                raise ValueError(f"Expected obs shape ({self.obs_dim},), got {x.shape}")
            batch_in = x.reshape(1, self.obs_dim)
            out = self.session.run(None, {self.input_name: batch_in})[0]
            return out[0]
        if x.ndim == 2:
            if x.shape[1] != self.obs_dim:
                raise ValueError(f"Expected obs shape (*, {self.obs_dim}), got {x.shape}")
            if x.shape[0] == 0:
                return np.empty((0, self.act_dim), dtype=np.float32)
            if self.dynamic_batch or x.shape[0] == 1:
                return self.session.run(None, {self.input_name: x})[0]
            rows = [self.session.run(None, {self.input_name: x[i : i + 1]})[0][0] for i in range(x.shape[0])]
            return np.stack(rows, axis=0)
        raise ValueError(f"Expected 1D or 2D observation array, got shape {x.shape}")
