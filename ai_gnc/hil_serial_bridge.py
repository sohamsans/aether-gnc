"""Hardware-in-the-Loop (HIL) 50 Hz UART/Serial Bridge for STM32/ESP32/RPi running flight_controller.h."""

from __future__ import annotations

import struct
from typing import Optional
import numpy as np


class HILSerialBridge:
    """Streams 24-float obs over UART and receives 6-float wrench commands (with loopback fallback)."""

    def __init__(self, port: Optional[str] = None, baudrate: int = 921600) -> None:
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        if port:
            import serial  # type: ignore
            self.ser = serial.Serial(port, baudrate, timeout=0.02)

    def step_hil(self, obs: np.ndarray, fallback_fn=None) -> np.ndarray:
        if self.ser is None:
            return fallback_fn(obs) if fallback_fn else np.zeros(6, dtype=np.float32)
        payload = struct.pack("<24f", *obs.astype(np.float32).tolist())
        self.ser.write(payload)
        resp = self.ser.read(24)
        if len(resp) != 24:
            return fallback_fn(obs) if fallback_fn else np.zeros(6, dtype=np.float32)
        return np.array(struct.unpack("<6f", resp), dtype=np.float32)
