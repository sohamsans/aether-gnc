"""Shared collection-safe fixtures and opaque-box helpers for AETHER-GNC E2E Tiers 1-4."""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pytest

CANONICAL_BODIES: Tuple[str, ...] = ("Earth", "Moon", "Mars", "Europa", "Titan")
CANONICAL_LANDING_MODES: Tuple[str, ...] = (
    "POWERED_PRECISION",
    "HOVERSLAM",
    "GLIDESLOPE_AERO",
    "DIVERT_PRECISION",
)
CANONICAL_ENGINES: Tuple[str, ...] = (
    "engine_lmde_apollo",
    "engine_rl10c",
    "engine_cluster_quad",
    "engine_merlin_1d",
    "engine_methalox_tvc",
)
EXPECTED_OBS_DIM: int = 56
EXPECTED_ACT_DIM: int = 6

VEHICLE_STACKS: Dict[str, List[str]] = {
    "lmde": [
        "nosecone_aero",
        "payload_bay_std",
        "tank_cryo_med",
        "rcs_pod_n2",
        "tvc_actuator_2axis",
        "engine_lmde_apollo",
        "landing_legs_quad",
    ],
    "rl10c": [
        "nosecone_aero",
        "payload_bay_std",
        "tank_cryo_med",
        "rcs_pod_n2",
        "tvc_actuator_2axis",
        "engine_rl10c",
        "landing_legs_quad",
    ],
    "rl10c_fins": [
        "nosecone_aero",
        "payload_bay_std",
        "grid_fin_ti",
        "tank_cryo_med",
        "rcs_pod_n2",
        "tvc_actuator_2axis",
        "engine_rl10c",
        "landing_legs_quad",
    ],
    "quad": [
        "nosecone_aero",
        "payload_bay_std",
        "tank_cryo_med",
        "rcs_pod_n2",
        "engine_cluster_quad",
        "landing_legs_quad",
    ],
    "quad_fins": [
        "nosecone_aero",
        "payload_bay_std",
        "grid_fin_ti",
        "tank_cryo_med",
        "rcs_pod_n2",
        "engine_cluster_quad",
        "landing_legs_quad",
    ],
    "merlin_fins": [
        "nosecone_aero",
        "payload_bay_std",
        "grid_fin_ti",
        "tank_cryo_large",
        "rcs_pod_n2",
        "tvc_actuator_2axis",
        "engine_merlin_1d",
        "landing_legs_quad",
    ],
    "methalox_fins": [
        "nosecone_aero",
        "payload_bay_std",
        "grid_fin_ti",
        "tank_cryo_large",
        "rcs_pod_n2",
        "tvc_actuator_2axis",
        "engine_methalox_tvc",
        "landing_legs_quad",
    ],
}


def pytest_configure(config: pytest.Config) -> None:
    """Register tier markers programmatically without mutating repo config files."""
    config.addinivalue_line("markers", "tier1: Feature happy-path equivalence classes (80 tests)")
    config.addinivalue_line("markers", "tier2: Boundary, corner, and negative-rejection checks (80 tests)")
    config.addinivalue_line("markers", "tier3: Cross-feature pairwise integration checks (20 tests)")
    config.addinivalue_line("markers", "tier4: End-to-end mission scenarios and production gates (12 tests)")
    config.addinivalue_line("markers", "tier5: Adversarial hardening tests")


def quat_tilt_deg(q: np.ndarray) -> float:
    """Compute body +Z tilt angle from inertial +Z in degrees for [qx, qy, qz, qw]."""
    qn = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(qn))
    if n < 1e-12:
        return 0.0
    qx, qy, _, _ = qn / n
    r22 = float(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0))
    return float(np.rad2deg(math.acos(r22)))


def configure_gym_env(
    env: Any,
    vehicle: Any,
    env_config: Any,
    init_state: Any,
    mode_id: int = 0,
) -> np.ndarray:
    """Configure a RocketLanding6DOFEnv instance using only public interfaces."""
    if hasattr(env, "configure_episode"):
        obs, _ = env.configure_episode(vehicle, env_config, init_state, mode_id=mode_id)
        return np.asarray(obs, dtype=np.float32)

    from actuators.aero_grid_fins import AeroGridFinsActuator
    from actuators.base_actuator import ControlAllocator
    from actuators.cold_gas_rcs import ColdGasRCSActuator
    from actuators.differential_throttle import DifferentialThrottleActuator
    from actuators.tvc_gimbal import TVCGimbalActuator
    from ai_gnc.obs_spec import build_observation
    from core.dynamics_6dof import Dynamics6DOF

    env.vehicle = vehicle
    env.env.reset(config=env_config)
    env.dyn = Dynamics6DOF(vehicle, env.env)
    acts = []
    if vehicle.actuator_mask[0]:
        acts.append(
            TVCGimbalActuator(
                vehicle.max_thrust_n,
                vehicle.min_throttle,
                vehicle.isp_vac_s,
                vehicle.gimbal_deg,
                vehicle.slew_rate_deg_s,
            )
        )
    if vehicle.actuator_mask[1]:
        acts.append(ColdGasRCSActuator())
    if vehicle.actuator_mask[2]:
        acts.append(
            DifferentialThrottleActuator(
                vehicle.max_thrust_n,
                vehicle.min_throttle,
                vehicle.isp_vac_s,
                vehicle.cluster_radius_m,
            )
        )
    if vehicle.actuator_mask[3]:
        acts.append(AeroGridFinsActuator(vehicle.fin_area_m2))
    env.allocator = ControlAllocator(acts)
    env.allocator.reset()
    env.state = init_state
    env.steps = 0
    if hasattr(env, "mode_id"):
        env.mode_id = mode_id
    if hasattr(env, "prev_action"):
        env.prev_action = np.zeros(EXPECTED_ACT_DIM, dtype=np.float32)
    return np.asarray(
        build_observation(init_state, vehicle, env.env, {}, np.zeros(EXPECTED_ACT_DIM, dtype=np.float32), mode_id),
        dtype=np.float32,
    )


def compile_c99_header(header_path: Path, build_dir: Path) -> Callable[[np.ndarray], np.ndarray]:
    """Compile a C99 flight_controller.h header via gcc and return a ctypes inference callable."""
    assert header_path.exists(), f"Missing C99 header: {header_path}"
    header_text = header_path.read_text(encoding="utf-8")
    assert "#define AETHER_OBS_DIM 56" in header_text, "Header missing #define AETHER_OBS_DIM 56"
    assert "aether_gnc_step" in header_text, "Header missing aether_gnc_step()"

    build_dir.mkdir(parents=True, exist_ok=True)
    local_header = build_dir / "flight_controller.h"
    shutil.copy2(header_path, local_header)

    c_src = build_dir / "c99_eval_wrapper.c"
    c_src.write_text(
        '#include "flight_controller.h"\n'
        "#ifdef _WIN32\n"
        "#define EXPORT __declspec(dllexport)\n"
        "#else\n"
        "#define EXPORT\n"
        "#endif\n"
        "EXPORT void eval_step(const float *obs, float *wrench) {\n"
        "    aether_gnc_step(obs, wrench);\n"
        "}\n",
        encoding="utf-8",
    )

    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = build_dir / f"c99_flight_ctrl{ext}"
    cmd = ["gcc", "-shared", "-O2"]
    if os.name != "nt":
        cmd.append("-fPIC")
    cmd.extend([str(c_src), "-o", str(lib_path), "-lm"])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"gcc compilation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert lib_path.exists(), f"Compiled shared library missing: {lib_path}"

    lib = ctypes.CDLL(str(lib_path))
    lib.eval_step.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    lib.eval_step.restype = None

    def _call(obs: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(obs, dtype=np.float32)
        if arr.ndim == 1:
            assert arr.shape == (EXPECTED_OBS_DIM,), f"Expected ({EXPECTED_OBS_DIM},), got {arr.shape}"
            out = np.zeros(EXPECTED_ACT_DIM, dtype=np.float32)
            lib.eval_step(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            return out
        if arr.ndim == 2:
            assert arr.shape[1] == EXPECTED_OBS_DIM, f"Expected (*, {EXPECTED_OBS_DIM}), got {arr.shape}"
            out = np.zeros((arr.shape[0], EXPECTED_ACT_DIM), dtype=np.float32)
            for idx in range(arr.shape[0]):
                row_in = np.ascontiguousarray(arr[idx], dtype=np.float32)
                row_out = np.zeros(EXPECTED_ACT_DIM, dtype=np.float32)
                lib.eval_step(
                    row_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    row_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                out[idx] = row_out
            return out
        raise ValueError(f"Expected 1D or 2D obs array, got shape {arr.shape}")

    return _call


def python_c99_reference(header_text: str, obs: np.ndarray) -> np.ndarray:
    """Independent pure-Python reference evaluator parsing W1/B1/W2/B2/W3/B3 from flight_controller.h."""
    dims = {}
    for macro in ("AETHER_OBS_DIM", "AETHER_H1", "AETHER_H2", "AETHER_ACT_DIM"):
        m = re.search(rf"#define\s+{macro}\s+(\d+)", header_text)
        assert m is not None, f"Missing macro {macro} in C99 header"
        dims[macro] = int(m.group(1))

    arrays: Dict[str, np.ndarray] = {}
    for arr_name in ("W1", "B1", "W2", "B2", "W3", "B3"):
        m = re.search(rf"\b{arr_name}\[\d+\]\s*=\s*\{{([^}}]+)\}}", header_text)
        assert m is not None, f"Missing weight array {arr_name} in C99 header"
        vals = [float(tok.strip().rstrip("fF")) for tok in m.group(1).split(",") if tok.strip()]
        arrays[arr_name] = np.asarray(vals, dtype=np.float32)

    d_in = dims["AETHER_OBS_DIM"]
    d_h1 = dims["AETHER_H1"]
    d_h2 = dims["AETHER_H2"]
    d_out = dims["AETHER_ACT_DIM"]

    w1 = arrays["W1"].reshape(d_in, d_h1)
    b1 = arrays["B1"].reshape(d_h1)
    w2 = arrays["W2"].reshape(d_h1, d_h2)
    b2 = arrays["B2"].reshape(d_h2)
    w3 = arrays["W3"].reshape(d_h2, d_out)
    b3 = arrays["B3"].reshape(d_out)

    x = np.asarray(obs, dtype=np.float32)
    single = x.ndim == 1
    if single:
        x = x[None, :]
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    out = np.tanh(h2 @ w3 + b3).astype(np.float32)
    return out[0] if single else out


@pytest.fixture(scope="session")
def repo_root() -> Path:
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


@pytest.fixture(scope="session")
def artifacts_dir(repo_root: Path) -> Path:
    return repo_root / "artifacts"


@pytest.fixture(scope="session")
def configs(repo_root: Path) -> Dict[str, Any]:
    cfg_dir = repo_root / "configs"
    return {
        "celestial_bodies": json.loads((cfg_dir / "celestial_bodies.json").read_text(encoding="utf-8")),
        "parts_catalog": json.loads((cfg_dir / "parts_catalog.json").read_text(encoding="utf-8")),
        "materials": json.loads((cfg_dir / "materials.json").read_text(encoding="utf-8")),
        "propellants": json.loads((cfg_dir / "propellants.json").read_text(encoding="utf-8")),
    }


@pytest.fixture(scope="session")
def obs_contract(repo_root: Path) -> Any:
    import ai_gnc.obs_spec as obs_spec

    assert obs_spec.OBS_DIM == EXPECTED_OBS_DIM, f"Expected OBS_DIM={EXPECTED_OBS_DIM}, got {obs_spec.OBS_DIM}"
    assert obs_spec.ACT_DIM == EXPECTED_ACT_DIM, f"Expected ACT_DIM={EXPECTED_ACT_DIM}, got {obs_spec.ACT_DIM}"
    assert tuple(obs_spec.LANDING_MODES) == CANONICAL_LANDING_MODES
    return obs_spec


@pytest.fixture(scope="session")
def guidance_profiles(repo_root: Path) -> Any:
    import ai_gnc.guidance_profiles as gp

    assert hasattr(gp, "FeasibleEnvelopeSampler")
    assert hasattr(gp, "is_mission_feasible")
    return gp


@pytest.fixture(scope="session")
def env_factory(repo_root: Path) -> Callable[..., Any]:
    from core.environment_hazards import EnvConfig, EnvironmentHazards

    def _make(body: str = "Moon", seed: int = 42, **env_cfg_kwargs: Any) -> EnvironmentHazards:
        cfg = EnvConfig(body=body, **env_cfg_kwargs)
        return EnvironmentHazards(body_name=body, config=cfg, seed=seed)

    return _make


@pytest.fixture(scope="session")
def vehicle_factory(repo_root: Path) -> Any:
    from core.vehicle_assembler import VehicleAssembler

    class _VehicleFactory:
        def __init__(self) -> None:
            self.assembler = VehicleAssembler()

        def assemble(self, part_ids: List[str], payload_mass_kg: float = 1200.0) -> Any:
            return self.assembler.assemble(part_ids, payload_mass_kg=payload_mass_kg)

        def canonical_stack(self, stack_key: str, payload_mass_kg: float = 1200.0) -> Any:
            return self.assembler.assemble(list(VEHICLE_STACKS[stack_key]), payload_mass_kg=payload_mass_kg)

        def __call__(self, part_ids_or_key: Any, payload_mass_kg: float = 1200.0) -> Any:
            if isinstance(part_ids_or_key, str):
                return self.canonical_stack(part_ids_or_key, payload_mass_kg=payload_mass_kg)
            return self.assemble(list(part_ids_or_key), payload_mass_kg=payload_mass_kg)

    return _VehicleFactory()


@pytest.fixture(scope="function")
def gym_env_factory(repo_root: Path) -> Callable[..., Any]:
    from ai_gnc.rocket_gym_env import RocketLanding6DOFEnv

    def _make(body: str = "Moon", dt: float = 0.02, **kwargs: Any) -> RocketLanding6DOFEnv:
        return RocketLanding6DOFEnv(body=body, dt=dt, **kwargs)

    return _make


@pytest.fixture(scope="function")
def teacher_policy(repo_root: Path) -> Any:
    from ai_gnc.pinn_teacher import TFCGuidanceTeacher

    return TFCGuidanceTeacher()


@pytest.fixture(scope="session")
def onnx_controller(repo_root: Path, artifacts_dir: Path) -> Any:
    from ai_gnc.embedded_inference import EmbeddedFlightController

    onnx_path = artifacts_dir / "flight_student.onnx"
    assert onnx_path.exists(), f"Missing ONNX flight policy: {onnx_path}"
    size_bytes = onnx_path.stat().st_size
    assert 0 < size_bytes < 50 * 1024, f"ONNX artifact must be < 50 KB, got {size_bytes} B"

    ctrl = EmbeddedFlightController(onnx_path)
    sample = np.zeros(EXPECTED_OBS_DIM, dtype=np.float32)
    act = ctrl.predict(sample)
    assert act.shape == (EXPECTED_ACT_DIM,), f"Expected ({EXPECTED_ACT_DIM},), got {act.shape}"
    assert np.all(np.isfinite(act))
    return ctrl


@pytest.fixture(scope="session")
def c99_step_fn(artifacts_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Callable[[np.ndarray], np.ndarray]:
    header_path = artifacts_dir / "flight_controller.h"
    build_dir = tmp_path_factory.mktemp("c99_e2e")
    return compile_c99_header(header_path, build_dir)


@pytest.fixture(scope="function")
def api_client(repo_root: Path) -> Iterable[Any]:
    from fastapi.testclient import TestClient
    from backend.api_server import app

    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def kaggle_evidence(artifacts_dir: Path) -> Dict[str, Any]:
    state_path = artifacts_dir / "training_state.json"
    metrics_path = artifacts_dir / "training_metrics.jsonl"
    assert state_path.exists(), f"Missing Kaggle training_state.json: {state_path}"
    assert metrics_path.exists(), f"Missing Kaggle training_metrics.jsonl: {metrics_path}"

    state = json.loads(state_path.read_text(encoding="utf-8"))
    metrics_lines = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics_lines) > 0, "training_metrics.jsonl is empty"

    session_dirs = sorted(
        [p for p in (artifacts_dir / "sessions").glob("session_*") if p.is_dir()],
        key=lambda p: int(re.search(r"(\d+)$", p.name).group(1)) if re.search(r"(\d+)$", p.name) else 0,
    )
    sessions: List[Dict[str, Any]] = []
    for sdir in session_dirs:
        s_state_file = sdir / "training_state.json"
        s_log_file = sdir / "aether-gnc-train.log"
        s_entry: Dict[str, Any] = {
            "dir": sdir,
            "state": json.loads(s_state_file.read_text(encoding="utf-8")) if s_state_file.exists() else None,
            "log_text": s_log_file.read_text(encoding="utf-8", errors="replace") if s_log_file.exists() else "",
        }
        sessions.append(s_entry)

    root_log = artifacts_dir / "aether-gnc-train.log"
    return {
        "state": state,
        "metrics": metrics_lines,
        "sessions": sessions,
        "root_log_text": root_log.read_text(encoding="utf-8", errors="replace") if root_log.exists() else "",
    }


@pytest.fixture(scope="function")
def rollout_runner() -> Callable[..., Dict[str, Any]]:
    def _run(
        env: Any,
        policy_fn: Callable[[np.ndarray], np.ndarray],
        max_steps: int = 2500,
        seed: Optional[int] = None,
        randomize: bool = False,
        reset_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        kw = dict(reset_kwargs or {})
        if seed is not None:
            kw["seed"] = seed
        kw.setdefault("randomize", randomize)
        try:
            obs, info = env.reset(**kw)
        except TypeError:
            kw.pop("randomize", None)
            obs, info = env.reset(**kw)

        assert env.state is not None
        m_prop_0 = float(env.state.m_prop)
        m_rcs_0 = float(env.state.m_rcs)

        traj_r = [env.state.r.copy()]
        traj_v = [env.state.v.copy()]
        traj_q = [env.state.q.copy()]
        traj_omega = [env.state.omega.copy()]
        traj_actions: List[np.ndarray] = []
        traj_throttle: List[float] = []
        traj_mdot_main: List[float] = []
        traj_mdot_rcs: List[float] = []

        terminated = False
        truncated = False
        total_reward = 0.0
        min_alt_m = float(env.state.r[2])
        last_info: Dict[str, Any] = dict(info) if isinstance(info, dict) else {}

        for _ in range(max_steps):
            act = np.asarray(policy_fn(obs), dtype=np.float32)
            traj_actions.append(act.copy())
            obs, reward, term, trunc, step_info = env.step(act)
            total_reward += float(reward)
            last_info = dict(step_info) if isinstance(step_info, dict) else {}

            st = env.state
            traj_r.append(st.r.copy())
            traj_v.append(st.v.copy())
            traj_q.append(st.q.copy())
            traj_omega.append(st.omega.copy())
            min_alt_m = min(min_alt_m, float(st.r[2]))

            if "throttle" in last_info:
                traj_throttle.append(float(last_info["throttle"]))
            else:
                traj_throttle.append(float(np.clip(act[2], -1.0, 1.0)))
            if "mdot_main" in last_info:
                traj_mdot_main.append(float(last_info["mdot_main"]))
            if "mdot_rcs" in last_info:
                traj_mdot_rcs.append(float(last_info["mdot_rcs"]))

            if term or trunc:
                terminated = bool(term)
                truncated = bool(trunc)
                break

        st_end = env.state
        terrain_z = float(env.env.terrain_elevation(float(st_end.r[0]), float(st_end.r[1])))
        agl_end = float(st_end.r[2]) - terrain_z
        miss_m = float(np.linalg.norm(st_end.r[0:2]))
        vz_m_s = float(st_end.v[2])
        vxy_m_s = float(np.linalg.norm(st_end.v[0:2]))
        tilt_deg = quat_tilt_deg(st_end.q)
        omega_norm = float(np.linalg.norm(st_end.omega))

        return {
            "miss_m": miss_m,
            "vz_m_s": vz_m_s,
            "vxy_m_s": vxy_m_s,
            "tilt_deg": tilt_deg,
            "omega_norm": omega_norm,
            "agl_m": agl_end,
            "terrain_z": terrain_z,
            "fuel_rem_kg": float(st_end.m_prop),
            "rcs_rem_kg": float(st_end.m_rcs),
            "m_prop_0": m_prop_0,
            "m_rcs_0": m_rcs_0,
            "terminated": terminated,
            "truncated": truncated,
            "steps": len(traj_actions),
            "min_alt_m": min_alt_m,
            "total_reward": total_reward,
            "last_reward": float(reward) if traj_actions else 0.0,
            "r_td": st_end.r.copy(),
            "v_td": st_end.v.copy(),
            "q_td": st_end.q.copy(),
            "traj_r": np.asarray(traj_r, dtype=np.float64),
            "traj_v": np.asarray(traj_v, dtype=np.float64),
            "traj_q": np.asarray(traj_q, dtype=np.float64),
            "traj_omega": np.asarray(traj_omega, dtype=np.float64),
            "traj_actions": np.asarray(traj_actions, dtype=np.float32),
            "traj_throttle": np.asarray(traj_throttle, dtype=np.float64),
            "traj_mdot_main": np.asarray(traj_mdot_main, dtype=np.float64),
            "traj_mdot_rcs": np.asarray(traj_mdot_rcs, dtype=np.float64),
            "last_info": last_info,
        }

    return _run


@pytest.fixture(scope="session")
def smoke_train_session(repo_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    base_dir = tmp_path_factory.mktemp("smoke_train_e2e")
    art_dir = base_dir / "artifacts"
    ckpt_dir = base_dir / "checkpoints"
    art_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd1 = [
        sys.executable,
        "-m",
        "ai_gnc.train_kaggle",
        "--smoke",
        "--max-hours",
        "0.01",
        "--artifacts-dir",
        str(art_dir),
        "--checkpoint-dir",
        str(ckpt_dir),
    ]
    t0 = time.perf_counter()
    res1 = subprocess.run(cmd1, cwd=str(repo_root), capture_output=True, text=True, timeout=60)
    elapsed1 = time.perf_counter() - t0
    assert res1.returncode == 0, f"Smoke session 1 failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

    state_file = ckpt_dir / "training_state.json"
    if not state_file.exists():
        state_file = art_dir / "training_state.json"
    assert state_file.exists(), "training_state.json missing after smoke session 1"
    state1 = json.loads(state_file.read_text(encoding="utf-8"))

    cmd2 = [
        sys.executable,
        "-m",
        "ai_gnc.train_kaggle",
        "--smoke",
        "--resume",
        "--max-hours",
        "0.01",
        "--artifacts-dir",
        str(art_dir),
        "--checkpoint-dir",
        str(ckpt_dir),
    ]
    t1 = time.perf_counter()
    res2 = subprocess.run(cmd2, cwd=str(repo_root), capture_output=True, text=True, timeout=60)
    elapsed2 = time.perf_counter() - t1
    assert res2.returncode == 0, f"Smoke resume session 2 failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"

    state2 = json.loads(state_file.read_text(encoding="utf-8"))

    metrics_file = ckpt_dir / "training_metrics.jsonl"
    if not metrics_file.exists():
        metrics_file = art_dir / "training_metrics.jsonl"

    return {
        "base_dir": base_dir,
        "artifacts_dir": art_dir,
        "checkpoint_dir": ckpt_dir,
        "elapsed_s_1": elapsed1,
        "elapsed_s_2": elapsed2,
        "stdout_1": res1.stdout,
        "stdout_2": res2.stdout,
        "state_1": state1,
        "state_2": state2,
        "state_file": state_file,
        "metrics_file": metrics_file,
        "ckpt_latest": ckpt_dir / "ckpt_latest.pt",
        "onnx_path": art_dir / "flight_student.onnx",
        "header_path": art_dir / "flight_controller.h",
    }


@pytest.fixture(scope="session")
def mc_suite_result(
    repo_root: Path,
    artifacts_dir: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> Dict[str, Any]:
    from ai_gnc.mc_evaluator import run_mc_and_parity_suite

    onnx_path = artifacts_dir / "flight_student.onnx"
    assert onnx_path.exists(), f"Missing ONNX artifact for MC suite: {onnx_path}"
    ckpt_best = artifacts_dir / "ckpt_best.pt"
    ckpt_latest = artifacts_dir / "ckpt_latest.pt"
    ckpt_path = ckpt_best if ckpt_best.exists() else (ckpt_latest if ckpt_latest.exists() else None)

    out_dir = tmp_path_factory.mktemp("mc_suite_e2e")
    header_src = artifacts_dir / "flight_controller.h"
    if header_src.exists():
        shutil.copy2(header_src, out_dir / "flight_controller.h")

    result = run_mc_and_parity_suite(
        onnx_path=onnx_path,
        artifacts_dir=out_dir,
        ckpt_path=ckpt_path,
        n_mc=200,
        n_ood=40,
        seed=42,
    )
    return {
        "result": result,
        "out_dir": out_dir,
        "summary_json": out_dir / "mc_evaluation_summary.json",
    }
