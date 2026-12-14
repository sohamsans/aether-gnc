# AETHER-GNC (`d:\PINNACLE`) — Agent Handoff Memory

## 1. Core Objectives
- **Goal:** Upgrade `AETHER-GNC` to an industry-ready 6-DOF rocket/lander GNC system that lands smoothly at `(0, 0, 0)` across varied gravity, wind, drag (`Cd`), and landing profile modes (`POWERED_PRECISION`, `HOVERSLAM`, `GLIDESLOPE_AERO`, `DIVERT_PRECISION`).
- **Constraints:**
  - **Remote Kaggle GPU Training (`>= 10h`):** All heavy training runs remotely on Kaggle (`sohamsans/aether-gnc-train`, token in `~/.kaggle/access_token`) via `kaggle_bridge/sync_and_push.py` — never run heavy training locally.
  - **Embedded Deployment:** Export `< 50 KB` ONNX (`artifacts/flight_student.onnx`) + zero-dependency C99 header (`artifacts/flight_controller.h`), `< 0.2 ms` CPU inference.
  - **Desktop App:** Standalone monochrome Mission Control UI (`desktop_app.py` / `AETHER-GNC.bat`).

## 2. Completed & Verified
- **Plan & 5x Review:** `PROJECT.md`, `IMPLEMENTATION_PLAN.md`, and `PLAN_REVIEW_LOG.md` (`5/5` checks resolved).
- **Milestone 1 (PASSED — `CLEAN` / `APPROVE` / `CONFIRMED`):**
  - 6-DOF quaternion physics, planetary thermodynamics, step-consistent wind, vehicle aerodynamics (`core/dynamics_6dof.py`, `core/environment_hazards.py`, `core/vehicle_assembler.py`, `configs/celestial_bodies.json`, `configs/parts_catalog.json`).
  - 2-stage Control Allocator (`actuators/base_actuator.py`, `tvc_gimbal.py`, `cold_gas_rcs.py`, `differential_throttle.py`, `aero_grid_fins.py`).
- **E2E Test Suite (PASSED — `TEST_READY.md`):**
  - `192/192` opaque-box E2E tests collected across `tests/e2e/test_tier1..4*.py` (Features F01–F16).
- **Current Non-E2E Test Status:** `34/35` passing (`python -m pytest --ignore=tests/e2e -v`).

## 3. In Progress & Remaining
- **Milestone 2 (Active):**
  - Tasks 2.1–2.3 implemented (`OBS_DIM=56`, `ai_gnc/pinn_teacher.py`, `core/scvx_guidance.py`, `ai_gnc/rocket_gym_env.py`, feasible envelope).
  - **Remaining M2 fix:** `tests/test_teacher_closed_loop.py::test_tfc_teacher_closed_loop_all_modes_and_yaw` (tuning `HOVERSLAM` / `GLIDESLOPE_AERO` on Titan/Mars & RCS conservation).
- **Milestone 3 (Pending):**
  - Vectorized GPU sim (`TorchBatch6DOFEnv`), PPO + PINN/DAgger training, ONNX/C99 parity verification, and `>= 10h` chained remote Kaggle GPU training.
- **Final Gate:** Run full `python -m pytest -v` (including `tests/e2e/`) + regenerate `artifacts/mission_viability_report.md` and landing GIFs.

## 4. Quick Commands
- Run non-E2E tests: `python -m pytest --ignore=tests/e2e -v`
- Run E2E tests: `python -m pytest tests/e2e -v`
- Push Kaggle job: `$env:KAGGLE_API_TOKEN="KGAT_96bc4c7dadcbab83d6f50f9293c55852"; python kaggle_bridge/sync_and_push.py sohamsans`
- Launch desktop app: `python desktop_app.py` (or `AETHER-GNC.bat`)
