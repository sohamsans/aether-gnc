# XYZ Deliverable — AETHER-GNC (`d:\PINNACLE`)

- **Project Title:** AETHER-GNC — Autonomous 6-DOF Powered-Descent & Embedded GNC
- **Category:** Autonomous Systems
- **Verified Links:**
  - GitHub: Not yet pushed (local `d:\PINNACLE`)
  - Live Netlify URL: None (Desktop Mission Control UI + Embedded C99/ONNX)
- **Verified Tech Stack:** Python, PyTorch, ONNX, C99, NumPy, SciPy, pytest
- **Hard Verified Metrics:**
  - Non-E2E `pytest` suite (`--ignore=tests/e2e`): **37 passed, 2 failed** in `207.42s` (remaining failures in `tests/test_teacher_closed_loop.py` for `HOVERSLAM` pass rate `4/9 < 80%`).
  - Embedded target: `< 50 KB` INT8 ONNX / C99 header (`flight_controller.h`).
- **Google XYZ Resume Bullets:**
  - **Option A (Aerospace/Core Focus):** Built a 6-DOF quaternion powered-descent GNC simulator with TVC, RCS, differential throttle, and grid-fin control allocation, passing 37/39 core tests.
  - **Option B (Software/Systems Focus):** Engineered a modular Python GNC & astrodynamics platform with Moore-Penrose control allocation and PINN/PPO distillation to `< 50 KB` INT8 ONNX/C99.
- **Portfolio Card Summary (sohamsans.in):**
  Modular 6-DOF quaternion powered-descent GNC and astrodynamics platform featuring swappable TVC, cold-gas RCS, differential throttle, and aerodynamic grid-fin actuators with PINN/PPO distillation to INT8 ONNX/C99.
  - Badges: `6-DOF GNC` · `PINN + PPO` · `INT8 ONNX/C99`
- **NDA / Accuracy Flags:**
  - Milestone 2 closed-loop `HOVERSLAM` tuning is in progress (`37/39` non-E2E tests passing); all trajectories are simulated.

## Simulation Results

![AETHER-GNC Powered-Descent Trajectory & Velocity Profile](docs/plots/aether_gnc_descent.png)

