# MASTER_PROJECT_PLAN.md
**Project Name:** AETHER-GNC (Autonomous Embedded Trajectory, Hybrid-Physics & Entry Rocket Guidance, Navigation, and Control)  
**Domain:** Rocket Propulsion, Orbital Mechanics / Astrodynamics, 6-DOF Rigid-Body GNC, and Embedded Physics-Informed AI  
**Execution Split:** Local Authoring & Lightweight WebGL Presentation (Antigravity + Browser) | Cloud Heavy Compute, Dataset Factory & Model Distillation (Kaggle T4 GPU + 30 GB RAM)  
**Target Deployment:** Real Embedded Flight Computers (`INT8` ONNX / C99 header `< 50 KB`, `< 0.2 ms` inference) + 3D Mission Control Presentation Suite  

---

## 0. ANTIGRAVITY AGENT SYSTEM PROMPT (INJECT INTO IDE RULES)

> **ROLE:** You are a Principal Aerospace Propulsion Engineer, Astrodynamics Architect, and Embedded GNC Flight-Software Developer.  
> **OBJECTIVE:** Build **AETHER-GNC**, a modular, open-source-backed mission design, KSP-style vehicle assembly, STK-equivalent astrodynamics, and autonomous 6-DOF powered-descent platform.  
> **MANDATORY ARCHITECTURAL INVARIANTS:**
> 1. **Exact Rocket Propulsion Physics (Zero Black-Box Hallucinations):** Every trajectory, throttle schedule, and propellant mass budget must enforce variable-mass rocket dynamics ($\dot{m} = -T/(I_{sp}g_0)$), nozzle back-pressure thrust $T = \dot{m}v_e + (p_e - p_a)A_e$, Tsiolkovsky $\Delta v$ budgets, and quaternion 6-DOF Euler rigid-body mechanics.
> 2. **Kaggle-First Heavy Compute:** Never run multi-epoch neural training, large NASA DEM terrain preprocessing, or Monte Carlo sweeps locally. Package all heavy compute into `kaggle_jobs/` and execute remotely on Kaggle (`NvidiaTeslaT4`) via `kaggle_bridge/sync_and_push.py`, pulling back only compact trained artifacts (`flight_student.onnx`, `flight_controller.h`, telemetry benchmarks) into `artifacts/`.
> 3. **Flight-Ready Embedded AI (< 50 KB):** Train a high-capacity Physics-Informed + PPO Teacher network on Kaggle across randomized vehicle assemblies and environments, then distill and quantize it into a tiny Student MLP (`24 -> 64 -> 64 -> 6`, `< 6,000` parameters, `INT8` quantized) with a zero-dependency C99 header (`flight_controller.h`) suitable for STM32/ESP32/Raspberry Pi flight hardware.
> 4. **Open-Source STK & KSP Fusion:** Replicate Ansys STK mission planning using open-source **CesiumJS** (3D globe + free NASA GIBS / Moon-Mars DEM / OpenStreetMap imagery), **poliastro / lamberthub / jplephem**, and **NASA GMAT** script export, paired with a **Kerbal Space Program (KSP)**-style snap-together 3D vehicle builder (`Three.js` + `Trimesh`).
> 5. **Universal Morphology Adaptation:** Whenever a user builds a custom rocket in the UI, dynamically compute wet/dry mass, shifting Center of Gravity $CG(t)$, time-varying Inertia Tensor $\mathbf{I}(t)$, and actuator availability masks, passing these invariants into the AI controller and Control Allocation Matrix ($\mathbf{B}^\dagger$) so any custom assembly lands accurately without retraining.

---

## 1. REQUIRED AGENT SKILLS & TECHNICAL COMPETENCIES

Antigravity must apply these six specialized skills across the repository:

1. **Skill 1 — Rocket Propulsion, Contingency & Material Sizing (`propulsion_sizing`)**
   * Compute mission $\Delta v$ budgets from user objectives (destination, payload mass $m_{pay}$, payload fairing volume $V_{pay}$).
   * Size propellant mass $m_{prop}$, tank dimensions from propellant bulk density $\rho_{prop}$, required thrust $T_{req}$ enforcing safe liftoff & terminal $T/W$ ratios, and contingency reserves (Flight Performance Reserve + Unusable Residual + Cryogenic Boil-off).
   * Validate structural & thermal limits against selected airframe materials (Al-Li 2195, Stainless Steel 304L, Carbon-Carbon + PICA-X TPS, Inconel 718) checking Max-Q dynamic pressure ($q = \frac{1}{2}\rho v^2$) and Sutton-Graves convective stagnation heat flux ($\dot{q}_s = k \sqrt{\rho / R_n}\, v^3$).
2. **Skill 2 — Open-Source STK Astrodynamics & Orbit Selection (`stk_astrodynamics`)**
   * Solve interplanetary and cislunar transfers using Patched Conics and Izzo's Lambert solver (`lamberthub` / `astropy` / `jplephem`).
   * Generate launch window Porkchop matrices, optimize parking/capture orbits balancing Oberth efficiency against NASA ORDEM statistical orbital debris flux, and export `.script` files compatible with **NASA GMAT**.
3. **Skill 3 — KSP-Style Modular Vehicle Assembly & 6-DOF Physics (`ksp_dynamics_6dof`)**
   * Build a parametric parts graph (Nosecones, Fairings, Cryo/Hypergolic Tanks, Main Engines, 2-Axis TVC Gimbals, Cold-Gas $N_2$ RCS Pods, Differential Engine Clusters, Grid Fins, Landing Legs).
   * Recompute composite mass $m(t)$, shifting $CG(t)$ as propellant drains, and full $3\times3$ Inertia Tensor $\mathbf{I}(t)$ via parallel-axis theorem at every RK4 timestep.
   * Integrate quaternion attitude kinematics ($\dot{\mathbf{q}} = \frac{1}{2}\mathbf{q} \otimes [0, \boldsymbol{\omega}]$) and Euler rotational equations ($\mathbf{I}(t)\dot{\boldsymbol{\omega}} + \boldsymbol{\omega} \times (\mathbf{I}(t)\boldsymbol{\omega}) = \boldsymbol{\tau}_{total}$).
4. **Skill 4 — Swappable Actuator Modules & Control Allocation (`actuator_plugins`)**
   * Implement 4 independent, mix-and-match actuator modules routed through a Moore-Penrose pseudoinverse **Control Allocation Matrix $\mathbf{B}^\dagger$**:
     * **Module 1 (`tvc_gimbal.py`):** 2-axis electromechanical nozzle gimbal $(\delta_p, \delta_y) \in [-\delta_{max}, +\delta_{max}]$ with servo slew-rate limits $\dot{\delta}_{max}$.
     * **Module 2 (`cold_gas_rcs.py`):** Multi-pod Nitrogen ($N_2$) / Helium cold-gas thrusters firing opposing couples for 3-axis roll/pitch/yaw and translation puffs, tracking separate RCS tank depletion $m_{rcs}(t)$.
     * **Module 3 (`differential_throttle.py`):** Asymmetric throttling $\eta_i \in [\eta_{min}, 1.0]$ across 3, 4, or 9 fixed engines to generate pitch/yaw moments without gimbal hardware.
     * **Module 4 (`aero_grid_fins.py`):** Deployable aerodynamic grid fins generating normal control forces proportional to $q = \frac{1}{2}\rho v^2$ (active in Earth/Mars atmospheres; automatically zeroed in lunar vacuum).
5. **Skill 5 — Physics-Informed Teacher AI & Embedded Student Distillation (`kaggle_embedded_ai`)**
   * **Teacher Stage (`pinn_teacher.py`):** Hard-constrained Theory of Functional Connections (TFC) PINN (guaranteeing exact terminal touchdown $\mathbf{r}(t_f)=\mathbf{r}_{pad}, \mathbf{v}(t_f)=\mathbf{0}$ with free final time $t_f$) + Morphology-Conditioned PPO/SAC residual controller trained on Kaggle T4 GPU.
   * **Data Factory (`real_synthetic_dataset.py`):** Fuses real open-source NASA datasets (JPL DE440 ephemerides, NASA PDS LOLA/MOLA Moon & Mars elevation grids, US Standard 1976 & Mars-GRAM atmospheric profiles, NASA Morpheus/Apollo descent telemetry) with millions of synthetic Monte Carlo KSP assemblies, wind gusts, debris reroutes, and engine-out faults.
   * **Distillation Stage (`flight_student_distill.py`):** Compresses Teacher policy into a compact `24 -> 64 -> 64 -> 6` Student MLP, quantizes to `INT8` ONNX (`< 50 KB`), and generates a standalone C99 header (`flight_controller.h`) for real embedded flight hardware.
6. **Skill 6 — Kaggle CLI Automation & 3D WebGL Mission Control GUI (`kaggle_gui_suite`)**
   * Automate Kaggle kernel creation, GPU push, status polling, artifact download (`kaggle_bridge/sync_and_push.py`), and optional live Kaggle-hosted simulation tunneling via `cloudflared`.
   * Build a 60 FPS browser Mission Control presentation suite (`CesiumJS` STK Globe + `Three.js` KSP Rocket Builder & 3D Landing Viewer + NASA OpenMCT-inspired telemetry HUD).

---

## 2. COMPLETE REPOSITORY STRUCTURE

```text
aether-gnc/
├── MASTER_PROJECT_PLAN.md                  # Complete architectural & agent specification
├── requirements.txt                        # Lightweight Python dependencies (local & Kaggle)
├── README.md                               # Quickstart, Kaggle setup & embedded deployment guide
│
├── configs/                                # Open-Source Aerospace Reference Databases
│   ├── parts_catalog.json                  # KSP-style parametric parts (tanks, engines, TVC, RCS, fins, legs)
│   ├── celestial_bodies.json               # Earth, Moon, Mars, Europa, Titan (mu, R, g0, atmosphere scale height)
│   ├── propellants.json                    # NASA CEA-derived Isp_vac, Isp_sl, Ve, bulk density, mixture ratio
│   └── materials.json                      # Al-Li 2195, SS 304L, Carbon-Carbon TPS, Inconel 718 (max T, Max-Q, density)
│
├── core/                                   # Core Propulsion, Astrodynamics & 6-DOF Physics Engine
│   ├── __init__.py
│   ├── mission_spec_solver.py              # Objective + payload mass/vol + safety margins -> full rocket spec
│   ├── stk_astrodynamics.py                # Lambert/Hohmann transfers, Porkchop matrix, debris avoidance, GMAT export
│   ├── vehicle_assembler.py                # Parts graph -> live wet/dry mass, CG(t), Inertia Tensor I(t), stability
│   ├── environment_hazards.py              # Planetary DEM terrain elevation, wind gusts, atmospheric density, debris
│   └── dynamics_6dof.py                    # Quaternion 6-DOF RK4 integrator with variable mass & shifting CG
│
├── actuators/                              # Pluggable 6-DOF Control Modules (Mix & Match)
│   ├── __init__.py
│   ├── base_actuator.py                    # Abstract actuator base + Moore-Penrose ControlAllocator (B+)
│   ├── tvc_gimbal.py                       # Case 1: 2-axis electromechanical nozzle gimbal + slew-rate limiter
│   ├── cold_gas_rcs.py                     # Case 2: Cold-gas N2/He RCS pods (3-axis attitude + translation)
│   ├── differential_throttle.py            # Case 3: Multi-engine cluster differential throttling
│   └── aero_grid_fins.py                   # Case 4: Dynamic-pressure aerodynamic grid fins
│
├── ai_gnc/                                 # Physics-Informed AI, Kaggle Data Factory & Embedded Export
│   ├── __init__.py
│   ├── pinn_teacher.py                     # Hard-constrained TFC PINN (free tf) + Morphology-Conditioned PPO Teacher
│   ├── flight_student_distill.py           # Teacher->Student distillation, INT8 ONNX (<50 KB) & C99 header export
│   ├── real_synthetic_dataset.py           # NASA DEM/ephemeris/telemetry loader + synthetic KSP Monte Carlo generator
│   ├── embedded_inference.py               # Lightweight <0.2 ms CPU ONNX runtime wrapper for real-time GNC loop
│   └── train_kaggle.py                     # Unified training + distillation + benchmark script for Kaggle T4 GPU
│
├── kaggle_bridge/                          # Local-to-Kaggle Cloud Execution Automation
│   ├── sync_and_push.py                    # Packages repo -> pushes to Kaggle GPU -> polls -> downloads artifacts/
│   ├── kernel-metadata.template.json       # Kaggle CLI metadata template (NvidiaTeslaT4 + Internet enabled)
│   └── kaggle_live_server.ipynb            # Runs FastAPI + 6-DOF AI live on Kaggle GPU via cloudflared tunnel
│
├── backend/                                # Lightweight FastAPI + WebSocket Telemetry Server
│   ├── __init__.py
│   └── api_server.py                       # REST endpoints (sizing, STK orbits, assembly) + 60 Hz WebSocket stream
│
├── frontend/                               # 3D Mission Control & Presentation Suite (Zero Heavy Game Engines)
│   ├── index.html                          # NASA OpenMCT-inspired dark aerospace presentation UI
│   ├── styles.css                          # Telemetry cards, attitude navball HUD, responsive layout
│   └── js/
│       ├── app.js                          # Backend switcher (Kaggle Tunnel URL vs Local), tab & playback state
│       ├── ksp_builder_3d.js               # Three.js snap-together rocket builder + live CG/CP/Thrust vectors
│       ├── cesium_stk_orbit.js             # CesiumJS 3D globe with free NASA GIBS / Moon-Mars DEM / OSM tiles
│       └── landing_presentation_3d.js      # 60 FPS 3D 6-DOF landing playback (exhaust plumes, RCS puffs, gimbal)
│
├── artifacts/                              # Pulled from Kaggle: flight_student.onnx, flight_controller.h, plots
└── tests/                                  # Automated Physics, Actuator & Embedded Latency Verification
    ├── test_propulsion_and_6dof.py         # Verifies Tsiolkovsky mass conservation & quaternion norm preservation
    ├── test_actuators_independent.py       # Verifies TVC-only, RCS-only, Diff-Throttle-only & Grid-Fin stability
    └── test_embedded_student.py            # Verifies <50 KB model size, <0.2 ms CPU latency & <0.5 m landing error

```

---

## 3. DETAILED MODULE & DATA SPECIFICATIONS

### 3.1 Open-Source Reference Databases (`configs/`)

* **`parts_catalog.json`:** Defines modular KSP-style components with `id`, `category` (`nosecone`, `payload_bay`, `tank`, `engine`, `tvc`, `rcs_pod`, `grid_fin`, `landing_leg`), `dry_mass_kg`, `height_m`, `diameter_m`, `max_thrust_n`, `isp_vac_s`, `isp_sl_s`, `gimbal_deg`, `max_temp_k`, and `mesh_profile`.
* **`celestial_bodies.json`:** Earth ($\mu = 3.986\times 10^{14}$, $g_0 = 9.81$, $R = 6371\text{ km}$, US76 atmosphere), Moon ($\mu = 4.905\times 10^{12}$, $g_0 = 1.62$, $R = 1737.4\text{ km}$, vacuum), Mars ($\mu = 4.283\times 10^{13}$, $g_0 = 3.72$, $R = 3389.5\text{ km}$, $\text{CO}_2$ exponential atmosphere), Europa, and Titan.
* **`propellants.json`:** `LOX_LCH4` ($I_{sp,vac}=363\text{ s}$, $\rho_{bulk}=825\text{ kg/m}^3$), `LOX_RP1` ($I_{sp,vac}=348\text{ s}$, $\rho_{bulk}=1020\text{ kg/m}^3$), `N2O4_MMH` ($I_{sp,vac}=320\text{ s}$, $\rho_{bulk}=1180\text{ kg/m}^3$), and `COLD_GAS_N2` ($I_{sp}=70\text{ s}$, $\rho_{bulk}=280\text{ kg/m}^3$ at 300 bar).
* **`materials.json`:** `AL_LI_2195` ($\rho=2700\text{ kg/m}^3$, $T_{max}=450\text{ K}$, $q_{max}=45\text{ kPa}$), `SS_304L` ($\rho=8000\text{ kg/m}^3$, $T_{max}=1100\text{ K}$, $q_{max}=85\text{ kPa}$), `CARBON_CARBON_TPS` ($\rho=1850\text{ kg/m}^3$, $T_{max}=1950\text{ K}$, $q_{max}=70\text{ kPa}$), and `INCONEL_718` ($\rho=8190\text{ kg/m}^3$, $T_{max}=1250\text{ K}$, $q_{max}=95\text{ kPa}$).

### 3.2 Core Physics & Mission Engineering (`core/`)

1. **`mission_spec_solver.py`:**
* **Inputs:** `target_body`, `landing_lat_lon`, `payload_mass_kg`, `payload_volume_m3`, `propellant_id`, `material_id`, `contingency_fraction` (e.g., `0.10` = 10% reserve), `weather_severity` (`0.0` to `1.0`), `debris_density_factor` (`0.0` to `1.0`).
* **Calculations:**
* Computes $\Delta v_{total} = \Delta v_{transfer} + \Delta v_{capture} + \Delta v_{deorbit} + \Delta v_{descent} \cdot (1 + f_{contingency} + 0.08 \cdot \text{weather\_severity}) + \Delta v_{debris\_avoid}$.
* Solves inverse Tsiolkovsky relation with structural inert mass fraction $\epsilon$ from `materials.json` to output `wet_mass_kg`, `dry_mass_kg`, `propellant_mass_kg`, `contingency_fuel_kg`, `required_thrust_n`, and `recommended_parts_list`.
* Flags thermal/structural warnings if entry stagnation temperature $T_{stag}$ or dynamic pressure $q$ exceeds the selected material's limit.




2. **`stk_astrodynamics.py`:**
* Computes departure/arrival planetary state vectors using `astropy` / `jplephem` (with lightweight analytical Keplerian fallback so offline mode never breaks).
* Solves Izzo's Lambert problem (`lamberthub`) across a launch-date $\times$ time-of-flight grid to output optimal transfer orbit elements $(a, e, i, \Omega, \omega, \nu)$, Porkchop $\Delta v$ contours, parking orbit altitude avoiding high-flux orbital debris shells, and a downloadable **NASA GMAT `.script**` mission file.


3. **`vehicle_assembler.py`:**
* Takes a list of snapped parts from the KSP builder and computes at any fill level $\alpha \in [0, 1]$:
* Total mass $m(\alpha) = m_{dry} + \alpha m_{prop} + \alpha_{rcs} m_{rcs}$.
* Longitudinal Center of Gravity $z_{cg}(\alpha) = \frac{1}{m(\alpha)} \sum_i m_i(\alpha)\, z_i$.
* Principal Moments of Inertia $(I_{xx}(\alpha), I_{yy}(\alpha), I_{zz}(\alpha))$ using cylindrical shell/solid inertia formulas + parallel-axis theorem $I_i + m_i (z_i - z_{cg})^2$.
* **Actuator Availability Mask:** `[has_tvc, has_rcs, has_diff_throttle, has_grid_fins]` + automatic control authority check (warns user if single-engine TVC lacks roll control).




4. **`dynamics_6dof.py`:**
* State vector $\mathbf{x} = [\mathbf{r} \in \mathbb{R}^3,\; \mathbf{v} \in \mathbb{R}^3,\; \mathbf{q} \in \mathbb{R}^4,\; \boldsymbol{\omega} \in \mathbb{R}^3,\; m_{prop},\; m_{rcs}] \in \mathbb{R}^{15}$.
* Integrates translational forces (gravity + thrust + aerodynamic drag/lift + wind gust disturbance), quaternion attitude derivative $\dot{\mathbf{q}} = \frac{1}{2}\Omega(\boldsymbol{\omega})\mathbf{q}$ with unit-norm renormalization, and variable-mass rotational dynamics via 4th-order Runge-Kutta (RK4) at $\Delta t = 0.02\text{ s}$ (50 Hz control loop).



### 3.3 Swappable 6-DOF Actuator Suite (`actuators/`)

* **`base_actuator.py` (`ControlAllocator`):**
* Assembles the $6 \times N_{act}$ Control Effectiveness Matrix $\mathbf{B}$ from whichever actuators the user attached in the KSP builder.
* Solves $\mathbf{u} = \text{clip}(\mathbf{B}^\dagger [\mathbf{F}_{des};\, \boldsymbol{\tau}_{des}],\, \mathbf{u}_{min},\, \mathbf{u}_{max})$ so the neural network outputs unified 6-DOF wrench commands $(\mathbf{F}_{des}, \boldsymbol{\tau}_{des})$ regardless of hardware configuration.


* **`tvc_gimbal.py`:** Models 2-axis nozzle deflection $(\delta_p, \delta_y)$ with first-order servo actuator lag and slew-rate saturation, producing torque $\boldsymbol{\tau} = \mathbf{r}_{nozzle \to cg}(t) \times \mathbf{T}$.
* **`cold_gas_rcs.py`:** Models discrete/PWM cold-gas $N_2$ thruster pods placed at nose and tail stations, generating pure couples around Roll, Pitch, and Yaw plus lateral translation bursts while deducting $m_{rcs}$.
* **`differential_throttle.py`:** Modulates individual engine throttles $\eta_i \in [\eta_{min}, 1.0]$ across multi-engine mounts using radial lever arms $(x_i, y_i)$ to create pitch/yaw torque without mechanical gimbals.
* **`aero_grid_fins.py`:** Computes normal and axial aerodynamic forces on 4 titanium grid fins as a function of local Mach number, angle of attack, fin deflection, and dynamic pressure $q = \frac{1}{2}\rho(h)\|\mathbf{v}_{air}\|^2$.

### 3.4 Kaggle Data Factory & Embedded Flight AI (`ai_gnc/`)

* **`real_synthetic_dataset.py`:**
* Downloads/parses open-source planetary elevation grids (NASA Moon LOLA / Mars MOLA downsampled terrain patches), atmospheric density tables, and JPL ephemerides on Kaggle, and pairs them with a **Domain-Randomized KSP Vehicle Generator** producing 100,000+ randomized rocket configurations, wind profiles, debris avoidance entry states, and actuator failure modes.


* **`pinn_teacher.py`:**
* **Trajectory Layer (Hard-Constrained TFC PINN):** Uses cubic Hermite basis functions + $\tau^2(1-\tau)^2$ windowing over normalized time $\tau = t/t_f$ so $\mathbf{r}(t_f) = \mathbf{r}_{pad}$ and $\mathbf{v}(t_f) = \mathbf{0}$ hold analytically, while optimizing $t_f$ and minimizing propellant burn under $\dot{m} = -T/(I_{sp}g_0)$ and $T_{min} \le T \le T_{max}$.
* **Closed-Loop 6-DOF Policy Layer:** Morphology-conditioned Actor-Critic policy taking 24 normalized inputs:
`[dx, dy, dz, vx, vy, vz, qx, qy, qz, qw, wx, wy, wz, fuel_frac, rcs_frac, mass_norm, tw_ratio, Ixx_norm, Iyy_norm, Izz_norm, l_cg_norm, rho_atm_norm, act_mask_0..3]`
and outputting 6 normalized wrench commands `[Fx_des, Fy_des, Fz_des, Tx_des, Ty_des, Tz_des]`.


* **`flight_student_distill.py`:**
* Distills the Teacher policy via MSE + physics-residual-weighted behavior cloning into a compact **Student MLP (`24 -> 64 [Tanh] -> 64 [Tanh] -> 6 [Tanh]`, ~5,958 parameters)**.
* Exports:
1. `artifacts/flight_student.onnx` (`INT8` dynamically quantized, **< 25 KB**).
2. `artifacts/flight_controller.h` (pure C99 matrix-multiply inference header with zero external libraries for direct flashing onto flight microcontrollers).





### 3.5 Kaggle Cloud Automation (`kaggle_bridge/`)

* **`sync_and_push.py`:**
* Bundles `configs/`, `core/`, `actuators/`, and `ai_gnc/` into `kaggle_jobs/aether_train/`.
* Generates `kernel-metadata.json` (`"accelerator": "NvidiaTeslaT4"`, `"enable_gpu": true`, `"enable_internet": true`).
* Runs `kaggle kernels push -p kaggle_jobs/aether_train`, polls `kaggle kernels status` every 30 seconds until `COMPLETE`, and downloads `flight_student.onnx`, `flight_controller.h`, and validation plots via `kaggle kernels output -p artifacts/`.


* **`kaggle_live_server.ipynb`:**
* Launches `uvicorn backend.api_server:app --port 8000` on Kaggle's T4 GPU and exposes a public HTTPS/WSS endpoint via `cloudflared tunnel --url http://localhost:8000` so the browser 3D UI can stream live simulations directly from Kaggle's hardware.



### 3.6 3D Presentation & Mission Control GUI (`frontend/`)

* **Top Mission Bar:** Displays active vehicle name, wet mass, $\Delta v$ margin, AI inference latency (`ms`), and a **Compute Backend Toggle** (`Local ONNX (<0.2 ms)` vs. `Kaggle Cloud Tunnel URL`).
* **Tab 1 — KSP Vehicle Builder & Mission Spec Solver (`ksp_builder_3d.js`):**
* Left panel: Mission Objective inputs (Target Body, Payload Mass & Volume, Propellant, Airframe Material, Contingency Fuel %, Weather & Debris sliders) with an **"Auto-Assemble Recommended Rocket"** button.
* Center 3D viewport (`Three.js`): Interactive snap-together rocket assembly with live 3D spheres/arrows for **Center of Gravity (CG)**, **Center of Pressure (CP)**, **Principal Inertia Axes**, and **Actuator Control Authority**.


* **Tab 2 — Open-Source STK Orbit & Route Planner (`cesium_stk_orbit.js`):**
* 3D `CesiumJS` planetary globe with free NASA GIBS / Moon-Mars elevation tiles, orbital debris shells, interactive Lambert transfer trajectory arc, Porkchop $\Delta v$ plot, and a **"Export NASA GMAT Script"** button.


* **Tab 3 — Live 3D 6-DOF Powered Descent Presentation (`landing_presentation_3d.js`):**
* 60 FPS 3D descent visualization onto planetary terrain with:
* Throttle-scaled volumetric exhaust plume + dynamic TVC nozzle gimbal tilt.
* Firing cold-gas RCS vapor puffs on attitude corrections.
* Deflecting grid fins during atmospheric entry.
* NASA OpenMCT-style HUD: 3D Attitude Ball (Navball), Altitude vs. Velocity glide-slope chart, Propellant & RCS depletion gauges, Thermal/Max-Q monitor, Camera Switcher (`Chase Cam`, `Landing Pad Cam`, `Nozzle Gimbal Cam`), and Presentation Controls (`Play/Pause`, `0.25x Slow-Mo`, `Inject Wind Gust`, `Replay`).





---

## 4. PHASED EXECUTION & VERIFICATION PLAN FOR ANTIGRAVITY

Execute sequentially and verify all tests before moving to the next phase:

1. **Phase 1 — Foundation, Propulsion Sizing & 6-DOF Core (`configs/`, `core/`):**
* Generate all 4 JSON configuration files (`parts_catalog.json`, `celestial_bodies.json`, `propellants.json`, `materials.json`).
* Implement `mission_spec_solver.py`, `vehicle_assembler.py`, `environment_hazards.py`, and quaternion `dynamics_6dof.py`.
* *Gate Check:* Run `pytest tests/test_propulsion_and_6dof.py` confirming Tsiolkovsky propellant conservation within $10^{-6}$ relative error and unit quaternion preservation.


2. **Phase 2 — Pluggable Actuator Suite & STK Astrodynamics (`actuators/`, `core/stk_astrodynamics.py`):**
* Implement `base_actuator.py` (`ControlAllocator`), `tvc_gimbal.py`, `cold_gas_rcs.py`, `differential_throttle.py`, and `aero_grid_fins.py`.
* Implement `stk_astrodynamics.py` with Lambert transfer solver, debris corridor avoidance, and NASA GMAT `.script` exporter.
* *Gate Check:* Run `pytest tests/test_actuators_independent.py` verifying independent 3-axis attitude stabilization for TVC+Roll-RCS, Cold-Gas-RCS-only, Differential-Throttle-only, and Grid-Fin configurations.


3. **Phase 3 — Kaggle Data Factory, Teacher AI & Embedded Student Distillation (`ai_gnc/`, `kaggle_bridge/`):**
* Implement `real_synthetic_dataset.py`, `pinn_teacher.py`, `flight_student_distill.py`, `embedded_inference.py`, `train_kaggle.py`, and `kaggle_bridge/sync_and_push.py`.
* Push the training & distillation kernel to Kaggle (`NvidiaTeslaT4`) and retrieve `artifacts/flight_student.onnx` (`< 50 KB`) and `artifacts/flight_controller.h`.
* *Gate Check:* Run `pytest tests/test_embedded_student.py` confirming model size `< 50 KB`, CPU inference latency `< 0.2 ms/step`, and `< 0.5 m` landing dispersion across unseen KSP rocket assemblies.


4. **Phase 4 — FastAPI Backend & Kaggle Cloud Tunnel (`backend/`, `kaggle_bridge/kaggle_live_server.ipynb`):**
* Implement `backend/api_server.py` with REST endpoints for mission sizing, STK orbit planning, and vehicle validation, plus a 60 Hz WebSocket simulation stream.


5. **Phase 5 — CesiumJS + Three.js 3D Mission Control Presentation UI (`frontend/`):**
* Build `index.html`, `styles.css`, `app.js`, `ksp_builder_3d.js`, `cesium_stk_orbit.js`, and `landing_presentation_3d.js` with full presentation playback controls and live telemetry overlays.
