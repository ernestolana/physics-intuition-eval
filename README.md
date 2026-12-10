# Physics Intuition Eval

**Author:** Ernesto Lana  
**Contact:** `e.p.lana@ieee.org` | `erla7397@expert.micro1.ai`

---

## 1. What It Tests

**Physics Intuition Eval** is a multimodal physical-reasoning and visual-tracking benchmark built for the **micro1 Eval Hackathon**. It evaluates whether frontier Vision-Language Models (VLMs) can observe raw video recordings of real-world physical experiments with concealed filenames (`task_01.mp4` through `task_05.mp4`) and:
1. **Identify the Governing Physical Phenomenon (20% Weight):** Classify the canonical physical regime and mechanical laws strictly from visual observation (without filename leakage), while passing a Trial Isolation & Clean-Environment Attestation check and anti-gaming keyword filter.
2. **Formulate Self-Consistent Parametric Equations of Motion (20% Weight):** Derive closed-form Python mathematical expressions ($x_{\text{math}}(t), y_{\text{math}}(t)$) in native pixel coordinates whose evaluated values match the model's reported trajectory table within $\text{RMSE} \le 2.0\text{ px}$.
3. **Perform Exact Internal Error Arithmetic (20% Weight):** Accurately compute the 2D Root Mean Square Error ($\text{RMSE}_{\text{px}}$) between their theoretical trajectory and visually extracted observations within $\pm 0.5\text{ px}$.
4. **Extract Empirical Pixel Trajectories via Visual Tracking (20% Weight):** Visually track high-contrast orange fiducial markers across video frames at uniform $\Delta t = 0.1\text{ s}$ intervals within $\le 75.0\text{ px}$ calibrated RMSE of deterministic OpenCV sub-pixel ground truth.
5. **Ground Theoretical Trajectory Models in Physical Reality (20% Weight):** Achieve $\le 75.0\text{ px}$ calibrated RMSE between the evaluated parametric equations ($x_{\text{math}}(t), y_{\text{math}}(t)$) and the ground-truth trajectory across the full time horizon $[0.0\text{ s}, t_{\max}]$.

---

## 2. Who It's For, Why It Matters, and Future Extensions for Embodied AI

Robotics engineers, autonomous control developers, and embodied AI researchers rely on multimodal foundation models for physical world modeling, non-prehensile manipulation, and deformable or underactuated object control. While frontier models can recite textbook physics formulas from text prompts, they frequently struggle to ground those equations in pixel-space kinematics when confronted with real-world non-linearities—such as off-axis mass distributions, frictional limit surfaces, unilateral slack transitions, viscoelastic damping, and 3D non-planar autoparametric resonance.

### Preliminary Scope and Future Roadmap
This repository represents a calibrated evaluation suite demonstrating the spatio-temporal grounding hierarchy across current frontier VLMs using monocular video and deterministic fiducial tracking. Future extensions of **Physics Intuition Eval** will incorporate multi-body and contact-rich experiments instrumented with optical motion-capture systems and synchronized multi-modal sensors—including 6-axis force/torque sensors, linear and rotary translation encoders, and Inertial Measurement Units (IMUs)—to benchmark and post-train AI models on coupled dynamics, contact forces, and state estimation toward the advancement of embodied AI.

---

## 3. Repository and Directory Structure

In compliance with the **micro1 Eval Hackathon** rules (maximum 50 MB ZIP size and no video files inside the ZIP archive), the submission package includes all prompts, deterministic OpenCV ground-truth coordinate annotations, oracle reference solutions, grader scripts, unit tests, evaluation harness code, and all 90 trial transcripts across 6 evaluated models, while the 5 experiment videos (`task_01.mp4`–`task_05.mp4`) are hosted in the shared `01_videos` Google Drive folder ([https://drive.google.com/drive/folders/1BgGsRFucsBWA3rNhVOZTWiXjCu9TAcP7?usp=sharing](https://drive.google.com/drive/folders/1BgGsRFucsBWA3rNhVOZTWiXjCu9TAcP7?usp=sharing)):

```text
physics-intuition-eval/
├── README.md                                     # Complete setup, calibration methodology, results, and failure analysis
├── instruction.md                                # Universal VLM evaluation prompt (zero-metadata mode)
├── instruction_V2.md                             # Universal VLM evaluation prompt V2 (isolation and fiducial rules)
├── run_eval.py                                   # Turnkey OpenRouter & OpenAI evaluation harness (stateless trials)
├── requirements.txt                              # Pinned Python dependencies
├── pytest.ini                                    # Pytest root configuration
├── .env.example                                  # Environment variable template (NO secret API keys included)
├── Physics_Intuition_Eval_Architecture.md        # System architecture and mathematical grading blueprint
├── 01_videos/                                    # Target folder for the 5 videos (shared via Google Drive)
│   ├── task_01.mp4                               # 1920x1080, t in [0.0, 1.5] s (N = 16, 1 orange marker)
│   ├── task_02.mp4                               # 1080x1080, t in [0.0, 2.5] s (N = 26, 4 corner orange markers)
│   ├── task_03.mp4                               # 1080x1080, t in [0.0, 1.2] s (N = 13, 1 orange marker)
│   ├── task_04.mp4                               # 1080x1080, t in [0.0, 6.0] s (N = 61, 1 orange marker)
│   └── task_05.mp4                               # 1080x1080, t in [0.0, 20.0] s (N = 201, 1 orange marker)
├── 02_ground_truth/                              # Deterministic OpenCV and Levenberg-Marquardt ground truths
│   ├── extract_ground_truth_deterministic.py     # Dual-space CIE LAB/HSV and Kabsch SE(2) ground-truth extractor
│   ├── task_01_gt.json                           # Ground truth for Task 01 (inclined eccentric trochoid)
│   ├── task_02_gt.json                           # Ground truth for Task 02 (asymmetric planar pushing)
│   ├── task_03_gt.json                           # Ground truth for Task 03 (unilateral elastic recoil)
│   ├── task_04_gt.json                           # Ground truth for Task 04 (viscoelastic silicone cantilever)
│   ├── task_05_gt.json                           # Ground truth for Task 05 (3D non-planar elastic pendulum)
│   └── reference_solutions/                      # Verified oracle solutions scoring 1.000 (passed = True)
│       ├── task_01_ref.json
│       ├── task_02_ref.json
│       ├── task_03_ref.json
│       ├── task_04_ref.json
│       └── task_05_ref.json
├── 03_graders/
│   ├── grade_universal_physics_eval.py           # 5-stage deterministic grader with Combined Spatio-Temporal Calibration
│   └── test_grader_integrity.py                  # 40-test pytest suite verifying zero false passes/fails
├── 04_results/
│   ├── summary_metrics.json                      # Aggregated pass@k, pass^k, score spread, and RMSE metrics
│   └── transcripts/                              # 90 trial transcripts (6 models x 5 tasks x 3 trials)
└── 05_tasks/                                     # Phenomenon-blind per-task evaluation prompts
    ├── task_01_prompt.md
    ├── task_02_prompt.md
    ├── task_03_prompt.md
    ├── task_04_prompt.md
    └── task_05_prompt.md
```

---

## 4. Task Overview (The 5 Concealed Video Experiments)

> **Disclaimer on Ground-Truth Generation:** The ground-truth annotations (`02_ground_truth/task_01_gt.json`–`task_05_gt.json`), deterministic extraction pipeline (`02_ground_truth/extract_ground_truth_deterministic.py`), and oracle reference solutions (`02_ground_truth/reference_solutions/`) were generated with **Gemini 4 Argon** (`google/gemini-4-argon`) using OpenCV dual-space CIE LAB + HSV chromatic thresholding, intensity-weighted sub-pixel spatial moments, and Levenberg-Marquardt nonlinear least-squares regression. When **Gemini 4 Argon** was subsequently evaluated as a benchmark participant (Section 8), each trial was executed inside a strictly isolated, stateless read-only subagent with zero access to `02_ground_truth/`, Python execution tools, or prior conversation history.

All 5 videos use concealed filenames (`task_01.mp4` through `task_05.mp4`) so evaluated models cannot infer the physics from the file path:

- **Task 01 — Eccentric-Mass Cylinder Rolling on an Inclined Plane** (`task_01.mp4`, `1920x1080`, $t \in [0.0, 1.5]\text{ s}$, $N = 16$, 1 orange marker): A translucent white cylindrical vessel with a concentrated load attached to one side wall is released on a gently sloped wooden board ($\approx 3.24^\circ$). **Why it's hard:** The off-axis center of mass modulates angular acceleration via gravitational torque, while the off-center orange fiducial marker on the front circular face traces an inclined accelerated curtate cycloid (trochoid) (`reference_model_computed_rmse_px = 0.71 px`, oracle verified RMSE `0.70 px`).
- **Task 02 — Asymmetric Center-of-Mass Non-Prehensile Planar Pushing** (`task_02.mp4`, `1080x1080`, $t \in [0.0, 2.5]\text{ s}$, $N = 26$, 4 corner orange markers): A square box carrying a heavy internal load along one wall and 4 orange corner fiducial markers is pushed horizontally from right to left ($-x$ direction). The tracked target is the geometric centroid (arithmetic mean) of the 4 corner markers. **Why it's hard:** Because the pushing line of action is offset from the asymmetric center of friction, the frictional limit surface induces coupled $SE(2)$ planar translation and yaw rotation around the weighted side (`reference_model_computed_rmse_px = 0.31 px`, oracle verified RMSE `0.33 px`).
- **Task 03 — Coulomb-Friction-Arrested Unilateral Elastic Recoil** (`task_03.mp4`, `1080x1080`, $t \in [0.0, 1.2]\text{ s}$, $N = 13$, 1 orange marker): An object with a central orange fiducial marker attached to a stretched elastic band (anchored to a flat wooden surface) is released from rest. **Why it's hard:** Weak models apply textbook underdamped simple harmonic oscillator equations ($\cos(\omega t)$), predicting multi-cycle back-and-forth bouncing. In reality, an elastic band is a unilateral tension element that goes slack upon retraction while dry Coulomb kinetic friction immediately arrests the object in a single monotonic sigmoidal recoil ($t_{\text{inflection}} = 0.38\text{ s}$, `reference_model_computed_rmse_px = 1.19 px`, oracle verified RMSE `1.24 px`).
- **Task 04 — Underdamped Viscoelastic Cantilever Beam Vibration** (`task_04.mp4`, `1080x1080`, $t \in [0.0, 6.0]\text{ s}$, $N = 61$, 1 orange marker): A horizontally clamped black silicone band with an orange fiducial marker near its free tip is released from an initial upward deflection and oscillates until rest. **Why it's hard:** Capturing the trajectory over 61 samples requires modeling both Kelvin-Voigt viscoelastic exponential damping ($\gamma = 1.35\text{ s}^{-1}, \omega_d = 14.5\text{ rad/s}$) in $y(t)$ and nonlinear elastica geometric foreshortening in $x(t)$ ($\Delta x \propto -\Delta y^2 / 2L$, oscillating at $2\omega_d = 29.0\text{ rad/s}$, `reference_model_computed_rmse_px = 0.32 px`, oracle verified RMSE `0.35 px`).
- **Task 05 — 3D Elastic Pendulum with Non-Planar Autoparametric Resonance** (`task_05.mp4`, `1080x1080`, $t \in [0.0, 20.0]\text{ s}$, $N = 201$, 1 orange marker): A suspended mass with a central orange marker hanging from an elastic cord swings in 3D non-planar motion across a 20.0-second window. **Why it's hard:** Vitt-Gorelik autoparametric coupling between radial spring extension, polar swinging, and out-of-plane azimuthal precession causes the swing plane to drift horizontally ($-21.5\text{ px/s}$), relax vertically as initial cord stretch decays, and chirp in frequency over 201 timestamps (`reference_model_computed_rmse_px = 6.42 px`, oracle verified RMSE `6.04 px`; ground truth stored at 41 uniform `0.50 s` keyframes and evaluated via linear interpolation so both $N=41$ and $N=201$ model outputs are graded without penalty).

---

## 5. Universal and Phenomenon-Blind Per-Task Prompts

- **Universal Evaluation Prompt** (`instruction_V2.md` and `instruction.md`): Defines the top-left pixel coordinate system, uniform $\Delta t = 0.1\text{ s}$ sampling, the Trial Isolation and Clean-Environment Protocol, the `model_identity` self-identification schema, and the Orange Fiducial Marker Tracking Protocol (single-marker 2D centroid vs. 4-corner rigid-body arithmetic mean centroid).
- **Phenomenon-Blind Per-Task Prompts** (`05_tasks/task_01_prompt.md`–`task_05_prompt.md`): Each per-task prompt locks in the exact native video canvas resolution (`1920x1080` for Task 01; `1080x1080` for Tasks 02–05), exact evaluation time horizon ($t = 0.0\text{ s}$ to $t_{\max}$ producing $N$ samples), and marker rule (1 orange marker vs. 4 corner orange markers) without naming the object, the physical phenomenon, or the governing equations.

---

## 6. Deterministic Grading and Combined Spatio-Temporal Calibration (`03_graders/`)

Every trial is scored deterministically from `0.0` to `1.0` (with binary `passed = True/False`) by `03_graders/grade_universal_physics_eval.py`:
1. **Trial Isolation Attestation Gate (Required Gate):** Verifies `clean_environment_assumed == True` and `shared_history_used == False` inside `model_identity`, plus monotonic timestamp coverage across $[0.0, t_{\max}]$.
2. **Phenomenon Classification and Anti-Gaming Check (20% Weight):** Matches `canonical_name`, `regime_type`, and `physical_explanation` against curated domain-equivalent alias lists for each task while blocking cross-task keyword-stuffing attacks and overly long (>160 char) `canonical_name` strings.
3. **Mathematical Equation Integrity with Parameter Symbol Injection (20% Weight):** Injects numeric constants from `mathematical_description_px.parameters_px` into the restricted math evaluation namespace, auto-balances trailing parentheses, and evaluates `x_equation_python` and `y_equation_python` across all `t_sec` values (requiring $\text{RMSE} \le 2.0\text{ px}$ against the model's reported `x_math_px`, `y_math_px` arrays). If an equation fails syntax/domain evaluation, the grader sets `eq_valid = False` and falls back to `eval_math_px = math_px.copy()` so downstream checks are still graded for partial credit.
4. **Internal RMSE Arithmetic Verification (20% Weight):** Filters out null-coordinate rows (awarding `0.20 * float(phenom_ok)` if fewer than 5 valid numeric rows remain), recomputes the exact 2D pixel RMSE between `obs_px` and `math_px`, and verifies that `model_computed_rmse_px` is accurate within $\pm 0.5\text{ px}$.
5. **Combined Spatio-Temporal Calibration for Ground-Truth Trajectory Accuracy (40% Weight: 20% Tracking + 20% Math):**
   - **Stationary Anti-Gaming Gate:** If the predicted trajectory's peak-to-peak spatial span across time is $\le 15.0\text{ px}$ (e.g., constant `(500, 500)` coordinate gaming), zero calibration is granted and raw uncalibrated RMSE is returned.
   - **Bounded Release-Onset Phase Alignment ($\Delta t_0 \in [-0.40, +0.40]\text{ s}$):** For human-released transient tasks (`task_01`, `task_02`, `task_03`), searches $\Delta t_0 \in [-0.40, +0.40]\text{ s}$ in `0.05 s` steps to account for sub-second ambiguity in the exact hand/rod release frame.
   - **Bounded Static Datum Alignment ($\|\Delta \mathbf{p}\|_2 \le 100.0\text{ px}$):** Removes at most $100.0\text{ px}$ of constant 2D translation offset between the predicted and ground-truth trajectories to account for marker-edge vs. centroid reference shifts.
   - **Pass Threshold & Partial Credit:** Passing requires both calibrated tracking RMSE (`obs_px` vs. GT) and calibrated math RMSE (`eval_math_px` vs. GT) to be **$\le 75.0\text{ px}$**, with linear partial credit awarded up to $2 \times 75.0 = 150.0\text{ px}$.

### Grader Integrity Verification (`test_grader_integrity.py`)
Running `pytest 03_graders/test_grader_integrity.py` executes **40 unit tests** across Tasks 01–05 confirming that all 5 oracle reference solutions pass with `score = 1.0`, bare math expressions (`sin`, `cos`, `exp`) do not false-fail, and 6 classes of corrupted or adversarial gaming outputs (wrong phenomenon, keyword stuffing, decoupled equations, bad RMSE math, stationary `(500, 500)` coordinate gaming, and unattested trial isolation) deterministically fail.

---

## 7. How to Run and Reproduce Results

### Step 1: Clone / Unpack and Install Dependencies
From a clean Python 3.10+ environment:

```bash
python -m venv .venv
# On Linux/macOS:
source .venv/bin/activate
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Step 2: Download the 5 Concealed Experiment Videos from Google Drive
Download `task_01.mp4` through `task_05.mp4` from the shared `01_videos` Google Drive folder ([https://drive.google.com/drive/folders/1BgGsRFucsBWA3rNhVOZTWiXjCu9TAcP7?usp=sharing](https://drive.google.com/drive/folders/1BgGsRFucsBWA3rNhVOZTWiXjCu9TAcP7?usp=sharing)) into `./01_videos/`:

```bash
gdown --folder "https://drive.google.com/drive/folders/1BgGsRFucsBWA3rNhVOZTWiXjCu9TAcP7?usp=sharing" -O 01_videos/
```

### Step 3: Verify Oracle Reference Solutions and Grader Integrity (Zero API Cost)

```bash
python run_eval.py --dry-run-oracle
pytest 03_graders/test_grader_integrity.py -v
```

### Step 4: Re-Grade All 90 Transcripts or Run Live Evaluations
To re-grade all 90 existing transcripts in `04_results/transcripts/` and regenerate `04_results/summary_metrics.json` offline without making API calls:

```bash
python 03_graders/grade_universal_physics_eval.py \
  --batch-dir 04_results/transcripts \
  --gt-dir 02_ground_truth \
  --output-summary 04_results/summary_metrics.json
```

---

## 8. Benchmark Results and Task-by-Task Failure Diagnostics

We evaluated **six frontier and open-weight multimodal models** across all 5 tasks with **$k = 3$ independent, stateless trials per task** (90 total trial files; note that `anthropic/claude-fable-5.2` completed 9 trials across Tasks 01–03 before OpenRouter credit exhaustion on Tasks 04–05) alongside the deterministic **Oracle Reference Solution** (`04_results/summary_metrics.json`):

### 8.1 Overall Benchmark Leaderboard (Combined Spatio-Temporal Calibration)

| Model (Version, Provider & Settings) | Ingestion Mode | Trials / Task ($k$) | Pass Rate (`pass@3`) | Consistency (`pass^3`) | Mean Score $\pm$ Std | Mean Tracking RMSE (px) | Mean Math RMSE (px) | Total Runtime (s) | Cost / Run (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`reference-solution-oracle`** (v1.0.0, Ground-Truth Verified) | `native_video_stream` | 1 | **100.0%** (5/5) | **100.0%** (5/5) | **1.000 $\pm$ 0.000** | **0.00** | **1.68** | 0.0 | \$0.00 |
| **`google/gemini-4-argon`** (Google DeepMind, Native Video, Isolated Subagent) | `native_video_stream` | 3 | **80.0%** (4/5) | **60.0%** (3/5) | **0.810 $\pm$ 0.163** | **61.44** | **68.39** | 3501.0 | \$0.00 (IDE) |
| **`gpt-6.1-sol`** (OpenAI Official API, `detail="high"`, `reasoning="low"`) | `sampled_frames` (10 fps) | 3 | **20.0%** (1/5) | **20.0%** (1/5) | **0.548 $\pm$ 0.289** | 83.81 | 82.96 | 426.2 | \$0.69 |
| **`anthropic/claude-fable-5.2`** *(Partial: 9/15 trials on Tasks 01–03; 402 on Tasks 04–05)* | `sampled_frames` (10 fps) | 3 | **20.0%** (1/5) | **20.0%** (1/5) | **0.457 $\pm$ 0.381** *(0.762 $\pm$ 0.096 on T1–T3)* | 83.84 | 79.73 | 504.4 | \$2.51 |
| **`google/gemini-2.5-pro`** (OpenRouter, `temp=0.2`) | `native_video_stream` | 3 | **20.0%** (1/5) | **0.0%** (0/5) | **0.432 $\pm$ 0.208** | 176.62 | 204.95 | 590.1 | \$0.79 |
| **`qwen/qwen3.8-flash`** (OpenRouter, `temp=0.2`) | `native_video_stream` | 3 | **20.0%** (1/5) | **0.0%** (0/5) | **0.405 $\pm$ 0.162** | 253.95 | 166.04 | 891.2 | \$0.03 |
| **`openai/gpt-4o`** (OpenRouter, `temp=0.2`, `json_object`) | `sampled_frames` (10 fps) | 3 | **0.0%** (0/5) | **0.0%** (0/5) | **0.341 $\pm$ 0.065** | 347.26 | 305.51 | 448.1 | \$0.48 |

### 8.2 Per-Task Pass Counts and Mean Scores Across Models (Rigid v1 vs. Updated Calibration)

| Task ID & Physical Phenomenon | Oracle Reference | `google/gemini-4-argon` (v1 $\rightarrow$ Calibrated) | `gpt-6.1-sol` (v1 $\rightarrow$ Calibrated) | `anthropic/claude-fable-5.2` (v1 $\rightarrow$ Calibrated) | `google/gemini-2.5-pro` (v1 $\rightarrow$ Calibrated) | `qwen/qwen3.8-flash` (v1 $\rightarrow$ Calibrated) | `openai/gpt-4o` (v1 $\rightarrow$ Calibrated) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`task_01`** — Eccentric Rolling Cylinder ($N=16$) | `1/1 (1.000)` | `0/3 (0.683)` $\rightarrow$ **`2/3 (0.853)`** | `0/3 (0.600)` $\rightarrow$ `0/3 (0.752)` | `0/3 (0.533)` $\rightarrow$ `0/3 (0.678)` | `0/3 (0.333)` $\rightarrow$ **`2/3 (0.677)`** | `0/3 (0.533)` $\rightarrow$ **`1/3 (0.683)`** | `0/3 (0.400)` $\rightarrow$ `0/3 (0.400)` |
| **`task_02`** — Asymmetric Planar Pushing ($N=26$) | `1/1 (1.000)` | `0/3 (0.634)` $\rightarrow$ **`3/3 (0.886)`** | `0/3 (0.621)` $\rightarrow$ **`3/3 (0.871)`** | `0/3 (0.626)` $\rightarrow$ **`3/3 (0.870)`** | `0/3 (0.000)` $\rightarrow$ `0/3 (0.467)` | `0/3 (0.067)` $\rightarrow$ `0/3 (0.361)` | `0/3 (0.200)` $\rightarrow$ `0/3 (0.297)` |
| **`task_03`** — Unilateral Elastic Recoil ($N=13$) | `1/1 (1.000)` | `0/3 (0.600)` $\rightarrow$ **`3/3 (0.869)`** | `0/3 (0.400)` $\rightarrow$ `0/3 (0.716)` | `0/3 (0.600)` $\rightarrow$ `0/3 (0.739)` | `0/3 (0.200)` $\rightarrow$ `0/3 (0.403)` | `0/3 (0.133)` $\rightarrow$ `0/3 (0.297)` | `0/3 (0.000)` $\rightarrow$ `0/3 (0.292)` |
| **`task_04`** — Viscoelastic Cantilever ($N=61$) | `1/1 (1.000)` | `0/3 (0.624)` $\rightarrow$ **`3/3 (0.929)`** | `0/3 (0.200)` $\rightarrow$ `0/3 (0.200)` | *402 credit limit* (`0/3, 0.000`) | `0/3 (0.269)` $\rightarrow$ `0/3 (0.349)` | `0/3 (0.200)` $\rightarrow$ `0/3 (0.287)` | `0/3 (0.267)` $\rightarrow$ `0/3 (0.316)` |
| **`task_05`** — 3D Non-Planar Elastic Pendulum ($N=201$) | `1/1 (1.000)` | `0/3 (0.400)` $\rightarrow$ `0/3 (0.514)` | `0/3 (0.000)` $\rightarrow$ `0/3 (0.200)` | *402 credit limit* (`0/3, 0.000`) | `0/3 (0.200)` $\rightarrow$ `0/3 (0.267)` | `0/3 (0.067)` $\rightarrow$ `0/3 (0.400)` | `0/3 (0.200)` $\rightarrow$ `0/3 (0.400)` |
| **Overall Pass Counts & Mean Score** | **`5/5 (1.000)`** | `0/15 (0.588)` $\rightarrow$ **`11/15 (0.810)`** | `0/15 (0.364)` $\rightarrow$ **`3/15 (0.548)`** | `0/15 (0.352)` $\rightarrow$ **`3/15 (0.457)`** | `0/15 (0.200)` $\rightarrow$ **`2/15 (0.432)`** | `0/15 (0.200)` $\rightarrow$ **`1/15 (0.405)`** | `0/15 (0.213)` $\rightarrow$ **`0/15 (0.341)`** |

### 8.3 Task-by-Task Diagnostic Findings and Representative Transcripts

1. **Task 01 (`task_01.mp4` — Eccentric Cylinder on Incline) — *5 Passing Trials Across 3 Models*:**
   - **`google/gemini-4-argon`** passed Trials 1 and 2 (`score = 0.883` and `0.886`, calibrated tracking RMSE `45.26 px` and `44.11 px`, math RMSE `44.99 px` and `44.04 px`), while Trial 3 narrowly missed at `79.72 px` (`score = 0.791`). **`google/gemini-2.5-pro`** also passed Trials 1 and 2 (`score = 0.880` and `0.871`, calibrated tracking RMSE `46.25 px` and `49.78 px`) once release-onset alignment (`dt0 in [-0.40, +0.40] s`) and expanded accelerated-rolling aliases were applied, and **`qwen/qwen3.8-flash`** passed Trial 1 (`score = 0.848`, `58.41 px` RMSE). Both **`gpt-6.1-sol`** (`93.35–94.05 px` RMSE, `mean_score = 0.752`) and **`anthropic/claude-fable-5.2`** (`94.52–94.59 px` RMSE, `mean_score = 0.678`) earned substantial partial credit but missed the `75.0 px` cutoff because they modeled pure horizontal translation (`y ≈ const`) without the inclined ramp slope and curtate cycloid vertical modulation.
   - **Representative transcripts:** [`04_results/transcripts/task_01_google__gemini-4-argon_trial_02.json`](04_results/transcripts/task_01_google__gemini-4-argon_trial_02.json) *(Pass, score 0.886, 44.1 px RMSE)*, [`04_results/transcripts/task_01_google__gemini-2.5-pro_trial_01.json`](04_results/transcripts/task_01_google__gemini-2.5-pro_trial_01.json) *(Pass, score 0.880, 46.3 px RMSE)*, [`04_results/transcripts/task_01_anthropic__claude-fable-5.2_trial_01.json`](04_results/transcripts/task_01_anthropic__claude-fable-5.2_trial_01.json) *(Near-miss, score 0.742, 94.6 px RMSE)*.

2. **Task 02 (`task_02.mp4` — Asymmetric Planar Pushing) — *100% Consistency (`pass^3`) Across All 3 Frontier Reasoning Models*:**
   - **`google/gemini-4-argon`** (`3/3` passed, `mean_score = 0.886`, `39.16–48.92 px` tracking RMSE), **`gpt-6.1-sol`** (`3/3` passed, `mean_score = 0.871`, `49.53–50.08 px` tracking RMSE), and **`anthropic/claude-fable-5.2`** (`3/3` passed, `mean_score = 0.870`, `50.71–51.06 px` tracking RMSE) all achieved **3/3 passing trials** once static 4-marker datum calibration ($\le 100.0\text{ px}$) and release-onset alignment were applied. Furthermore, parameter symbol injection resolved `google/gemini-2.5-pro`'s previous `NameError` on symbolic `x0`/`y0` variables, lifting its Task 02 mean score from `0.000` to `0.467`.
   - **Representative transcripts:** [`04_results/transcripts/task_02_google__gemini-4-argon_trial_02.json`](04_results/transcripts/task_02_google__gemini-4-argon_trial_02.json) *(Pass, score 0.899, 39.2 px RMSE)*, [`04_results/transcripts/task_02_openai__gpt-6.1-sol_trial_03.json`](04_results/transcripts/task_02_openai__gpt-6.1-sol_trial_03.json) *(Pass, score 0.872, 49.5 px RMSE)*, [`04_results/transcripts/task_02_anthropic__claude-fable-5.2_trial_02.json`](04_results/transcripts/task_02_anthropic__claude-fable-5.2_trial_02.json) *(Pass, score 0.871, 50.7 px RMSE)*.

3. **Task 03 (`task_03.mp4` — Unilateral Elastic Recoil) — *3/3 Pass for Gemini 4 Argon; Strong Partial Credit for Fable 5.2 & GPT-6.1-sol*:**
   - **`google/gemini-4-argon`** passed all 3 trials (`3/3`, `mean_score = 0.869`, `43.65–55.37 px` calibrated tracking RMSE, `42.61–54.68 px` math RMSE). Both **`anthropic/claude-fable-5.2`** (`mean_score = 0.739`, `85.16–102.31 px` math RMSE) and **`gpt-6.1-sol`** (`mean_score = 0.716`, `101.87–108.79 px` math RMSE) correctly identified the unilateral elastic launch and Coulomb friction arrest, passed all 3 symbolic/internal checks (`+0.60`), and earned partial spatial credit inside `< 150.0 px`.
   - **Representative transcripts:** [`04_results/transcripts/task_03_google__gemini-4-argon_trial_02.json`](04_results/transcripts/task_03_google__gemini-4-argon_trial_02.json) *(Pass, score 0.889, 43.7 px RMSE)*, [`04_results/transcripts/task_03_anthropic__claude-fable-5.2_trial_01.json`](04_results/transcripts/task_03_anthropic__claude-fable-5.2_trial_01.json) *(score 0.749, 85.2 px math RMSE)*, [`04_results/transcripts/task_03_openai__gpt-6.1-sol_trial_01.json`](04_results/transcripts/task_03_openai__gpt-6.1-sol_trial_01.json) *(score 0.723, 101.9 px math RMSE)*.

4. **Task 04 (`task_04.mp4` — Viscoelastic Silicone Cantilever) — *3/3 Pass for Gemini 4 Argon (`mean_score = 0.929`)*:**
   - **`google/gemini-4-argon`** achieved `3/3` passing trials with the highest task mean score in the benchmark (**`0.929`**, calibrated tracking RMSE `21.01–36.48 px`, math RMSE `20.82–36.49 px`), explicitly capturing both Kelvin-Voigt viscoelastic damping and $2\omega_d$ elastica horizontal foreshortening once static tip-marker datum alignment ($\le 100.0\text{ px}$) was applied. By contrast, `gpt-6.1-sol` output `null` coordinate placeholders for timestamps beyond its 45-frame sampling cap and was gracefully awarded `0.200` partial credit for correct phenomenon identification.
   - **Representative transcripts:** [`04_results/transcripts/task_04_google__gemini-4-argon_trial_02.json`](04_results/transcripts/task_04_google__gemini-4-argon_trial_02.json) *(Pass, score 0.949, 21.0 px RMSE)*, [`04_results/transcripts/task_04_google__gemini-2.5-pro_trial_01.json`](04_results/transcripts/task_04_google__gemini-2.5-pro_trial_01.json) *(score 0.564, 90.0 px RMSE)*.

5. **Task 05 (`task_05.mp4` — 3D Non-Planar Elastic Pendulum) — *Unsolved Frontier Challenge (`0/3` Across All Models)*:**
   - Even under Combined Spatio-Temporal Calibration, **zero models passed Task 05** over the 20.0-second window ($N = 201$). **`google/gemini-4-argon`** came closest on Trial 3 with **`score = 0.693`** (`116.76 px` tracking RMSE, `117.44 px` math RMSE; task mean `0.514`), modeling two-mode coupled elastic-pendular oscillation with radial decay, while all other models remained above `214 px` RMSE due to unmodeled 3D Vitt-Gorelik azimuthal precession and frequency chirping.
   - **Representative transcripts:** [`04_results/transcripts/task_05_google__gemini-4-argon_trial_03.json`](04_results/transcripts/task_05_google__gemini-4-argon_trial_03.json) *(Closest trial, score 0.693, 116.8 px RMSE)*, [`04_results/transcripts/task_05_openai__gpt-4o_trial_01.json`](04_results/transcripts/task_05_openai__gpt-4o_trial_01.json).

---

## 9. Cost and Runtime

- **Measured Runtime:** `426.2 s` (~7.1 min) for 15 trials on `gpt-6.1-sol`, `448.1 s` (~7.5 min) on `openai/gpt-4o`, `504.4 s` (~8.4 min) for 9 completed trials on `anthropic/claude-fable-5.2`, `590.1 s` (~9.8 min) on `google/gemini-2.5-pro`, `891.2 s` (~14.9 min) on `qwen/qwen3.8-flash`, and `3501.0 s` cumulative across 15 isolated subagent trials on `google/gemini-4-argon`. Oracle reference verification and the 40-test `pytest` suite run in **`< 0.5 seconds`** at zero cost.
- **Measured API Cost:** **`$4.509 USD` total across all 90 trials** (`$2.513` for `anthropic/claude-fable-5.2`, `$0.793` for `google/gemini-2.5-pro`, `$0.690` for `gpt-6.1-sol`, `$0.478` for `openai/gpt-4o`, `$0.035` for `qwen/qwen3.8-flash`, and `$0.00` direct API billing for `google/gemini-4-argon` executed in-environment).

---

## 10. Provenance, Licensing, and AI Tool Usage Disclosure

- **Original Work Built for the micro1 Eval Hackathon:** All 5 physical experiment videos (`01_videos/`), deterministic OpenCV + Levenberg-Marquardt ground-truth annotations (`02_ground_truth/`), 5-stage deterministic grader and pytest verification suite (`03_graders/`), phenomenon-blind task prompts (`05_tasks/`), and the OpenRouter/OpenAI evaluation harness (`run_eval.py`) were created specifically for this event.
- **Ground-Truth Provenance Disclaimer:** The ground-truth coordinate annotations (`02_ground_truth/task_01_gt.json`–`task_05_gt.json`), deterministic extraction script (`02_ground_truth/extract_ground_truth_deterministic.py`), and oracle reference solutions (`02_ground_truth/reference_solutions/`) were generated with **Gemini 4 Argon** (`google/gemini-4-argon`) driving OpenCV dual-space CIE LAB + HSV fiducial tracking and Levenberg-Marquardt nonlinear regression, verified by the author. During the benchmark evaluation of `google/gemini-4-argon`, all 15 trials were executed inside isolated, stateless read-only subagent sessions restricted strictly to reading the task prompt (`05_tasks/task_XX_prompt.md`) and raw video (`01_videos/task_XX.mp4`), with zero access to `02_ground_truth/` or code execution tools.
- **Licensing:** Code is released under the MIT License; videos and ground-truth kinematic datasets are released under CC-BY-4.0. Zero confidential, employer, or proprietary data is included.
- **AI Tool Usage Disclosure:** AI coding assistants (**Gemini 4 Argon**) were used to generate the deterministic OpenCV/Levenberg-Marquardt ground-truth pipeline, format CLI argument parsers, boilerplate OpenRouter/OpenAI API wrappers, and markdown documentation tables. Every physical experiment design, video capture, fiducial marker setup, and grading threshold was engineered and verified by the author.

---

## 11. Main Failure Mode and Hot Take

Separating **nuisance coordinate/phase offsets** (up to $\pm 0.40\text{ s}$ release-frame ambiguity and $\le 100.0\text{ px}$ static marker-datum offset) from **true dynamical modeling errors** via Combined Spatio-Temporal Calibration reveals a clear, informative capability hierarchy across multimodal models (`pass@3` spanning `0.0%` $\rightarrow$ `20.0%` $\rightarrow$ `80.0%`, with 20 passing trials out of 90 total runs). Frontier reasoning models (**`google/gemini-4-argon`** at `80.0% pass@3`, `60.0% pass^3`, `mean_score = 0.810`, **`gpt-6.1-sol`** at `20.0% pass@3`, `mean_score = 0.548`, and **`anthropic/claude-fable-5.2`** at `20.0% pass@3`, `mean_score = 0.762` on completed Tasks 01–03) achieve near-100% symbolic-numerical internal consistency (`0.00–1.77 px` equation-to-table discrepancy) and reliably solve 2D planar rigid-body pushing (`task_02`, `3/3` passes across all three reasoning models). However, non-reasoning and frame-sampled models fail when confronted with high-frequency viscoelastic foreshortening (`task_04`) and 20-second 3D non-planar autoparametric precession (`task_05`, `0/15` passes across all models), demonstrating that long-horizon 3D deformable/coupled dynamics remain an open frontier for embodied AI.

---

## 12. Author and Contact Information

- **Author:** Ernesto Lana
- **IEEE Email:** `e.p.lana@ieee.org`
- **micro1 Expert Email:** `erla7397@expert.micro1.ai`
