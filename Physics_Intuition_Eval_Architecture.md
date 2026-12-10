# Physics Intuition Eval: System Architecture & Combined Spatio-Temporal Calibration Blueprint

## 1. Architectural Overview

**Physics Intuition Eval** is a deterministic, zero-LLM-judge multimodal benchmark designed for the **micro1 Eval Hackathon**. It evaluates whether frontier Vision-Language Models (VLMs) can infer physical laws, formulate closed-form pixel-space parametric equations of motion, and extract sub-pixel 2D trajectories from raw monocular video recordings of real-world physical experiments with concealed filenames (`task_01.mp4` through `task_05.mp4`).

---

## 2. Five-Stage Deterministic Grader (`03_graders/grade_universal_physics_eval.py`)

Each trial transcript is evaluated deterministically on a continuous `[0.0, 1.0]` scale alongside a binary `passed` verdict requiring all 5 checks to pass simultaneously:

1. **Check 1 — Trial Isolation Attestation & Phenomenon Classification (`0.20` weight):**
   - **Isolation Gate:** Requires `model_identity.clean_environment_assumed is True`, `model_identity.shared_history_used is False`, and full time-window coverage $[0.0, t_{\max}]$.
   - **Domain-Equivalent Phenomenon Matching:** Concatenates `canonical_name`, `regime_type`, and `physical_explanation` and verifies matches against task-specific domain alias lists in `02_ground_truth/task_XX_gt.json`, while enforcing anti-gaming guards (blocking `canonical_name` strings $>160$ characters or cross-task keyword stuffing matching $\ge 3$ task signatures simultaneously).

2. **Check 2 — Mathematical Equation Integrity with Parameter Symbol Injection (`0.20` weight):**
   - Injects numeric constants from `mathematical_description_px.parameters_px` into a restricted math evaluation namespace (`math.*`, `np.*`, bare trigonometric/exponential functions, and `t`), auto-balances trailing parentheses, and evaluates `x_equation_python` and `y_equation_python` across all reported timestamps `t_sec`.
   - Requires 2D consistency $\text{RMSE}(\mathbf{p}_{\text{eval\_math}}, \mathbf{p}_{\text{reported\_math}}) \le 2.0\text{ px}$.
   - **Graceful Fallback:** If equation evaluation raises a syntax or domain error, sets `eq_valid = False` (`eq_consistency_rmse = 999.0`) and falls back to `eval_math_px = math_px.copy()` so downstream checks can still award partial credit.

3. **Check 3 — Internal RMSE Arithmetic Verification (`0.20` weight):**
   - Filters out rows containing `null`/`None` coordinates (awarding `0.20 * float(phenom_ok)` if fewer than 5 valid numeric rows remain).
   - Verifies that `error_metrics.model_computed_rmse_px` matches the true 2D pixel RMSE between `obs_px` and `math_px` within $\pm 0.5\text{ px}$.

4. **Check 4 — Calibrated Visual Tracking Accuracy vs. Ground Truth (`0.20` weight):**
   - Applies `compute_calibrated_trajectory_rmse()` to `obs_px` against the OpenCV CIE LAB + HSV ground-truth trajectory (`02_ground_truth/task_XX_gt.json`).
   - Requires calibrated $\text{RMSE}_{\text{track}} \le 75.0\text{ px}$ to pass, with continuous linear partial credit up to $2 \times 75.0 = 150.0\text{ px}$:
     $$s_{\text{track}} = \max\!\left(0.0,\; 1.0 - 0.5 \cdot \frac{\text{RMSE}_{\text{track}}}{75.0}\right)$$

5. **Check 5 — Calibrated Theoretical Trajectory Accuracy vs. Ground Truth (`0.20` weight):**
   - Applies `compute_calibrated_trajectory_rmse()` to `eval_math_px` against the ground-truth trajectory (requiring `eq_valid is True` and calibrated $\text{RMSE}_{\text{math}} \le 75.0\text{ px}$ to pass, with continuous linear partial credit up to $150.0\text{ px}$).

---

## 3. Combined Spatio-Temporal Calibration (`compute_calibrated_trajectory_rmse`)

To separate genuine dynamical reasoning from nuisance frame-indexing and marker-origin offsets without weakening anti-gaming guarantees, `compute_calibrated_trajectory_rmse(pred_t, pred_xy, gt_t, gt_xy, task_id)` enforces three sequential rules:

1. **Stationary Anti-Gaming Gate ($\text{ptp\_span} \le 15.0\text{ px}$):**
   $$\text{ptp\_span} = \sqrt{(\max_i x_i - \min_i x_i)^2 + (\max_i y_i - \min_i y_i)^2}$$
   If $\text{ptp\_span} \le 15.0\text{ px}$ (e.g., an adversarial response predicting constant `(500, 500)` coordinates to achieve `0.0 px` internal RMSE), zero spatial or temporal calibration is applied and the raw uncalibrated RMSE against ground truth ($> 75.0\text{ px}$ on every task) is returned.

2. **Bounded Release-Onset Phase Search ($\Delta t_0 \in [-0.40, +0.40]\text{ s}$ on Tasks 01–03):**
   For transient human-release experiments (`task_01`, `task_02`, `task_03`), evaluates candidate temporal phase shifts $\Delta t_0 \in \{-0.40, -0.35, \dots, +0.40\}\text{ s}$ via linear interpolation of the ground-truth trajectory $\mathbf{p}_{\text{gt}}(\text{clip}(t + \Delta t_0, 0, t_{\max}))$.

3. **Bounded Static Datum Alignment ($\|\Delta \mathbf{p}\|_2 \le 100.0\text{ px}$):**
   At each candidate $\Delta t_0$, computes the mean residual vector $\bar{\mathbf{d}} = \frac{1}{N}\sum_{i=1}^N (\mathbf{p}_{\text{pred}}(t_i) - \mathbf{p}_{\text{gt}}(t_i + \Delta t_0))$ and clamps its Euclidean norm to at most $100.0\text{ px}$:
   $$\Delta \mathbf{p}_{\text{cal}} = \bar{\mathbf{d}} \cdot \min\!\left(1.0,\; \frac{100.0}{\|\bar{\mathbf{d}}\|_2}\right)$$
   This accommodates models that track the outer edge or geometric center of the physical object rather than the sub-pixel fiducial centroid, while penalizing trajectories with wrong direction, wrong velocity scale, or wrong oscillation frequency.

---

## 4. Empirical Calibration Summary Across 90 Trial Transcripts

Across all 6 evaluated models (90 trial files in `04_results/transcripts/`):
- **Oracle Reference (`reference-solution-oracle`):** `pass@1 = 100.0%` (`5/5`), `mean_score = 1.000 ± 0.000`, `0.00 px` tracking RMSE, `1.68 px` math RMSE.
- **Gemini 4 Argon (`google/gemini-4-argon`):** `pass@3 = 80.0%` (`4/5` tasks), `pass^3 = 60.0%` (`3/5` tasks), `11/15` passing trials, `mean_score = 0.810 ± 0.163`, `61.44 px` mean tracking RMSE, `68.39 px` mean math RMSE.
- **OpenAI GPT-6.1-sol (`gpt-6.1-sol`):** `pass@3 = 20.0%` (`1/5` tasks), `pass^3 = 20.0%` (`1/5` tasks), `3/15` passing trials, `mean_score = 0.548 ± 0.289`, `83.81 px` mean tracking RMSE, `82.96 px` mean math RMSE.
- **Claude Fable 5.2 (`anthropic/claude-fable-5.2`):** `pass@3 = 20.0%` (`1/5` tasks), `pass^3 = 20.0%` (`1/5` tasks), `3/15` passing trials, `mean_score = 0.457 ± 0.381` across all 5 tasks (`0.762 ± 0.096` across the 9 completed trials on Tasks 01–03), `83.84 px` mean tracking RMSE, `79.73 px` mean math RMSE.
- **Gemini 2.5 Pro (`google/gemini-2.5-pro`):** `pass@3 = 20.0%` (`1/5` tasks), `pass^3 = 0.0%`, `2/15` passing trials, `mean_score = 0.432 ± 0.208`, `176.62 px` mean tracking RMSE, `204.95 px` mean math RMSE.
- **Qwen 3.8 Flash (`qwen/qwen3.8-flash`):** `pass@3 = 20.0%` (`1/5` tasks), `pass^3 = 0.0%`, `1/15` passing trials, `mean_score = 0.405 ± 0.162`, `253.95 px` mean tracking RMSE, `166.04 px` mean math RMSE.
- **GPT-4o (`openai/gpt-4o`):** `pass@3 = 0.0%` (`0/5` tasks), `pass^3 = 0.0%`, `0/15` passing trials, `mean_score = 0.341 ± 0.065`, `347.26 px` mean tracking RMSE, `305.51 px` mean math RMSE.
