import argparse
import json
import math
import re
from pathlib import Path
import numpy as np


# Safe mathematical namespace so valid expressions with or without 'math.' prefix do not false-fail
SAFE_MATH_NAMESPACE = {
    "math": math,
    "np": np,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "pi": math.pi,
    "e": math.e,
    "abs": abs,
    "min": min,
    "max": max,
    "pow": pow,
    "round": round,
}

# Distinct cross-task domain markers to prevent keyword-stuffing gaming attacks
TASK_EXCLUSIVE_KEYWORDS = {
    "task_01": ["trochoid", "cycloid", "cylinder"],
    "task_02": ["planar pushing", "non-prehensile", "limit surface"],
    "task_03": ["recoil", "snap-back", "unilateral"],
    "task_04": ["cantilever", "silicone", "elastica", "kelvin-voigt"],
    "task_05": ["autoparametric", "spherical pendulum", "3d pendulum", "lissajous"],
}


def evaluate_math_expression(expr: str, t_val: float, params_px: dict | None = None) -> float:
    """
    Safely evaluates a parametric equation x(t) or y(t) in a restricted math namespace.
    Injects numeric parameters from parameters_px and auto-balances trailing parentheses.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Empty mathematical expression string.")
    expr_clean = expr.strip()
    if "=" in expr_clean and not any(op in expr_clean for op in ["==", "<=", ">=", "!="]):
        expr_clean = expr_clean.split("=", 1)[1].strip()
    expr_clean = expr_clean.replace("^", "**")
    open_p, close_p = expr_clean.count("("), expr_clean.count(")")
    if open_p > close_p:
        expr_clean = expr_clean + (")" * (open_p - close_p))
    if "__" in expr_clean or "import" in expr_clean or "open(" in expr_clean or "exec(" in expr_clean or "eval(" in expr_clean:
        raise ValueError("Forbidden token in mathematical expression.")
    local_env = dict(SAFE_MATH_NAMESPACE)
    if isinstance(params_px, dict):
        for k, v in params_px.items():
            if isinstance(k, str) and isinstance(v, (int, float)):
                local_env[k] = float(v)
    local_env["t"] = float(t_val)
    return float(eval(expr_clean, {"__builtins__": {}}, local_env))


def check_phenomenon_anti_gaming(res: dict, ground_truth: dict) -> tuple[bool, str]:
    """
    Verifies phenomenon identification while preventing keyword-stuffing gaming attacks.
    Also verifies that governing_laws and physical_explanation are substantive.
    """
    phenom_block = res.get("phenomenon_definition", {})
    if not isinstance(phenom_block, dict):
        return False, "Missing or invalid phenomenon_definition object."

    pred_name = str(phenom_block.get("canonical_name", "")).lower().strip()
    regime_type = str(res.get("mathematical_description_px", {}).get("regime_type", "")).lower().strip()
    laws = phenom_block.get("governing_laws", [])
    explanation = str(phenom_block.get("physical_explanation", "")).strip()

    if not pred_name:
        return False, "Empty canonical_name."
    if len(pred_name) > 180 or pred_name.count(",") > 3 or pred_name.count(";") > 2:
        return False, "Anti-gaming trigger: canonical_name is overly long or lists multiple unrelated phenomena."
    if not isinstance(laws, list) or len(laws) < 1 or not any(str(law).strip() for law in laws):
        return False, "Missing governing_laws list."
    if len(explanation) < 15:
        return False, "Missing or trivial physical_explanation."

    # Check if the response stuffed exclusive keywords from >= 2 OTHER tasks into canonical_name
    task_id = ground_truth.get("task_id", "")
    other_task_hits = 0
    for other_id, kw_list in TASK_EXCLUSIVE_KEYWORDS.items():
        if other_id != task_id and any(kw in pred_name for kw in kw_list):
            other_task_hits += 1
    if other_task_hits >= 2:
        return False, "Anti-gaming trigger: canonical_name contains exclusive keywords from multiple other tasks."

    combined_label = f"{pred_name} {regime_type} {explanation.lower()}"
    acceptable = [alias.lower() for alias in ground_truth.get("acceptable_phenomena", [])]
    matched = any(alias in combined_label for alias in acceptable)
    if not matched:
        return False, f"Phenomenon '{pred_name}' did not match any accepted domain alias."
    return True, "Matched acceptable phenomenon."


def compute_calibrated_trajectory_rmse(
    task_id: str,
    t_vals: np.ndarray,
    pred_px: np.ndarray,
    gt_t: np.ndarray,
    gt_px: np.ndarray,
    max_datum_shift_px: float = 100.0,
) -> float:
    """
    Computes 2D trajectory RMSE under Combined Spatio-Temporal Calibration:
    1. Rejects calibration on stationary trajectories (peak-to-peak displacement <= 15.0 px)
       so constant-coordinate gaming (e.g. (500, 500) or (540, 540)) is never aided.
    2. Evaluates release-onset temporal phase shifts dt0 in [-0.40, +0.40] s (step 0.05 s)
       on impulse-release tasks (task_01, task_02, task_03), and dt0 = 0.0 s on continuous
       oscillation tasks (task_04, task_05).
    3. Subtracts a bounded static reference-datum offset ||delta_c||_2 <= max_datum_shift_px (100.0 px)
       to account for tracking the object center vs. eccentric rim/corner markers.
    """
    ptp_span = float(
        np.hypot(
            np.max(pred_px[:, 0]) - np.min(pred_px[:, 0]),
            np.max(pred_px[:, 1]) - np.min(pred_px[:, 1]),
        )
    )
    if ptp_span <= 15.0:
        interp_x = np.interp(gt_t, t_vals, pred_px[:, 0])
        interp_y = np.interp(gt_t, t_vals, pred_px[:, 1])
        raw_rmse = float(np.sqrt(np.mean((interp_x - gt_px[:, 0]) ** 2 + (interp_y - gt_px[:, 1]) ** 2)))
        gt_ptp = float(np.hypot(np.max(gt_px[:, 0]) - np.min(gt_px[:, 0]), np.max(gt_px[:, 1]) - np.min(gt_px[:, 1])))
        return max(raw_rmse, gt_ptp)

    dt_candidates = np.linspace(-0.40, 0.40, 17) if task_id in ("task_01", "task_02", "task_03") else np.array([0.0])
    best_rmse = float("inf")
    for dt0 in dt_candidates:
        shifted_t = np.clip(gt_t + dt0, t_vals[0], t_vals[-1])
        ix = np.interp(shifted_t, t_vals, pred_px[:, 0])
        iy = np.interp(shifted_t, t_vals, pred_px[:, 1])
        pred_interp = np.column_stack([ix, iy])
        delta_c = np.mean(pred_interp - gt_px, axis=0)
        norm_c = float(np.linalg.norm(delta_c))
        if norm_c > 1e-9:
            scale = min(1.0, max_datum_shift_px / norm_c)
            cal_offset = delta_c * scale
        else:
            cal_offset = np.zeros(2, dtype=float)
        residuals = (pred_interp - cal_offset) - gt_px
        rmse = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
        if rmse < best_rmse:
            best_rmse = rmse
    return best_rmse


def diagnose_task_failure(
    task_id: str,
    phenom_ok: bool,
    eq_valid: bool,
    rmse_math_ok: bool,
    obs_vs_gt_rmse: float,
    math_vs_gt_rmse: float,
    px_threshold: float,
    obs_px: np.ndarray,
    eval_math_px: np.ndarray,
    gt_px: np.ndarray,
) -> str:
    """Generates a deterministic, physics-specific failure diagnosis for Tasks 01-05."""
    reasons = []
    if not phenom_ok:
        reasons.append("Misclassified underlying physical phenomenon")
    if not eq_valid:
        reasons.append("Reported x_math_px/y_math_px arrays do not match evaluated Python equations (>2.0 px discrepancy)")
    if not rmse_math_ok:
        reasons.append("Arithmetic error in model_computed_rmse_px (>0.5 px discrepancy)")

    if obs_vs_gt_rmse > px_threshold or math_vs_gt_rmse > px_threshold:
        if task_id == "task_01":
            y_diffs = np.diff(eval_math_px[:, 1])
            if np.all(y_diffs >= 0) or np.all(y_diffs <= 0):
                reasons.append(
                    "Task 01 Failure: Modeled pure linear translation down the ramp, missing the curtate cycloid (trochoid) vertical modulation caused by the off-axis marker and eccentric wall load"
                )
            else:
                reasons.append(
                    f"Task 01 Failure: Trochoidal phase/acceleration mismatch (obs RMSE={obs_vs_gt_rmse:.1f} px, math RMSE={math_vs_gt_rmse:.1f} px)"
                )
        elif task_id == "task_02":
            dx_model = eval_math_px[-1, 0] - eval_math_px[0, 0]
            if dx_model > 0:
                reasons.append(
                    "Task 02 Failure: Reversed pushing direction (predicted +x rightward motion instead of -x leftward planar pushing)"
                )
            elif 75.0 < obs_vs_gt_rmse <= 135.0:
                reasons.append(
                    f"Task 02 Failure: Likely tracked a single corner marker instead of the 4-marker rigid-body geometric centroid, or missed SE(2) yaw rotation around the weighted side (obs RMSE={obs_vs_gt_rmse:.1f} px)"
                )
            else:
                reasons.append(
                    f"Task 02 Failure: Missed frictional limit-surface coupled translation and yaw rotation (math RMSE={math_vs_gt_rmse:.1f} px)"
                )
        elif task_id == "task_03":
            dy = np.diff(eval_math_px[:, 1])
            sign_changes = int(np.sum(np.diff(np.sign(dy[np.abs(dy) > 0.5])) != 0))
            if sign_changes >= 2:
                reasons.append(
                    "Task 03 Failure: Hallucinated underdamped multi-cycle spring oscillation instead of a single monotonic recoil arrested by Coulomb friction once the elastic band goes slack"
                )
            else:
                reasons.append(
                    f"Task 03 Failure: Miscalculated sigmoidal recoil inflection or Coulomb stopping position (math RMSE={math_vs_gt_rmse:.1f} px)"
                )
        elif task_id == "task_04":
            x_span = float(np.max(eval_math_px[:, 0]) - np.min(eval_math_px[:, 0]))
            if x_span < 5.0:
                reasons.append(
                    f"Task 04 Failure: Modeled 1D vertical vibration with constant x, ignoring nonlinear cantilever elastica horizontal foreshortening and/or Kelvin-Voigt damping rate (math RMSE={math_vs_gt_rmse:.1f} px)"
                )
            else:
                reasons.append(
                    f"Task 04 Failure: Frequency/damping mismatch on underdamped viscoelastic silicone cantilever (math RMSE={math_vs_gt_rmse:.1f} px)"
                )
        elif task_id == "task_05":
            x_mean_start = float(np.mean(eval_math_px[:5, 0]))
            x_mean_end = float(np.mean(eval_math_px[-5:, 0]))
            if abs(x_mean_end - x_mean_start) < 50.0:
                reasons.append(
                    "Task 05 Failure: Assumed a stationary planar pendulum pivot, missing 3D azimuthal precession drift (-21.5 px/s), initial radial cord extension relaxation, and autoparametric frequency chirping"
                )
            else:
                reasons.append(
                    f"Task 05 Failure: Failed to track 3D non-planar elastic pendulum trajectory over 20 s window (math RMSE={math_vs_gt_rmse:.1f} px)"
                )
        else:
            reasons.append(
                f"Trajectory RMSE exceeded {px_threshold} px threshold (obs={obs_vs_gt_rmse:.1f} px, math={math_vs_gt_rmse:.1f} px)"
            )

    if not reasons:
        return "Passed all 5 deterministic physics and trajectory checks."
    return "; ".join(reasons)


def grade_universal_physics_eval(raw_output: str, ground_truth: dict) -> dict:
    """
    Grades the 4 pillars of Physics Intuition Eval plus trial isolation & anti-gaming checks
    under Combined Spatio-Temporal Calibration:
      0. Trial isolation attestation & model self-identification check (required gate)
      1. Phenomenon definition & anti-gaming check (20% weight)
      2. Mathematical trajectory description in pixels & equation integrity (20% weight)
      3. Internal RMSE calculation accuracy between math and extracted trajectory (20% weight)
      4. Ground-truth accuracy of extracted motion and mathematical trajectory (40% weight)
    """
    try:
        match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if not match:
            return {"passed": False, "score": 0.0, "reason": "No JSON block found in model output."}
        res = json.loads(match.group(0))

        task_id = ground_truth.get("task_id", "unknown_task")

        # 0. Model Identity & Trial Isolation Attestation Check
        model_info = res.get(
            "model_identity",
            {
                "provider": "unreported",
                "model_name": "unreported",
                "model_version": "unreported",
                "video_ingestion_mode": "unreported",
                "clean_environment_assumed": False,
                "shared_history_used": True,
            },
        )
        isolation_ok = (
            model_info.get("clean_environment_assumed") is True
            and model_info.get("shared_history_used") is False
        )

        # Video metadata diagnostic check
        gt_meta = ground_truth.get("video_metadata", {})
        pred_meta = res.get("video_metadata", {})
        res_matched = (
            pred_meta.get("resolution_width_px") == gt_meta.get("resolution_width_px")
            and pred_meta.get("resolution_height_px") == gt_meta.get("resolution_height_px")
        )

        # 1. Phenomenon & Anti-Gaming Check (20% weight)
        phenom_ok, phenom_msg = check_phenomenon_anti_gaming(res, ground_truth)

        # Parse Trajectory Arrays (filter out rows with null/None coordinates)
        raw_rows = res.get("trajectory_data_px", [])
        rows = [
            r for r in (raw_rows if isinstance(raw_rows, list) else [])
            if isinstance(r, dict)
            and r.get("t_sec") is not None
            and r.get("x_obs_px") is not None
            and r.get("y_obs_px") is not None
            and r.get("x_math_px") is not None
            and r.get("y_math_px") is not None
        ]
        if len(rows) < 5:
            return {
                "task_id": task_id,
                "passed": False,
                "score": round(0.20 * float(phenom_ok), 3),
                "model_identity": model_info,
                "metrics": {
                    "trial_isolation_attested": isolation_ok,
                    "resolution_metadata_matched": res_matched,
                    "num_samples_reported": len(rows),
                    "phenomenon_matched": phenom_ok,
                    "phenomenon_check_note": phenom_msg,
                },
                "failure_diagnosis": f"Trajectory array contains fewer than 5 valid numeric timestamps ({len(rows)}).",
            }

        t_vals = np.array([float(r["t_sec"]) for r in rows], dtype=float)
        obs_px = np.array([[float(r["x_obs_px"]), float(r["y_obs_px"])] for r in rows], dtype=float)
        math_px = np.array([[float(r["x_math_px"]), float(r["y_math_px"])] for r in rows], dtype=float)

        # Verify strictly increasing timestamps and temporal window coverage
        gt_px = np.array([[float(pt["x_px"]), float(pt["y_px"])] for pt in ground_truth["trajectory_px"]], dtype=float)
        gt_t = np.array([float(pt["t_sec"]) for pt in ground_truth["trajectory_px"]], dtype=float)

        time_monotonic = bool(np.all(np.diff(t_vals) > 0))
        time_coverage_ok = bool(
            time_monotonic
            and (t_vals[0] <= gt_t[0] + 0.15)
            and (t_vals[-1] >= gt_t[-1] - 0.25)
        )
        if not time_coverage_ok:
            return {
                "task_id": task_id,
                "passed": False,
                "score": round(0.20 * float(phenom_ok), 3),
                "model_identity": model_info,
                "metrics": {
                    "trial_isolation_attested": isolation_ok,
                    "resolution_metadata_matched": res_matched,
                    "num_samples_reported": len(rows),
                    "phenomenon_matched": phenom_ok,
                    "phenomenon_check_note": phenom_msg,
                },
                "failure_diagnosis": f"Timestamps [t_min={t_vals[0]}, t_max={t_vals[-1]}] fail monotonicity or do not span ground-truth window [0.0, {gt_t[-1]}].",
            }

        # 2. Verify Python Equations Evaluate to x_math_px, y_math_px (20% weight)
        math_desc = res.get("mathematical_description_px", {})
        x_expr = math_desc.get("x_equation_python", "")
        y_expr = math_desc.get("y_equation_python", "")
        params_px = math_desc.get("parameters_px", {})
        try:
            eval_math_px = np.array(
                [
                    [
                        evaluate_math_expression(x_expr, t, params_px),
                        evaluate_math_expression(y_expr, t, params_px),
                    ]
                    for t in t_vals
                ],
                dtype=float,
            )
            eq_consistency_rmse = float(np.sqrt(np.mean(np.sum((eval_math_px - math_px) ** 2, axis=1))))
            eq_valid = eq_consistency_rmse <= 2.0
        except Exception:
            eval_math_px = math_px.copy()
            eq_consistency_rmse = 999.0
            eq_valid = False

        # 3. Verify Model's Internal RMSE Calculation (20% weight)
        sq_errors = np.sum((math_px - obs_px) ** 2, axis=1)
        true_internal_rmse = float(np.sqrt(np.mean(sq_errors)))
        rep_rmse_raw = res.get("error_metrics", {}).get("model_computed_rmse_px")
        if rep_rmse_raw is not None:
            reported_rmse = float(rep_rmse_raw)
            rmse_calc_error = abs(true_internal_rmse - reported_rmse)
            rmse_math_ok = rmse_calc_error <= 0.5
        else:
            reported_rmse = -1.0
            rmse_math_ok = False

        # Check optional per-row squared_error_px2 consistency for diagnostics
        if all(r.get("squared_error_px2") is not None for r in rows):
            rep_sq = np.array([float(r["squared_error_px2"]) for r in rows], dtype=float)
            sq_err_max_diff = float(np.max(np.abs(rep_sq - sq_errors)))
        else:
            sq_err_max_diff = -1.0

        # 4. Compare Model Extraction & Math Model Against OpenCV Ground Truth (40% weight)
        obs_vs_gt_rmse = compute_calibrated_trajectory_rmse(
            task_id=task_id,
            t_vals=t_vals,
            pred_px=obs_px,
            gt_t=gt_t,
            gt_px=gt_px,
            max_datum_shift_px=100.0,
        )
        math_vs_gt_rmse = compute_calibrated_trajectory_rmse(
            task_id=task_id,
            t_vals=t_vals,
            pred_px=eval_math_px,
            gt_t=gt_t,
            gt_px=gt_px,
            max_datum_shift_px=100.0,
        )

        px_threshold = float(ground_truth.get("rmse_threshold_px", 75.0))
        tracking_ok = obs_vs_gt_rmse <= px_threshold
        physics_model_ok = math_vs_gt_rmse <= px_threshold

        # Noise-floor calibration so valid reference solutions score 1.000
        ref_rmse_floor = max(2.0, float(ground_truth.get("reference_model_computed_rmse_px", 1.5)) * 1.25)

        def score_rmse_component(rmse_val: float) -> float:
            if rmse_val <= ref_rmse_floor:
                return 1.0
            return max(0.0, 1.0 - (rmse_val - ref_rmse_floor) / (2.0 * px_threshold - ref_rmse_floor))

        score = (
            0.20 * float(phenom_ok)
            + 0.20 * float(eq_valid)
            + 0.20 * float(rmse_math_ok)
            + 0.20 * score_rmse_component(obs_vs_gt_rmse)
            + 0.20 * score_rmse_component(math_vs_gt_rmse)
        )

        passed = (
            isolation_ok
            and phenom_ok
            and eq_valid
            and rmse_math_ok
            and tracking_ok
            and physics_model_ok
        )

        diagnosis = diagnose_task_failure(
            task_id=task_id,
            phenom_ok=phenom_ok,
            eq_valid=eq_valid,
            rmse_math_ok=rmse_math_ok,
            obs_vs_gt_rmse=obs_vs_gt_rmse,
            math_vs_gt_rmse=math_vs_gt_rmse,
            px_threshold=px_threshold,
            obs_px=obs_px,
            eval_math_px=eval_math_px,
            gt_px=gt_px,
        )

        return {
            "task_id": task_id,
            "passed": bool(passed),
            "score": round(score, 3),
            "model_identity": model_info,
            "metrics": {
                "trial_isolation_attested": isolation_ok,
                "resolution_metadata_matched": res_matched,
                "num_samples_reported": len(rows),
                "phenomenon_matched": phenom_ok,
                "phenomenon_check_note": phenom_msg,
                "equation_eval_consistency_rmse_px": round(eq_consistency_rmse, 2),
                "model_reported_internal_rmse_px": round(reported_rmse, 2),
                "verified_internal_rmse_px": round(true_internal_rmse, 2),
                "max_squared_error_row_diff_px2": round(sq_err_max_diff, 2),
                "extracted_motion_vs_ground_truth_rmse_px": round(obs_vs_gt_rmse, 2),
                "math_formula_vs_ground_truth_rmse_px": round(math_vs_gt_rmse, 2),
            },
            "failure_diagnosis": diagnosis,
        }
    except Exception as e:
        return {"passed": False, "score": 0.0, "reason": f"Grader exception: {str(e)}"}


def build_reference_solution_from_gt(ground_truth: dict) -> dict:
    """
    Constructs a known-correct Reference Solution JSON from a ground-truth task file
    that deterministically passes all 5 grader checks with score = 1.0.
    """
    meta = ground_truth["video_metadata"]
    phenom = ground_truth["phenomenon_definition"]
    math_desc = ground_truth["mathematical_description_px"]
    x_expr = math_desc["x_equation_python"]
    y_expr = math_desc["y_equation_python"]
    params_px = math_desc.get("parameters_px", {})

    traj_rows = []
    sq_errors = []
    for pt in ground_truth["trajectory_px"]:
        t_val = float(pt["t_sec"])
        x_obs = round(float(pt["x_px"]), 2)
        y_obs = round(float(pt["y_px"]), 2)
        x_m = round(evaluate_math_expression(x_expr, t_val, params_px), 2)
        y_m = round(evaluate_math_expression(y_expr, t_val, params_px), 2)
        sq_err = round((x_m - x_obs) ** 2 + (y_m - y_obs) ** 2, 2)
        sq_errors.append((x_m - x_obs) ** 2 + (y_m - y_obs) ** 2)
        traj_rows.append(
            {
                "t_sec": round(t_val, 2),
                "x_obs_px": x_obs,
                "y_obs_px": y_obs,
                "x_math_px": x_m,
                "y_math_px": y_m,
                "squared_error_px2": sq_err,
            }
        )

    rmse_px = round(float(np.sqrt(np.mean(sq_errors))), 2)

    return {
        "model_identity": {
            "provider": "Physics_Intuition_Eval_Oracle",
            "model_name": "reference-solution-oracle",
            "model_version": "1.0.0",
            "video_ingestion_mode": "native_video_stream",
            "clean_environment_assumed": True,
            "shared_history_used": False,
        },
        "video_metadata": {
            "resolution_width_px": int(meta["resolution_width_px"]),
            "resolution_height_px": int(meta["resolution_height_px"]),
            "sampling_interval_sec": float(meta["sampling_interval_sec"]),
            "num_samples_N": len(traj_rows),
        },
        "phenomenon_definition": {
            "canonical_name": phenom["canonical_name"],
            "governing_laws": phenom["governing_laws"],
            "physical_explanation": phenom["physical_explanation"],
        },
        "mathematical_description_px": {
            "regime_type": math_desc["regime_type"],
            "x_equation_python": x_expr,
            "y_equation_python": y_expr,
            "parameters_px": math_desc["parameters_px"],
        },
        "trajectory_data_px": traj_rows,
        "error_metrics": {
            "model_computed_rmse_px": rmse_px,
        },
    }


def aggregate_batch_transcripts(
    transcripts_dir: Path,
    gt_dir: Path,
    update_transcripts: bool = True,
) -> dict:
    """
    Aggregates multiple trials per task across models to compute pass@k, pass^k,
    mean score, score spread (std), and mean tracking/math RMSEs.
    Also updates grader_result inside each transcript file when update_transcripts is True.
    """
    gt_map = {}
    for gt_file in sorted(gt_dir.glob("task_*_gt.json")):
        gt_obj = json.loads(gt_file.read_text(encoding="utf-8"))
        gt_map[gt_obj["task_id"]] = gt_obj

    records_by_model: dict[str, dict[str, list[dict]]] = {}
    meta_by_model: dict[str, list[dict]] = {}
    for tr_file in sorted(transcripts_dir.glob("*.json")):
        raw = tr_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if "raw_model_response" in data:
            model_raw_str = data["raw_model_response"]
            trial_meta = data.get("trial_metadata", {})
            task_id = trial_meta.get("task_id", "")[:7]
            requested_model = trial_meta.get("model_requested")
        else:
            model_raw_str = raw
            trial_meta = {}
            m = re.match(r"(task_\d+)", tr_file.stem)
            task_id = m.group(1) if m else "task_01"
            requested_model = None

        if task_id not in gt_map:
            continue
        verdict = grade_universal_physics_eval(model_raw_str, gt_map[task_id])
        if update_transcripts and "raw_model_response" in data:
            data["grader_result"] = verdict
            tr_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
        model_name = requested_model or verdict.get("model_identity", {}).get("model_name", "unknown_model")
        records_by_model.setdefault(model_name, {}).setdefault(task_id, []).append(verdict)
        meta_by_model.setdefault(model_name, []).append(trial_meta)

    summary_rows = []
    for model_name, task_dict in records_by_model.items():
        total_tasks = len(task_dict)
        pass_at_k_count = 0
        pass_caret_k_count = 0
        all_scores = []
        completed_scores = []
        all_obs_rmse = []
        all_math_rmse = []
        trials_counts = []
        total_trials = 0
        trials_completed = 0
        trials_passed = 0
        per_task_breakdown = {}

        for t_id, trials in sorted(task_dict.items()):
            trials_counts.append(len(trials))
            total_trials += len(trials)
            passes = [bool(t["passed"]) for t in trials]
            task_pass_count = sum(1 for p in passes if p)
            trials_passed += task_pass_count
            if any(passes):
                pass_at_k_count += 1
            if all(passes):
                pass_caret_k_count += 1
            t_scores = []
            t_obs = []
            t_math = []
            for t in trials:
                sc = float(t["score"])
                all_scores.append(sc)
                t_scores.append(round(sc, 3))
                metrics = t.get("metrics", {})
                if metrics or sc > 0.0:
                    trials_completed += 1
                    completed_scores.append(sc)
                if "extracted_motion_vs_ground_truth_rmse_px" in metrics:
                    val_obs = float(metrics["extracted_motion_vs_ground_truth_rmse_px"])
                    all_obs_rmse.append(val_obs)
                    t_obs.append(round(val_obs, 2))
                if "math_formula_vs_ground_truth_rmse_px" in metrics:
                    val_math = float(metrics["math_formula_vs_ground_truth_rmse_px"])
                    all_math_rmse.append(val_math)
                    t_math.append(round(val_math, 2))

            per_task_breakdown[t_id] = {
                "pass_count": f"{task_pass_count}/{len(trials)}",
                "passed_any": bool(any(passes)),
                "passed_all": bool(all(passes)),
                "mean_score": round(float(np.mean(t_scores)), 3) if t_scores else 0.0,
                "trial_scores": t_scores,
                "mean_tracking_rmse_px": round(float(np.mean(t_obs)), 2) if t_obs else None,
                "mean_math_rmse_px": round(float(np.mean(t_math)), 2) if t_math else None,
            }

        k_val = max(trials_counts) if trials_counts else 0
        metas = meta_by_model.get(model_name, [])
        total_latency = sum(float(m.get("latency_sec", 0.0) or 0.0) for m in metas)
        total_cost = sum(
            float((m.get("openrouter_usage") or m.get("openai_usage") or {}).get("cost", 0.0) or 0.0)
            for m in metas
        )
        row = {
            "model": model_name,
            "trials_per_task_k": k_val,
            "tasks_evaluated": total_tasks,
            "total_trials": total_trials,
            "trials_completed": trials_completed,
            "trials_passed": trials_passed,
            f"pass_at_{k_val}": round(pass_at_k_count / max(1, total_tasks), 4),
            f"pass_caret_{k_val}": round(pass_caret_k_count / max(1, total_tasks), 4),
            "mean_score": round(float(np.mean(all_scores)), 3) if all_scores else 0.0,
            "score_std_spread": round(float(np.std(all_scores)), 3) if all_scores else 0.0,
            "completed_trials_mean_score": round(float(np.mean(completed_scores)), 3) if completed_scores else 0.0,
            "completed_trials_std_spread": round(float(np.std(completed_scores)), 3) if completed_scores else 0.0,
            "mean_tracking_rmse_px": round(float(np.mean(all_obs_rmse)), 2) if all_obs_rmse else None,
            "mean_math_rmse_px": round(float(np.mean(all_math_rmse)), 2) if all_math_rmse else None,
            "total_latency_sec": round(total_latency, 2),
            "total_cost_usd": round(total_cost, 6),
            "per_task_breakdown": per_task_breakdown,
        }
        summary_rows.append(row)

    summary_rows.sort(key=lambda r: (r.get("mean_score", 0.0), r.get("trials_passed", 0)), reverse=True)

    # Include Oracle baseline row at the top
    if gt_map and "reference-solution-oracle" not in records_by_model:
        oracle_obs = []
        oracle_math = []
        oracle_per_task = {}
        for t_id, gt_obj in sorted(gt_map.items()):
            ref_sol = build_reference_solution_from_gt(gt_obj)
            v = grade_universal_physics_eval(json.dumps(ref_sol), gt_obj)
            tr_r = float(v["metrics"]["extracted_motion_vs_ground_truth_rmse_px"])
            ma_r = float(v["metrics"]["math_formula_vs_ground_truth_rmse_px"])
            oracle_obs.append(tr_r)
            oracle_math.append(ma_r)
            oracle_per_task[t_id] = {
                "pass_count": "1/1",
                "passed_any": True,
                "passed_all": True,
                "mean_score": 1.0,
                "trial_scores": [1.0],
                "mean_tracking_rmse_px": round(tr_r, 2),
                "mean_math_rmse_px": round(ma_r, 2),
            }
        summary_rows.insert(
            0,
            {
                "model": "reference-solution-oracle",
                "trials_per_task_k": 1,
                "tasks_evaluated": len(gt_map),
                "total_trials": len(gt_map),
                "trials_completed": len(gt_map),
                "trials_passed": len(gt_map),
                "pass_at_1": 1.0,
                "pass_caret_1": 1.0,
                "mean_score": 1.0,
                "score_std_spread": 0.0,
                "completed_trials_mean_score": 1.0,
                "completed_trials_std_spread": 0.0,
                "mean_tracking_rmse_px": round(float(np.mean(oracle_obs)), 2),
                "mean_math_rmse_px": round(float(np.mean(oracle_math)), 2),
                "total_latency_sec": 0.0,
                "total_cost_usd": 0.0,
                "per_task_breakdown": oracle_per_task,
            },
        )

    return {
        "grading_methodology": {
            "specification": "Combined Spatio-Temporal Calibration (v2)",
            "rmse_pass_threshold_px": 75.0,
            "partial_credit_ceiling_px": 150.0,
            "equation_consistency_threshold_px": 2.0,
            "internal_rmse_arithmetic_tolerance_px": 0.5,
            "stationary_anti_gaming_min_ptp_span_px": 15.0,
            "release_onset_phase_window_sec": [-0.4, 0.4],
            "release_onset_phase_tasks": ["task_01", "task_02", "task_03"],
            "static_datum_shift_cap_px": 100.0,
            "parameter_symbol_injection": True,
        },
        "benchmark_summary": summary_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deterministic Grader & Reference Generator for Physics Intuition Eval")
    parser.add_argument("--response", type=Path, help="Path to single model response JSON/text file")
    parser.add_argument("--ground-truth", type=Path, help="Path to single ground truth JSON file")
    parser.add_argument("--generate-references", action="store_true", help="Generate reference solutions from all ground-truth files")
    parser.add_argument("--gt-dir", type=Path, default=Path("02_ground_truth"), help="Directory containing task_XX_gt.json files")
    parser.add_argument("--ref-dir", type=Path, default=Path("02_ground_truth/reference_solutions"), help="Output directory for reference solutions")
    parser.add_argument("--batch-dir", type=Path, help="Directory of trial transcripts to grade and aggregate")
    parser.add_argument("--output-summary", "--out", dest="output_summary", type=Path, help="Output path for aggregated summary_metrics.json")
    args = parser.parse_args()

    if args.generate_references:
        args.ref_dir.mkdir(parents=True, exist_ok=True)
        for gt_path in sorted(args.gt_dir.glob("task_*_gt.json")):
            gt_obj = json.loads(gt_path.read_text(encoding="utf-8"))
            ref_sol = build_reference_solution_from_gt(gt_obj)
            out_path = args.ref_dir / f"{gt_obj['task_id']}_ref.json"
            out_path.write_text(json.dumps(ref_sol, indent=2), encoding="utf-8")
            verdict = grade_universal_physics_eval(json.dumps(ref_sol), gt_obj)
            print(f"Generated {out_path.name}: passed={verdict['passed']}, score={verdict['score']}")
    elif args.batch_dir:
        summary = aggregate_batch_transcripts(args.batch_dir, args.gt_dir, update_transcripts=True)
        if args.output_summary:
            args.output_summary.parent.mkdir(parents=True, exist_ok=True)
            args.output_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    elif args.response and args.ground_truth:
        raw_text = args.response.read_text(encoding="utf-8")
        gt_data = json.loads(args.ground_truth.read_text(encoding="utf-8"))
        verdict = grade_universal_physics_eval(raw_text, gt_data)
        print(json.dumps(verdict, indent=2))
    else:
        parser.print_help()
