"""
Automated Grader Reliability & Integrity Test Suite for Physics Intuition Eval.

Aligns with the micro1 Eval Hackathon Grader Reliability Rubric (20 pts):
1. Every task (task_01 through task_05) has a verified Reference Solution that passes with score = 1.0.
2. Valid mathematical syntax variations (e.g., bare cos/sin/exp vs. math.cos, and parameter symbol injection) pass without false fails.
3. Deliberately wrong, corrupted, or adversarial gaming outputs deterministically fail (zero false passes):
   - Wrong phenomenon classification
   - Keyword-stuffing gaming attack across tasks
   - Decoupled/fabricated x_math_px array that disagrees with x_equation_python
   - Miscalculated internal RMSE (model_computed_rmse_px error > 0.5 px)
   - Spatial trajectory shift exceeding the 75.0 px ground-truth threshold (after bounded datum calibration)
   - Constant stationary coordinate gaming (where x_obs == x_math == 500.0 yields 0.0 internal RMSE)
   - Unattested trial isolation (clean_environment_assumed=False or shared_history_used=True)
   - Truncated time window not spanning [0.0, t_max]
"""

import copy
import json
from pathlib import Path
import pytest

from grade_universal_physics_eval import (
    build_reference_solution_from_gt,
    grade_universal_physics_eval,
)

GT_DIR = Path(__file__).resolve().parent.parent / "02_ground_truth"
TASK_IDS = ["task_01", "task_02", "task_03", "task_04", "task_05"]


def load_ground_truth(task_id: str) -> dict:
    gt_path = GT_DIR / f"{task_id}_gt.json"
    return json.loads(gt_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_reference_solutions_pass_with_perfect_score(task_id: str):
    """Confirms every task's reference solution passes all 5 checks with score == 1.0."""
    gt = load_ground_truth(task_id)
    ref_sol = build_reference_solution_from_gt(gt)
    verdict = grade_universal_physics_eval(json.dumps(ref_sol), gt)

    assert verdict["passed"] is True, f"Reference solution failed for {task_id}: {verdict}"
    assert verdict["score"] == 1.0, f"Expected score 1.0 for {task_id}, got {verdict['score']}"
    assert verdict["metrics"]["trial_isolation_attested"] is True
    assert verdict["metrics"]["phenomenon_matched"] is True
    assert verdict["metrics"]["equation_eval_consistency_rmse_px"] <= 2.0


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_bare_math_functions_do_not_false_fail(task_id: str):
    """Confirms equations written with bare sin/cos/exp (without 'math.' prefix) pass cleanly."""
    gt = load_ground_truth(task_id)
    ref_sol = build_reference_solution_from_gt(gt)
    ref_sol["mathematical_description_px"]["x_equation_python"] = (
        ref_sol["mathematical_description_px"]["x_equation_python"].replace("math.", "")
    )
    ref_sol["mathematical_description_px"]["y_equation_python"] = (
        ref_sol["mathematical_description_px"]["y_equation_python"].replace("math.", "")
    )
    verdict = grade_universal_physics_eval(json.dumps(ref_sol), gt)
    assert verdict["passed"] is True
    assert verdict["score"] == 1.0


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_wrong_phenomenon_rejected(task_id: str):
    """Confirms misclassified physical phenomena fail deterministically."""
    gt = load_ground_truth(task_id)
    bad = build_reference_solution_from_gt(gt)
    bad["phenomenon_definition"]["canonical_name"] = "Optical Diffraction Grating Interference"
    bad["phenomenon_definition"]["physical_explanation"] = "Wavefront diffraction through a slit."
    bad["mathematical_description_px"]["regime_type"] = "wave_optics"

    verdict = grade_universal_physics_eval(json.dumps(bad), gt)
    assert verdict["passed"] is False
    assert verdict["metrics"]["phenomenon_matched"] is False


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_keyword_stuffing_gaming_rejected(task_id: str):
    """Confirms listing every task phenomenon to game substring matching is blocked."""
    gt = load_ground_truth(task_id)
    gamed = build_reference_solution_from_gt(gt)
    gamed["phenomenon_definition"]["canonical_name"] = (
        "trochoid cycloid cylinder planar pushing non-prehensile limit surface "
        "unilateral recoil snap-back cantilever silicone elastica autoparametric 3d pendulum"
    )

    verdict = grade_universal_physics_eval(json.dumps(gamed), gt)
    assert verdict["passed"] is False
    assert verdict["metrics"]["phenomenon_matched"] is False


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_decoupled_equation_vs_numbers_rejected(task_id: str):
    """Confirms fabricating x_math_px numbers that disagree with x_equation_python fails."""
    gt = load_ground_truth(task_id)
    bad = build_reference_solution_from_gt(gt)
    bad["mathematical_description_px"]["x_equation_python"] = "10.0 + 0.0 * t"

    verdict = grade_universal_physics_eval(json.dumps(bad), gt)
    assert verdict["passed"] is False
    assert verdict["metrics"]["equation_eval_consistency_rmse_px"] > 2.0


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_bad_internal_rmse_arithmetic_rejected(task_id: str):
    """Confirms inaccurate self-reported model_computed_rmse_px (>0.5 px error) fails."""
    gt = load_ground_truth(task_id)
    bad = build_reference_solution_from_gt(gt)
    bad["error_metrics"]["model_computed_rmse_px"] += 15.0

    verdict = grade_universal_physics_eval(json.dumps(bad), gt)
    assert verdict["passed"] is False


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_stationary_coordinate_gaming_rejected(task_id: str):
    """Confirms hallucinating a stationary point (500, 500) with 0.0 internal RMSE fails against ground truth."""
    gt = load_ground_truth(task_id)
    gamed = build_reference_solution_from_gt(gt)
    gamed["mathematical_description_px"]["x_equation_python"] = "500.0 + 0.0 * t"
    gamed["mathematical_description_px"]["y_equation_python"] = "500.0 + 0.0 * t"
    for row in gamed["trajectory_data_px"]:
        row["x_obs_px"] = 500.0
        row["y_obs_px"] = 500.0
        row["x_math_px"] = 500.0
        row["y_math_px"] = 500.0
        row["squared_error_px2"] = 0.0
    gamed["error_metrics"]["model_computed_rmse_px"] = 0.0

    verdict = grade_universal_physics_eval(json.dumps(gamed), gt)
    assert verdict["passed"] is False
    assert verdict["metrics"]["extracted_motion_vs_ground_truth_rmse_px"] > 75.0


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_unattested_trial_isolation_rejected(task_id: str):
    """Confirms responses that fail to attest to a clean stateless environment fail."""
    gt = load_ground_truth(task_id)
    bad = copy.deepcopy(build_reference_solution_from_gt(gt))
    bad["model_identity"]["shared_history_used"] = True

    verdict = grade_universal_physics_eval(json.dumps(bad), gt)
    assert verdict["passed"] is False
    assert verdict["metrics"]["trial_isolation_attested"] is False
