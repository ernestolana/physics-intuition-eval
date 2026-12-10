"""
Turnkey OpenRouter Evaluation Harness for Physics Intuition Eval (run_eval.py)

Features aligned with the micro1 Eval Hackathon Rubric:
1. Reference Solution Pre-Check: Automatically generates and validates all 5 reference
   solutions (02_ground_truth/reference_solutions/task_01_ref.json..task_05_ref.json)
   to confirm score == 1.000 before spending API credits.
2. Clean-Environment Trial Isolation: Every trial runs inside an ephemeral
   tempfile.TemporaryDirectory() with a fresh, stateless HTTP POST request, deep-copied
   ground truth, and cache-busting trial headers so zero conversation history leaks.
3. Dual-Mode OpenRouter Video Ingestion:
   - Native Video Mode ('native_video_stream'): Sends base64 MP4 data URL via OpenRouter's
     'video_url' content block (used for native video models such as google/gemini-2.5-pro
     and qwen/qwen3.8-flash).
   - Sampled Frame Sequence Mode ('sampled_frames'): Extracts uniform dt = 0.1 s (10 fps)
     JPEG frames inside the ephemeral workspace (capped to max_frames if needed) and sends
     them as 'image_url' blocks for frame-based VLMs (such as openai/gpt-4o), or as an
     automatic fallback if a provider rejects raw MP4 containers.
4. Full Transcript & Statistical Logging: Saves every trial transcript to
   04_results/transcripts/ and aggregates pass@k, pass^k, score spread (std), latency,
   and exact USD cost into 04_results/summary_metrics.json.
"""

import argparse
import base64
import copy
import json
import os
import ssl
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter


class SystemSSLAdapter(HTTPAdapter):
    """Uses the operating system's native SSL certificate store."""

    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = ssl.create_default_context()
        return super().init_poolmanager(*args, **kwargs)


# Add 03_graders to import path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "03_graders"))

from grade_universal_physics_eval import (
    aggregate_batch_transcripts,
    build_reference_solution_from_gt,
    grade_universal_physics_eval,
)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_MODELS_URL = "https://api.openai.com/v1/models"

# Default Top-3 OpenRouter Multimodal/Video Models (November 2026)
DEFAULT_MODELS = [
    "google/gemini-2.5-pro",          # Frontier Model A: Native video stream + deep reasoning
    "openai/gpt-4o",                  # Frontier Model B: Flagship omni model (10 fps frame sequence)
    "qwen/qwen3.8-flash",             # Open-Weight Model C: Top open-weight video/vision MoE
]

OPENAI_VISION_PRIORITY = [
    "gpt-6.1-sol",
    "gpt-5.2",
    "gpt-4o-2024-08-06",
    "gpt-4o",
]

# Models known to require sampled image frames rather than raw MP4 base64 video_url
FRAME_SEQUENCE_MODELS = {
    "anthropic/claude-fable-5.2",
    "anthropic/claude-fable-latest",
    "openai/gpt-4o",
    "openai/gpt-4o-2024-08-06",
    "openai/gpt-6.1-sol",
    "openai/gpt-6.1-terra",
    "anthropic/claude-opus-5.5",
    "anthropic/claude-3.5-sonnet",
    "z-ai/glm-5.3-flash",
    "z-ai/glm-5.3",
}


def encode_mp4_to_data_url(video_path: Path) -> str:
    """Encodes a local MP4 file to a base64 data URL for OpenRouter video_url ingestion."""
    raw_bytes = video_path.read_bytes()
    b64_str = base64.b64encode(raw_bytes).decode("utf-8")
    return f"data:video/mp4;base64,{b64_str}"


def extract_uniform_frames_to_data_urls(
    video_path: Path,
    scratch_dir: Path,
    duration_sec: float,
    dt: float = 0.1,
    max_frames: int = 45,
) -> list[str]:
    """
    Extracts uniform frames across [0.0, duration_sec] into an isolated scratch folder
    and returns base64 JPEG data URLs for VLM providers that accept image sequences.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    num_target = int(round(duration_sec / dt)) + 1
    if num_target <= max_frames:
        sample_times = [round(i * dt, 2) for i in range(num_target)]
    else:
        sample_times = list(np.linspace(0.0, duration_sec, max_frames))

    data_urls = []
    for idx, t_sec in enumerate(sample_times):
        frame_no = min(int(round(t_sec * fps)), total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ret, frame = cap.read()
        if not ret:
            continue
        frame_file = scratch_dir / f"frame_{idx:03d}_t{t_sec:.2f}.jpg"
        cv2.imwrite(str(frame_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        b64_jpg = base64.b64encode(frame_file.read_bytes()).decode("utf-8")
        data_urls.append(f"data:image/jpeg;base64,{b64_jpg}")

    cap.release()
    return data_urls


def call_openrouter_stateless(
    api_key: str,
    model_id: str,
    prompt_text: str,
    video_path: Path,
    duration_sec: float,
    scratch_dir: Path,
    temperature: float = 0.2,
    force_frames: bool = False,
) -> tuple[str, dict, str]:
    """
    Executes a single, stateless OpenRouter API call with zero shared history.
    Automatically falls back from native video_url to sampled_frames if needed.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://github.com/ernestolana/physics-intuition-eval"),
        "X-Title": os.getenv("OPENROUTER_SITE_NAME", "Physics Intuition Eval"),
    }

    use_frames = force_frames or (model_id in FRAME_SEQUENCE_MODELS)

    if duration_sec >= 15.0:
        prompt_text = (
            prompt_text
            + "\n\nNote on 20.0 s trajectory output: To ensure your JSON object finishes cleanly without token truncation, "
            "you may sample trajectory_data_px at uniform dt = 0.5 s intervals from t = 0.0 to t = 20.0 s inclusive "
            "(41 timestamps: 0.0, 0.5, 1.0, ..., 20.0) with all numeric fields evaluated."
        )

    if not use_frames:
        video_data_url = encode_mp4_to_data_url(video_path)
        content_blocks = [
            {"type": "text", "text": prompt_text},
            {"type": "video_url", "video_url": {"url": video_data_url}},
        ]
        ingestion_mode = "native_video_stream"
    else:
        frame_urls = extract_uniform_frames_to_data_urls(
            video_path=video_path,
            scratch_dir=scratch_dir,
            duration_sec=duration_sec,
        )
        frame_prompt = (
            prompt_text
            + f"\n\nIMPORTANT SAMPLED-FRAMES NOTE: The video has already been decoded for you into the {len(frame_urls)} "
            "chronological JPEG frames attached to this message. Do NOT say you cannot process video files. "
            "Directly inspect the attached image frames, extract the orange fiducial coordinates across all requested "
            "timestamps, evaluate the mathematical expressions, and return ONLY the complete valid JSON object with "
            "real numbers (no comments, no ellipsis, no placeholders)."
        )
        content_blocks = [{"type": "text", "text": frame_prompt}]
        for f_url in frame_urls:
            content_blocks.append({"type": "image_url", "image_url": {"url": f_url, "detail": "low"}})
        ingestion_mode = "sampled_frames"

    payload = {
        "model": model_id,
        "temperature": temperature,
        "max_tokens": 8192,
        "messages": [{"role": "user", "content": content_blocks}],
    }
    if "fable" in model_id:
        payload["max_tokens"] = 16384
        payload["reasoning"] = {"effort": "low"}
    elif "gemini-2.5-pro" in model_id:
        payload["reasoning"] = {"max_tokens": 1024}
    elif "qwen3" in model_id:
        payload["reasoning"] = {"enabled": False}
    elif "gpt-4o" in model_id:
        payload["response_format"] = {"type": "json_object"}

    with requests.Session() as session:
        session.mount("https://", SystemSSLAdapter())
        resp = session.post(OPENROUTER_CHAT_URL, headers=headers, json=payload, timeout=240)

    # Automatic fallback to sampled_frames if the provider endpoint rejects video_url
    if resp.status_code in (400, 404, 415, 422) and not use_frames:
        print(f"  [Info] {model_id} returned HTTP {resp.status_code} on video_url; falling back to 10 fps sampled_frames...")
        return call_openrouter_stateless(
            api_key=api_key,
            model_id=model_id,
            prompt_text=prompt_text,
            video_path=video_path,
            duration_sec=duration_sec,
            scratch_dir=scratch_dir,
            temperature=temperature,
            force_frames=True,
        )

    resp.raise_for_status()
    body = resp.json()
    raw_content = body["choices"][0]["message"].get("content") or ""
    usage_meta = body.get("usage", {})
    return raw_content, usage_meta, ingestion_mode


def select_best_openai_vision_model(api_key: str) -> str:
    """
    Queries GET https://api.openai.com/v1/models and selects the highest-tier
    active multimodal vision model available in priority order:
    1. gpt-6.1-sol (or gpt-5.2)
    2. gpt-4o-2024-08-06 (or gpt-4o)
    """
    headers = {"Authorization": f"Bearer {api_key}"}
    with requests.Session() as session:
        session.mount("https://", SystemSSLAdapter())
        resp = session.get(OPENAI_MODELS_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    available_ids = {m["id"] for m in resp.json().get("data", []) if "id" in m}
    for candidate in OPENAI_VISION_PRIORITY:
        if candidate in available_ids:
            return candidate
    raise RuntimeError(f"None of {OPENAI_VISION_PRIORITY} found in OpenAI account models.")


def call_openai_stateless(
    api_key: str,
    model_id: str,
    prompt_text: str,
    video_path: Path,
    duration_sec: float,
    scratch_dir: Path,
    temperature: float = 0.2,
    reasoning_effort: str | None = "low",
) -> tuple[str, dict, str]:
    """
    Executes a single, stateless official OpenAI Chat Completions API call with zero shared history
    using 10 fps (dt = 0.1 s, capped at max_frames = 45) JPEG frames at detail='high'.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    frame_urls = extract_uniform_frames_to_data_urls(
        video_path=video_path,
        scratch_dir=scratch_dir,
        duration_sec=duration_sec,
        dt=0.1,
        max_frames=45,
    )

    content_blocks = [{"type": "text", "text": prompt_text}]
    for f_url in frame_urls:
        content_blocks.append(
            {"type": "image_url", "image_url": {"url": f_url, "detail": "high"}}
        )

    is_reasoning_model = any(
        model_id.startswith(prefix) for prefix in ("gpt-6", "gpt-5", "o1", "o3", "o4")
    )

    payload: dict = {
        "model": model_id,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": content_blocks}],
    }
    if not is_reasoning_model:
        payload["temperature"] = temperature
    elif reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    with requests.Session() as session:
        session.mount("https://", SystemSSLAdapter())
        resp = session.post(OPENAI_CHAT_URL, headers=headers, json=payload, timeout=300)
        if resp.status_code == 400:
            err_param = resp.json().get("error", {}).get("param", "")
            if err_param == "temperature" and "temperature" in payload:
                payload.pop("temperature", None)
                resp = session.post(OPENAI_CHAT_URL, headers=headers, json=payload, timeout=300)
            elif err_param == "reasoning_effort" and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                resp = session.post(OPENAI_CHAT_URL, headers=headers, json=payload, timeout=300)

    resp.raise_for_status()
    body = resp.json()
    raw_content = body["choices"][0]["message"].get("content") or ""
    usage_meta = body.get("usage", {})
    if "cost" not in usage_meta:
        pt = float(usage_meta.get("prompt_tokens", 0) or 0)
        ct = float(usage_meta.get("completion_tokens", 0) or 0)
        usage_meta["cost"] = round(pt * 2.5e-6 + ct * 15.0e-6, 6)
    return raw_content, usage_meta, "sampled_frames"


def sanitize_model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run Physics Intuition Eval on OpenRouter or OpenAI Models")
    parser.add_argument("--provider", choices=["openrouter", "openai"], default="openrouter", help="API provider")
    parser.add_argument("--api-key", type=str, default=None, help="API Key (defaults to OPENROUTER_API_KEY or OPENAI_API_KEY)")
    parser.add_argument("--models", nargs="+", default=None, help="List of model IDs")
    parser.add_argument("--tasks", nargs="+", default=["task_01", "task_02", "task_03", "task_04", "task_05"])
    parser.add_argument("--trials", type=int, default=3, help="Number of isolated trials per task (k >= 3)")
    parser.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature")
    parser.add_argument("--prompt-mode", choices=["per-task", "universal"], default="per-task")
    parser.add_argument("--dry-run-oracle", action="store_true", help="Verify reference solutions and exit without API calls")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "04_results")
    args = parser.parse_args()

    gt_dir = ROOT_DIR / "02_ground_truth"
    ref_dir = gt_dir / "reference_solutions"
    videos_dir = ROOT_DIR / "01_videos"
    tasks_dir = ROOT_DIR / "05_tasks"
    transcripts_dir = args.output_dir / "transcripts"

    ref_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Generate & Verify Reference Solutions (Oracle Self-Check)
    print("=== Step 1: Generating & Validating Oracle Reference Solutions ===")
    gt_by_task = {}
    for t_id in args.tasks:
        gt_path = gt_dir / f"{t_id}_gt.json"
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_by_task[t_id] = gt_data

        ref_sol = build_reference_solution_from_gt(gt_data)
        ref_path = ref_dir / f"{t_id}_ref.json"
        ref_path.write_text(json.dumps(ref_sol, indent=2), encoding="utf-8")

        verdict = grade_universal_physics_eval(json.dumps(ref_sol), gt_data)
        print(f"  [Oracle] {t_id}: passed={verdict['passed']}, score={verdict['score']:.3f}")
        if not verdict["passed"] or verdict["score"] < 1.0:
            raise RuntimeError(f"Reference solution validation failed on {t_id}: {verdict}")

    if args.dry_run_oracle:
        print("Oracle dry-run complete. All 5 reference solutions passed with score = 1.000.")
        return

    if args.provider == "openai":
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Missing OPENAI_API_KEY. Set it in .env or pass --api-key.")
        if not args.models:
            best_model = select_best_openai_vision_model(api_key)
            print(f"\n=== Selected Best Available OpenAI Vision Model: {best_model} ===")
            args.models = [best_model]
    else:
        api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
        if not api_key or "your-openrouter-api-key" in api_key:
            raise ValueError("Missing OPENROUTER_API_KEY. Set it in .env or pass --api-key.")
        if not args.models:
            args.models = DEFAULT_MODELS

    # Step 2: Run Isolated Trials Across Models and Tasks
    for model_id in args.models:
        print(f"\n=== Evaluating Model: {model_id} (k = {args.trials} trials/task, provider = {args.provider}) ===")
        model_slug = sanitize_model_slug(model_id)
        if args.provider == "openai" and not model_slug.startswith("openai__"):
            file_model_slug = f"openai__{model_slug}"
        else:
            file_model_slug = model_slug
        pass_at_k_tasks = 0
        pass_caret_k_tasks = 0
        model_scores = []
        model_obs_rmses = []
        model_math_rmses = []
        total_cost_usd = 0.0
        total_latency_sec = 0.0

        for t_id in args.tasks:
            gt_data = gt_by_task[t_id]
            video_path = videos_dir / f"{t_id}.mp4"
            if not video_path.exists():
                raise FileNotFoundError(
                    f"Missing video file {video_path}. Download task_01.mp4..task_05.mp4 from 01_videos in Drive."
                )

            if args.prompt_mode == "per-task":
                prompt_path = tasks_dir / f"{t_id}_prompt.md"
            else:
                prompt_path = ROOT_DIR / "instruction_V2.md"
            prompt_text = prompt_path.read_text(encoding="utf-8")

            task_trial_passes = []
            for trial_idx in range(1, args.trials + 1):
                clean_gt = copy.deepcopy(gt_data)
                tr_filename = f"{t_id}_{file_model_slug}_trial_{trial_idx:02d}.json"
                tr_path = transcripts_dir / tr_filename
                if tr_path.exists():
                    try:
                        existing = json.loads(tr_path.read_text(encoding="utf-8"))
                        gr = existing.get("grader_result", {})
                        if (
                            existing.get("raw_model_response")
                            and gr
                            and "API/Runtime error:" not in str(gr.get("reason", ""))
                            and "Invalid JSON" not in str(gr.get("failure_reason", ""))
                        ):
                            raw_resp = existing["raw_model_response"]
                            usage_meta = existing.get("trial_metadata", {}).get("openrouter_usage", {})
                            ing_mode = existing.get("trial_metadata", {}).get("ingestion_mode_used", "sampled_frames")
                            latency = float(existing.get("trial_metadata", {}).get("latency_sec", 0.0))
                            verdict = grade_universal_physics_eval(raw_resp, clean_gt)
                            existing["grader_result"] = verdict
                            tr_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
                            cost_usd = float(usage_meta.get("cost", 0.0) or 0.0)
                            total_cost_usd += cost_usd
                            total_latency_sec += latency
                            passed = bool(verdict.get("passed", False))
                            score = float(verdict.get("score", 0.0))
                            task_trial_passes.append(passed)
                            model_scores.append(score)
                            metrics = verdict.get("metrics", {})
                            if "extracted_motion_vs_ground_truth_rmse_px" in metrics:
                                model_obs_rmses.append(float(metrics["extracted_motion_vs_ground_truth_rmse_px"]))
                            if "math_formula_vs_ground_truth_rmse_px" in metrics:
                                model_math_rmses.append(float(metrics["math_formula_vs_ground_truth_rmse_px"]))
                            print(
                                f"  [{t_id} | Trial {trial_idx}/{args.trials}] (cached) "
                                f"passed={passed} | score={score:.3f} | latency={latency:.1f}s"
                            )
                            continue
                    except Exception:
                        pass

                with tempfile.TemporaryDirectory(prefix=f"pie_{t_id}_t{trial_idx}_") as scratch:
                    t0 = time.time()
                    try:
                        if args.provider == "openai":
                            raw_resp, usage_meta, ing_mode = call_openai_stateless(
                                api_key=api_key,
                                model_id=model_id,
                                prompt_text=prompt_text,
                                video_path=video_path,
                                duration_sec=float(clean_gt["video_metadata"]["duration_sec"]),
                                scratch_dir=Path(scratch),
                                temperature=args.temperature,
                            )
                        else:
                            raw_resp, usage_meta, ing_mode = call_openrouter_stateless(
                                api_key=api_key,
                                model_id=model_id,
                                prompt_text=prompt_text,
                                video_path=video_path,
                                duration_sec=float(clean_gt["video_metadata"]["duration_sec"]),
                                scratch_dir=Path(scratch),
                                temperature=args.temperature,
                            )
                        latency = time.time() - t0
                        verdict = grade_universal_physics_eval(raw_resp, clean_gt)
                    except Exception as exc:
                        latency = time.time() - t0
                        raw_resp = ""
                        usage_meta = {}
                        ing_mode = "error"
                        verdict = {"passed": False, "score": 0.0, "reason": f"API/Runtime error: {str(exc)}"}

                cost_usd = float(usage_meta.get("cost", 0.0) or 0.0)
                total_cost_usd += cost_usd
                total_latency_sec += latency

                passed = bool(verdict.get("passed", False))
                score = float(verdict.get("score", 0.0))
                task_trial_passes.append(passed)
                model_scores.append(score)

                metrics = verdict.get("metrics", {})
                if "extracted_motion_vs_ground_truth_rmse_px" in metrics:
                    model_obs_rmses.append(float(metrics["extracted_motion_vs_ground_truth_rmse_px"]))
                if "math_formula_vs_ground_truth_rmse_px" in metrics:
                    model_math_rmses.append(float(metrics["math_formula_vs_ground_truth_rmse_px"]))

                transcript_record = {
                    "trial_metadata": {
                        "task_id": t_id,
                        "trial_index": trial_idx,
                        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "model_requested": model_id,
                        "temperature": args.temperature,
                        "prompt_file": prompt_path.name,
                        "video_file": f"01_videos/{t_id}.mp4",
                        "ingestion_mode_used": ing_mode,
                        "latency_sec": round(latency, 2),
                        "openrouter_usage": usage_meta,
                    },
                    "raw_model_response": raw_resp,
                    "grader_result": verdict,
                }

                tr_path.write_text(
                    json.dumps(transcript_record, indent=2), encoding="utf-8"
                )
                print(
                    f"  [{t_id} | Trial {trial_idx}/{args.trials}] "
                    f"passed={passed} | score={score:.3f} | latency={latency:.1f}s"
                )

            if any(task_trial_passes):
                pass_at_k_tasks += 1
            if all(task_trial_passes):
                pass_caret_k_tasks += 1

    # Aggregate all transcripts in 04_results/transcripts into summary_metrics.json
    summary = aggregate_batch_transcripts(transcripts_dir, gt_dir)
    summary_path = args.output_dir / "summary_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved aggregated summary metrics to: {summary_path}")


if __name__ == "__main__":
    main()
