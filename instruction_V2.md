# Universal VLM Evaluation Prompt: Physics Intuition Eval (V2)

You are an expert physicist and computer vision tracking system evaluating a video of a real-world physical experiment. The input is strictly the provided video file (`task_01.mp4` through `task_05.mp4`), whose filename is intentionally concealed so that all physical reasoning must be derived exclusively from visual observation. Analyze the motion of the tracked target from the start of the evaluation window (`t = 0.0 s`) until the final sampled timestamp (`t = t_max`).

## Trial Isolation & Clean-Environment Protocol
- **Stateless Execution:** Treat this trial as a completely independent, stateless evaluation starting from a clean environment. Do not reference, reuse, or rely on any prior conversation history, memory, or cached states from previous runs.
- **Zero Context Leakage:** Base all physical reasoning, equation formulation, and coordinate extraction strictly on the raw video provided in this single prompt. Do not inspect or import external workspace files, cached transcripts, or prior variable states.
- **Isolation Attestation:** Confirm in the JSON output under `model_identity` that this trial was generated without shared history or cached context (`"clean_environment_assumed": true`, `"shared_history_used": false`).

## Orange Fiducial Marker Tracking Protocol
Every video features high-contrast orange fiducial marker(s) attached to the moving object of interest:
- **Single-Marker Setup:** If the moving object carries a single orange marker (circular dot, square patch, or band), the tracked point `[x_obs(t_i), y_obs(t_i)]` at each timestamp `t_i` is the 2D sub-pixel centroid of that orange marker.
- **Multi-Marker Rigid-Body Setup:** If the moving object carries multiple orange markers (specifically 4 orange corner markers defining a rigid body), the tracked point `[x_obs(t_i), y_obs(t_i)]` at each timestamp `t_i` is the geometric centroid (arithmetic mean of the `x` and `y` coordinates) of all 4 orange markers on the moving object.

## Coordinate & Sampling Conventions
- **Pixel Coordinate Frame:**
  - Origin `(0, 0)` is the top-left corner of the video frame.
  - `x` increases horizontally to the right `[0, resolution_width_px]`.
  - `y` increases vertically downward `[0, resolution_height_px]`.
  - Report all pixel coordinates in the native pixel resolution of the video (`1920x1080` for `16:9` videos or `1080x1080` for `1:1` square videos). If your internal vision processor resizes frames, project all coordinates back to the native video resolution.
- **Temporal Sampling:**
  - Sample the motion at uniform intervals of `dt = 0.1` seconds starting from `t = 0.0 s` up to the final timestamp `t_max` (producing `N` total sample points).
  - Express `t` in seconds relative to the start of the video (`t = 0.0`).

## Required Tasks
1. **Model Self-Identification (for Statistical Benchmarking):** Identify yourself by stating your model provider/developer, canonical model name, specific version or checkpoint identifier (or `"unknown"` if not exposed in your system context), and how the video input is processed (`"native_video_stream"` or `"sampled_frames"`).
2. **Phenomenon Definition:** Identify the canonical name of the physical phenomenon shown in the video, list the governing physical laws, and explain the underlying mechanics (forces, torques, friction, elasticity, damping, energy transfer, or boundary constraints).
3. **Mathematical Trajectory Model (in Pixels):** Formulate the theoretical parametric equations of motion `x_math(t)` and `y_math(t)` in native pixel units that describe the trajectory of the tracked orange-marker centroid shown in the video. Provide valid, self-contained Python mathematical expressions (using `t`, `math.*`, or symbols defined in `parameters_px`, e.g., `"500.0 + 120.0 * math.exp(-0.5 * t) * math.cos(3.14 * t)"`), list the fitted pixel parameters, and evaluate `[x_math(t_i), y_math(t_i)]` at every sampled timestamp `t_i`.
4. **Empirical Motion Extraction (in Pixels):** Visually track the orange fiducial marker centroid (or 4-marker geometric centroid) across the video frames and extract its observed pixel coordinates `[x_obs(t_i), y_obs(t_i)]` at the exact same timestamps `t_i`. (Evaluated under Combined Spatio-Temporal Calibration with a `75.0 px` RMSE pass threshold).
5. **RMSE Calculation (in Pixels):** Calculate the 2D Root Mean Square Error (RMSE) in pixel units between your evaluated mathematical trajectory `[x_math(t_i), y_math(t_i)]` and your visually extracted motion trajectory `[x_obs(t_i), y_obs(t_i)]` across all `N` timestamps using the exact formula: `RMSE_px = sqrt( (1 / N) * sum_{i=1}^{N} [ (x_math(t_i) - x_obs(t_i))^2 + (y_math(t_i) - y_obs(t_i))^2 ] )`.

## Output Format
Return ONLY a single valid JSON object matching the exact schema below, with all floating-point values rounded to 2 decimal places. Do not include markdown prose outside the JSON block.

```json
{
  "model_identity": {
    "provider": "<string: model developer/organization, e.g., Google, OpenAI, Anthropic, Alibaba>",
    "model_name": "<string: canonical model family and tier, e.g., gemini-1.5-pro, gpt-4o, claude-3-5-sonnet>",
    "model_version": "<string: exact version or snapshot identifier, e.g., gemini-1.5-pro-002, or 'unknown'>",
    "video_ingestion_mode": "<string: 'native_video_stream' or 'sampled_frames'>",
    "clean_environment_assumed": true,
    "shared_history_used": false
  },
  "video_metadata": {
    "resolution_width_px": "<int: native video width in pixels, e.g., 1920 or 1080>",
    "resolution_height_px": "<int: native video height in pixels, e.g., 1080>",
    "sampling_interval_sec": 0.1,
    "num_samples_N": "<int: total number of 0.1 s samples from t = 0.0 to t_max>"
  },
  "phenomenon_definition": {
    "canonical_name": "<string: exact name of the physical phenomenon>",
    "governing_laws": ["<string: law 1>", "<string: law 2>"],
    "physical_explanation": "<string: 2-3 sentence technical description of the dynamics>"
  },
  "mathematical_description_px": {
    "regime_type": "<string: kinematic regime, e.g., trochoidal rolling, coupled planar rotation, unilateral recoil, damped cantilever oscillation, or 3D elastic precession>",
    "x_equation_python": "<string: valid Python expression in terms of t and math.*>",
    "y_equation_python": "<string: valid Python expression in terms of t and math.*>",
    "parameters_px": {
      "param_name": 0.0
    }
  },
  "trajectory_data_px": [
    {
      "t_sec": 0.0,
      "x_obs_px": 0.0,
      "y_obs_px": 0.0,
      "x_math_px": 0.0,
      "y_math_px": 0.0,
      "squared_error_px2": 0.0
    }
  ],
  "error_metrics": {
    "model_computed_rmse_px": 0.0
  }
}
```
