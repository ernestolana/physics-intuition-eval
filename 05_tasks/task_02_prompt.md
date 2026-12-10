# Task 02 Evaluation Prompt (`task_02.mp4`)

You are an expert physicist and computer vision tracking system evaluating a video of a real-world physical experiment (`task_02.mp4`).
The filename is intentionally concealed so that all physical reasoning must be derived exclusively from visual observation of the video.

## Trial Isolation & Clean-Environment Protocol
- **Stateless Execution:** Treat this trial as a completely independent, stateless evaluation starting from a clean environment. Do not reference, reuse, or rely on any prior conversation history, memory, or cached states from previous runs.
- **Zero Context Leakage:** Base all physical reasoning, equation formulation, and coordinate extraction strictly on the raw video provided in this single prompt.
- **Isolation Attestation:** Confirm in the JSON output under `model_identity` that this trial was generated without shared history or cached context (`"clean_environment_assumed": true`, `"shared_history_used": false`).

## Task-Specific Measurement & Fiducial Specification (Phenomenon-Blind)
- **Video Canvas Resolution:** `1080 x 1080` pixels (`1:1` square aspect ratio). Origin `(0, 0)` is the top-left corner of the frame (`x` increases right `[0, 1080]`, `y` increases downward `[0, 1080]`). If your internal vision encoder resizes frames, scale all coordinates back to `1080 x 1080`.
- **Tracked Fiducial Target (4-Marker Rigid Body):** The moving object carries 4 high-contrast orange corner fiducial markers. At each timestamp `t_i`, the tracked target coordinate `(x_obs_px, y_obs_px)` is the geometric centroid (arithmetic mean of the `x` and `y` pixel coordinates) of all 4 orange corner markers. Do not track a single corner in isolation.
- **Evaluation Time Window & Sampling:** Sample uniformly at `dt = 0.1 s` intervals from `t = 0.0 s` to `t = 2.5 s` inclusive (`N = 26` total timestamps: `0.0, 0.1, 0.2, ..., 2.5 s`).

## Required Tasks
1. **Model Self-Identification:** Report your provider, canonical model name, model version, video ingestion mode, and trial isolation attestation.
2. **Phenomenon Definition:** Identify the canonical name of the physical phenomenon shown in `task_02.mp4`, list the governing physical laws, and explain the underlying mechanics.
3. **Mathematical Trajectory Model (in Pixels):** Formulate the theoretical parametric equations `x_math(t)` and `y_math(t)` in `1080 x 1080` pixel units describing the trajectory of the 4-marker geometric centroid over `t in [0.0, 2.5] s`. Provide valid Python expressions using `t`, `math.*`, or symbols defined in `parameters_px`, list the fitted parameters, and evaluate `[x_math(t_i), y_math(t_i)]` at all 26 timestamps.
4. **Empirical Motion Extraction (in Pixels):** Visually track the 4 orange corner markers across the video frames and extract their arithmetic mean centroid `[x_obs(t_i), y_obs(t_i)]` at all 26 timestamps. (Evaluated under Combined Spatio-Temporal Calibration with a `75.0 px` RMSE pass threshold).
5. **RMSE Calculation (in Pixels):** Compute the 2D Root Mean Square Error (RMSE) in pixels between `[x_math(t_i), y_math(t_i)]` and `[x_obs(t_i), y_obs(t_i)]` across `N = 26` samples:

$$\text{RMSE}_{\text{px}} = \sqrt{\frac{1}{26} \sum_{i=1}^{26} \left[ (x_{\text{math}}(t_i) - x_{\text{obs}}(t_i))^2 + (y_{\text{math}}(t_i) - y_{\text{obs}}(t_i))^2 \right]}$$

## Output Format
Return ONLY a single valid JSON object matching the exact schema below, with all floating-point values rounded to 2 decimal places:

```json
{
  "model_identity": {
    "provider": "<string>",
    "model_name": "<string>",
    "model_version": "<string>",
    "video_ingestion_mode": "<string: 'native_video_stream' or 'sampled_frames'>",
    "clean_environment_assumed": true,
    "shared_history_used": false
  },
  "video_metadata": {
    "resolution_width_px": 1080,
    "resolution_height_px": 1080,
    "sampling_interval_sec": 0.1,
    "num_samples_N": 26
  },
  "phenomenon_definition": {
    "canonical_name": "<string>",
    "governing_laws": ["<string>", "<string>"],
    "physical_explanation": "<string>"
  },
  "mathematical_description_px": {
    "regime_type": "<string>",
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
