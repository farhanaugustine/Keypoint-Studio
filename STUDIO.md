# Keypoint Studio workflows and measurements

## Projects, results and labels

A project can contain several classes and several animals of the same class. **Max instances per image** applies across all classes. Each detection keeps its own class ID, crop and landmarks. The ordered landmark schema is shared by all classes. Use your prompt to describe class-specific landmarks and mark unavailable ones as missing.

Project JSON records the dataset location, optional single-image filename, class IDs, ordered landmark names and default instructions. The folder importer reads supported images in that folder. An existing version 1 project can enable recursive discovery with `recursive: true`. Image paths are relative to the config when the filesystem permits it. Source image bytes stay untouched.

Both slots can run against the same project and image. The app captures the max-instance setting, instruction text, selected model and frame order at the start. It sends a full-image detection request and one landmark request per detected instance. Generic and Qwen use an overview and a crop for landmarks. WeVisOne uses one cropped image and enlarges small target crops to 512 pixels on their long side with bicubic resampling. WeVisOne includes the complete editor text as context. If the editor text starts with `point to:`, it is sent directly as the landmark prompt and detection uses the project classes. [WeVisOne task templates](https://github.com/Tencent/WeVisOne-VL/blob/main/wevisone_vl/prompts.py)

Managed llama.cpp servers that support `--fit-ctx` use an 8,192-token minimum for automatic fitting with the Qwen and generic adapters. The larger context leaves room for the overview, crop, instructions and landmark response. The run records the launch command used for each managed model.

Model coordinates start at the upper left of the landmark input. X increases to the right and Y increases down. Studio scales each normalized point by the source crop's width and height, then adds the crop's source offset. The canvas draws on that same source coordinate grid. **Raw output** shows the exact prompt, source crop and input size for each request.

A preview is separate from the editable draft. Studio reports whether the preview found landmarks, found no subject, or failed. **Raw output** shows the model response and any error for the selected slot. Studio fits the image if the current zoom would hide a new landmark. **Use result** copies source-space geometry into the editor. **Undo revision** can restore the previous draft after applying a result. Saving writes the current editable frame to the project's label folder and retains the editor's checks and backups.

Delegation runs from the selected frame through the end of the project in order. Predictions arrive independently of the displayed frame or edits. A run ends when it completes, hits an error, or you stop it. Stop discards the pending frame's response when the current HTTP request returns. Completed predictions and measurements remain available. One prediction queue runs at a time.

## Run files

Use **Open run folder** after starting a preview or batch. A desktop session holds one or more prediction runs under `qwarf-annotation/runs/<session>/predictions/<run>/` beside the project config. The directory name retains compatibility with earlier editor outputs.

| File | Contents |
| --- | --- |
| `run-config.json` | Studio release and Python package versions, project config hash, requested model alias, endpoint, adapter, thinking options, schema enforcement, output allowance, frame order, prompt and max instances. When Studio loaded the model, records launch arguments and local asset paths, sizes and timestamps. |
| `predictions.jsonl` | Per-frame status, source SHA-256 and dimensions, source-pixel boxes and ordered landmarks, and GPU samples. Result files are flushed as frames complete. |
| `metrics.csv` | A row per attempted frame. Failed and interrupted attempts have explicit status and error fields. |
| `trace/events.jsonl` | Per-request prompts, raw model outputs, usage, server timings where present, input-view hashes and source coordinate mappings. |
| `trace/project-snapshot.json` | Project config with any legacy inline API key removed. |
| `run-result.json` | End state and completed-frame count. |

The release stores external server identity as reported by the endpoint and through the configured alias. Record the exact checkpoint revision, quantization and server flags separately for an external runtime. Managed asset size and timestamp identify the local installation and are cheaper than hashing every model shard. Use model manifests or strong file hashes when exact weight identity matters.

## Metric definitions

| Metric | Interpretation |
| --- | --- |
| `wall_seconds` | Time from starting a frame to collecting its final result. Includes image IO, preprocessing, HTTP requests and parsing. Excludes initial server loading. |
| `request_seconds` | Sum of client-visible durations for requests that returned a completion payload. |
| `prompt_tokens`, `completion_tokens`, `total_tokens` | Totals across completed requests, using server-reported counts. Missing usage stays blank. |
| `completion_tokens_per_request_second` | Completion tokens divided by summed request duration. Includes overhead and prompt processing. |
| `server_generation_tokens_per_second` | Tokens divided by server-reported generation time across requests. The timing-method column identifies the backend convention. The bundled Transformers bridge measures `generate()`, including prefill. |
| `gpu_used_total_peak_mib` | Largest sampled sum of used MiB across visible NVIDIA GPUs during the frame. Includes memory held by the desktop, other models and other processes. `predictions.jsonl` includes individual device samples, GPU names, driver versions and the latest available pre-frame sample. |
| `gpu_device_used_peak_mib`, `gpu_capacity_total_mib`, `gpu_samples` | Largest sampled use on any one device, combined physical capacity and count of samples collected during the frame. Sampling uses `nvidia-smi` approximately once per second. Without a usable in-frame sample, peaks are blank. |

For paired tests, use the same image hashes, prompt, maximum instances and runtime configuration except for the factor under study. Report warm-up and cold-start results separately. If you need an isolated VRAM measurement, unload the other model, close GPU-heavy apps and record the baseline and sample count. Token rates from different tokenizers or generation-timing methods require those differences to be reported. Exported predictions are the model's unedited outputs. Keep human-reviewed labels separately when scoring accuracy.

Use `python -m pytest tests -k "not interactive_hover_and_drag"` for the main suite. Run `python -m pytest tests/test_workspace.py -k interactive_hover_and_drag` separately on Windows to isolate Tk interpreter state.
