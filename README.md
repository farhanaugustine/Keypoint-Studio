# Keypoint Studio (`1.0.0rp`)

[![Release](https://img.shields.io/badge/release-1.0.0rp%20(Research%20Preview)-2563eb)](#)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)](#quickstart--runtime-setup)
[![Backends](https://img.shields.io/badge/local%20VLMs-llama.cpp%20%7C%20Transformers-10b981)](#model--adapter-compatibility)
[![License: MIT](https://img.shields.io/badge/license-MIT%20(code)-6366f1)](LICENSE)

**Keypoint Studio** is a domain-agnostic desktop application for running, comparing, and interactively correcting zero-shot keypoint predictions from **two local vision-language models (VLMs)** on the exact same images—with deterministic source-space unprojection, immutable run provenance, and YOLO pose label export.

> [!IMPORTANT]
> **Source code only — bring your own local runtimes and models.**
> This repository hosts the Keypoint Studio desktop application code. It does **not** bundle model weights, `llama.cpp`, or GPU PyTorch (`CUDA`/`ROCm`). Running `pip install .` installs only the lightweight GUI dependencies (`Pillow`, `huggingface-hub`); once the app launches, install `llama.cpp` and/or `Transformers` (+ GPU PyTorch) directly inside **Models & downloads → Install runtime**, or connect to an existing local server.

[Showcase](#multi-species-ab-showcase-deer--dog) · [Key Features](#key-features) · [How It Works](#how-it-works) · [Quickstart & Runtime Setup](#quickstart--runtime-setup) · [Usage Walkthrough](#usage-walkthrough) · [Model Compatibility](#model--adapter-compatibility) · [Reproducible Runs](#reproducible-runs--output-layout) · [Testing](#development--testing) · [Troubleshooting](#troubleshooting)

---

## Multi-Species A/B Showcase (`deer` + `dog`)

Keypoint Studio is **scene- and species-agnostic**: define any custom classes and ordered landmarks, then run **Model A** and **Model B** on the exact same frame (`1920×1080` outdoor photo, **2 classes**: `deer`, `dog`; **5 requested landmarks**: `Nose`, `Eye`, `Ear`, `Back`, `Tail_Base` = 10 targets, single local RTX 4080 SUPER 16 GB):

| Slot | Model & Local Backend | Wall Time (this single frame) | Landmarks Placed | Peak Device GPU |
| --- | --- | --- | --- | --- |
| **Model A** | `Qwen3.8-27B` Q4_K_M (`llama.cpp`, JSON) | `71.14 s` (`7.3 tok/s`) | `10 / 10` (`deer` + `dog`) | `15,654 MiB` |
| **Model B** | `WeVisOne-VL-4B` BF16 (`Transformers`, native `<point>`) | `5.16 s` (`24.9 tok/s`, **13.8× faster here**) | `10 / 10` (`deer` + `dog`) | `11,367 MiB` |

Zooming into each subject (`Focus instance`) shows the real zero-shot trade-off up close: distinct head/tail anchors (`Nose`, `Ear`, deer `Eye`, and dog `Tail_Base`) land close on both models, while broader or ambiguous landmarks (`Back`, deer `Tail_Base` on Model B, and dog `Eye`) visibly drift—demonstrating why zoomed A/B inspection and drag-to-correct review are built into the studio.

### Zoomed Subject #1 — `deer` (`3.0×` focus)

| Model A — `Qwen3.8-27B` (`llama.cpp` JSON) | Model B — `WeVisOne-VL-4B` (`Transformers` native `<point>`) |
| --- | --- |
| ![Zoomed deer Model A Qwen3.8-27B](docs/assets/showcase_deer_model_a_qwen.png) | ![Zoomed deer Model B WeVisOne-VL-4B](docs/assets/showcase_deer_model_b_wevisone.png) |

### Zoomed Subject #2 — `dog` (`3.6×` focus)

| Model A — `Qwen3.8-27B` (`llama.cpp` JSON) | Model B — `WeVisOne-VL-4B` (`Transformers` native `<point>`) |
| --- | --- |
| ![Zoomed dog Model A Qwen3.8-27B](docs/assets/showcase_dog_model_a_qwen.png) | ![Zoomed dog Model B WeVisOne-VL-4B](docs/assets/showcase_dog_model_b_wevisone.png) |

<details>
<summary>Full unzoomed frame overview (both subjects in context)</summary>

**Model A — Qwen3.8-27B:**
![Keypoint Studio Model A Qwen3.8-27B full frame overview](docs/assets/showcase_quadruped_model_a_qwen.png)

**Model B — WeVisOne-VL-4B:**
![Keypoint Studio Model B WeVisOne-VL-4B full frame overview](docs/assets/showcase_quadruped_model_b_wevisone.png)

</details>

*Showcase photo credit: example quadruped frame sourced from the **SuperAnimal-Quadruped-80K** dataset — Ye, S. et al. (2024), "SuperAnimal pretrained pose estimation models for behavioral analysis," Nature Communications 15, 5165 ([doi:10.1038/s41467-024-48792-2](https://doi.org/10.1038/s41467-024-48792-2)). The image remains subject to its original dataset license and is not covered by this repository's MIT code license.*

---

## Key Features

- **Side-by-side two-slot A/B testing:** Load or connect two local models (**Model A** and **Model B**), run both on the exact same frame and prompt, toggle overlays live on zoomed subjects (`Focus instance`), and inspect exact raw model responses (**Raw output**).
- **Scene- & species-agnostic schemas:** Configure arbitrary classes, ordered landmark lists, max instance counts, and reusable anatomical instructions from the UI or starter JSON configs (`examples/`).
- **Two-stage deterministic source-space harness:** Stage 1 locates subjects on the full frame (rejecting duplicate boxes `> 0.85` IoU); Stage 2 builds a 10%-padded `LOCAL` crop paired with the `GLOBAL` orientation frame and mathematically unprojects normalized `0..1000` coordinates back into exact source pixels without label guessing or silent clamping.
- **Interactive review & YOLO pose export:** Adopt a prediction (**Use result**), drag keypoints or bounding-box corners directly on the canvas with auto-save and undo, or annotate completely manually (**Manual** mode) and export standard YOLO pose `.txt` labels.
- **Background delegation & immutable provenance:** Queue remaining frames in an isolated background worker while you review earlier frames. Raw predictions, prompts, SHA-256 image hashes, launch arguments, and 1 s `nvidia-smi` GPU telemetry are saved separately from operator edits.

---

## How It Works

```mermaid
flowchart LR
    A["Source Image(s)"] --> B["Stage 1: Full-Frame Detection<br/>(0..1000 boxes, >0.85 IoU NMS)"]
    B --> C["Stage 2: 10%-Padded LOCAL Crop<br/>+ GLOBAL Orientation View"]
    C --> D1["Model A Slot<br/>(llama.cpp GGUF / OpenAI Server)"]
    C --> D2["Model B Slot<br/>(Transformers Safetensors / Server)"]
    D1 --> E["Strict Parser & Deterministic<br/>Source-Space Unprojection"]
    D2 --> E
    E --> F["Immutable Provenance<br/>(predictions.jsonl, metrics.csv, traces)"]
    E --> G["Interactive Canvas Review<br/>(A/B Toggle, Zoom, Drag-Fix, YOLO Export)"]
```

---

## Quickstart & Runtime Setup

### What gets installed where

| Component | Installed by `pip install .`? | How to install / configure |
| --- | --- | --- |
| **Desktop App GUI** (`Pillow`, `huggingface-hub`, Tkinter UI) | **Yes** | Run `setup-studio.cmd` or `python -m pip install .` |
| **`llama.cpp` (`llama-server`)** for GGUF models | **No** | Inside the app: **Models & downloads → Install runtime** (or browse to an existing binary) |
| **`Transformers` + GPU PyTorch (`CUDA` / `ROCm`)** | **No** | Optional `[y/N]` prompt at the end of `setup-studio.cmd`, **or** inside the app under **Models & downloads → Install runtime** (choose CUDA, ROCm, CPU, or **Use installed PyTorch**) |
| **Model Checkpoints / Weights** (GGUF or safetensors) | **No** | Inside the app: **Models & downloads** (Hugging Face) or load local files from disk |

> [!NOTE]
> **Why isn't GPU PyTorch installed by `pip install .`?**
> Plain `pip install torch` frequently pulls a CPU-only wheel on Windows or the wrong CUDA/ROCm build for your driver. Keeping `pip install .` lightweight lets Keypoint Studio detect your GPU—either during the optional `[y/N]` prompt in `setup-studio.cmd` or inside **Models & downloads → Install runtime**—and install the matching **CUDA**, **ROCm**, or **CPU** build (or reuse an existing Conda/virtualenv PyTorch installation) with a live GPU check.

### Step 1 — Install and launch the desktop app

**Prerequisites:** Python **3.11 or newer** with **Tcl/Tk (`tkinter`)** enabled.

#### Windows (`.cmd` scripts)

Three helper scripts are included in the repository root for Windows users (each honors an optional `ANNOTATOR_PYTHON` environment variable, otherwise prefers the local `.venv` created by `setup-studio.cmd`):

| Script | Purpose |
| --- | --- |
| **`setup-studio.cmd`** | Run once to create a folder-local `.venv`, install the lightweight app (`pip install -e .`), run `annotator.launcher --check`, and optionally prompt `[y/N]` to install the auto-detected GPU PyTorch + Transformers build into `.venv`. Does not modify Conda base or download models. |
| **`start-studio.cmd`** | Double-click to launch the Keypoint Studio desktop app (`python -m annotator.launcher`). |
| **`start-annotate.cmd`** | Direct CLI/Explorer launcher for opening a specific project config or image folder (`start-annotate.cmd path\to\project.annotator.json [options]`; run with no arguments to view CLI options). |

#### Windows / macOS / Linux (manual virtual environment or Conda)

```sh
python -m venv .venv
# Activate your venv (Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate)
python -m pip install .
annotator-studio
```

Run `annotator-studio --check` anytime to verify Python, Tkinter, and package health.

### Step 2 — Install `llama.cpp` and/or `Transformers` (+ GPU PyTorch) inside the app

Once Keypoint Studio opens, click **Models & downloads → Install runtime** and set up only the backend(s) you need:

1. **`llama.cpp` (GGUF models, e.g., Qwen3.8-27B):**
   - On Windows x64, download the verified `llama-server` release (`b11556`) directly in **Install runtime** (**`CUDA 13.4`**, **`CUDA 12.4`**, **`Vulkan`** for AMD GPUs, or **`CPU`**).
   - On macOS/Linux (or if you already built `llama.cpp`), select your existing `llama-server` executable under **Run local model**.
2. **`Transformers` + GPU PyTorch (Hugging Face safetensors, e.g., WeVisOne-VL-4B):**
   - Review the GPU-detected build in **Install runtime** and choose **`NVIDIA CUDA 13.0`**, **`NVIDIA CUDA 12.6`**, **`AMD ROCm 7.2.1 (Windows)`** / **`AMD ROCm 7.2 (Linux)`**, **`CPU only`**, or **`Use installed PyTorch`** (to reuse an existing CUDA/ROCm Conda or virtualenv interpreter and install only the Transformers libraries there).
   - Studio executes a real GPU tensor check before reporting **CUDA ready** or **ROCm ready**.
3. **Or connect an existing local server:**
   - Already running `llama-server`, vLLM, or another loopback OpenAI-compatible Vision API? Skip **Install runtime** and enter your endpoint (e.g., `http://127.0.0.1:8081/v1`) under **Models & downloads → Connect server**.

### Step 3 — Download or select local model weights

- **In-app downloader (`Models & downloads → Download models`):** Includes 4 curated Hugging Face presets (`tencent/WeVisOne-VL-4B`, `bottlecapai/ThinkingCap-Qwen3.8-27B-GGUF`, `Qwen/Qwen2.5-VL-7B-Instruct`, and `Qwen/Qwen3-VL-4B-Instruct`), and also accepts **any custom Hugging Face `org/repo` ID** for verified GGUF (`.gguf` + matching `mmproj`) or Transformers (`safetensors`) downloads with SHA-256/size checks (set `HF_TOKEN` or sign in for gated repos).
- **Local launch profiles (`Models & downloads → Run local model`):** Ships with **two built-in presets**—**`Qwen3.8 (llama.cpp GGUF)`** and **`WeVisOne-VL-4B (Transformers)`**—plus a **`Custom`** profile for loading any other compatible local GGUF + `mmproj` or `AutoModelForImageTextToText` Transformers checkpoint from disk. (Any other OpenAI-compatible vision server can also be connected under **Connect server**.)
- **Single-GPU VRAM tip (12–16 GB GPUs):** Keeping two large VLMs resident simultaneously requires enough combined VRAM/RAM and separate ports. To compare two models on a single 16 GB GPU, load **Model A**, run **Preview this frame**, stop/unload **Model A**, then load **Model B** and run on the same frame—both cached predictions remain available for instant A/B toggling.

### Platform support

| Platform | Desktop App (`annotator-studio`) | `llama.cpp` Auto-Installer | `Transformers` GPU Auto-Installer |
| --- | --- | --- | --- |
| **Windows x64** | Supported (`setup-studio.cmd` / `pip`) | Supported (CUDA, Vulkan, CPU) | Supported (NVIDIA CUDA, AMD ROCm 7.2.1 on Py 3.12, CPU) |
| **Linux x86-64** | Supported (`pip` + `python3-tk`) | Bring existing `llama-server` | Supported (NVIDIA CUDA, AMD ROCm 7.2, CPU) |
| **macOS** | Supported (`pip` + Tcl/Tk) | Bring existing `llama-server` | CPU / bring existing PyTorch env |

See [INSTALL.md](INSTALL.md) for full driver, CUDA/Vulkan, and AMD ROCm compatibility details.

---

## Usage Walkthrough

1. **Create or open a project:** Choose **Image…** or **Folder…**, define comma-separated classes and ordered landmarks, enter reusable instructions, set **Max instances per image**, and save your `.annotator.json` project file.
2. **Connect models:** Open **Models & downloads** and assign local models to **Model A**, **Model B**, or both.
3. **Preview & compare A/B:** Click **Preview this frame** for **Model A**, then run **Model B** on the exact same frame. Use **Focus instance** to zoom in on each subject and switch between **Model A**, **Model B**, and **Editable** below the canvas. Click **Raw output** to inspect exact prompts, crop sizes, and raw responses.
4. **Correct & save YOLO pose labels:** Click **Use result** to copy a prediction into the editable draft, drag misplaced keypoints or box corners (auto-saves with **Undo revision**), and click **Approve all instances & save frame**. (**Manual** mode works anytime with no model connected.)
5. **Delegate batch runs:** Click **Delegate remaining frames** to run the active model in the background while you review and correct earlier frames using **Next result**.

### Starter project templates (`examples/`)

Starter configs are included—point `image_dir` at your own images or create a fresh project from the welcome screen:

| Template | Domain | Classes | Landmarks |
| --- | --- | --- | --- |
| [`examples/mice.annotator.json`](examples/mice.annotator.json) | Top-down laboratory rodents | `mouse` | 4 landmarks (`nose`, `left_ear`, `right_ear`, `tail_base`) |
| [`examples/dog_gait.annotator.json`](examples/dog_gait.annotator.json) | Side-view quadruped gait | `dog` | 9 landmarks (`nose`, `left_ear`, `right_ear`, `withers`, `tail_base`, 4 paws) |
| [`examples/human_pose.annotator.json`](examples/human_pose.annotator.json) | Human posture | `person` | 11 landmarks (`nose`, shoulders, elbows, wrists, hips, knees) |

---

## Model & Adapter Compatibility

| Adapter | Compatible Models & Notes |
| --- | --- |
| **Generic vision (JSON)** | Any loopback OpenAI-compatible Chat Completions server with vision input that follows the JSON annotation schema. Sends both `GLOBAL` overview and `LOCAL` crop. Leave JSON schema enforcement off unless your server supports `response_format` JSON schemas. |
| **Qwen (JSON)** | `Qwen3.8-27B` GGUF (`llama.cpp` + matching `mmproj`) and compatible Qwen vision routes. Supports Thinking `Off` and `Low`. Managed `llama.cpp` servers use `--fit-ctx` with an 8,192-token minimum when supported. |
| **WeVisOne (native)** | `WeVisOne-VL-4B` (`Transformers` safetensors) using native `<box>` and `<point>` tokens. Small crops are upscaled to 512 px long side via bicubic resampling. Start the prompt with `point to: ...` to send a direct native landmark query. |

Endpoints are restricted to loopback addresses (e.g., `http://127.0.0.1:8081/v1`); optional bearer tokens are read from named environment variables rather than stored inline. See the [llama.cpp server protocol](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and [WeVisOne prompt templates](https://github.com/Tencent/WeVisOne-VL/blob/main/wevisone_vl/prompts.py).

---

## Reproducible Runs & Output Layout

Click **Open run folder** to inspect immutable artifacts saved alongside your project config (completely separate from your editable YOLO pose labels):

```text
your-project/
├── my_project.annotator.json         # Project classes, landmarks, and default prompt
├── labels/                           # Approved / auto-saved YOLO pose .txt labels
└── qwarf-annotation/
    └── runs/<session>/predictions/<run>/
        ├── run-config.json           # Versions, model alias, launch flags, prompt, max instances
        ├── predictions.jsonl         # Per-frame SHA-256, source-pixel boxes/points, GPU samples
        ├── metrics.csv               # Wall time, token usage, generation tok/s, peak NVIDIA MiB
        ├── run-result.json           # Final run state and completed frame count
        └── trace/
            ├── events.jsonl          # Exact prompts, raw model outputs, crop mappings
            └── project-snapshot.json # Sanitized project config snapshot
```

Full metric definitions (`wall_seconds`, `server_generation_tokens_per_second`, `gpu_used_total_peak_mib`) and paired benchmarking guidelines are documented in [STUDIO.md](STUDIO.md).

---

## Development & Testing

Install dev dependencies (`pytest`, `numpy`) and run the test suite:

```sh
python -m pip install -e ".[dev]"
python -m pytest tests -k "not interactive_hover_and_drag"
```

On Windows, run the Tk canvas hover-and-drag test in its own process to isolate Tcl/Tk interpreter state:

```sh
python -m pytest tests/test_workspace.py -k interactive_hover_and_drag
```

---

## Troubleshooting

<details>
<summary><strong><code>pip install .</code> finished, but CUDA PyTorch / <code>transformers</code> / <code>llama-server</code> aren't installed</strong></summary>

This is expected. `pip install .` only installs the lightweight desktop GUI (`Pillow` and `huggingface-hub`). Launch `annotator-studio`, open **Models & downloads → Install runtime**, and install `llama.cpp` and/or `Transformers` (+ CUDA/ROCm PyTorch)—or choose **Use installed PyTorch** to point Studio at an existing Conda/virtualenv Python interpreter that already has GPU PyTorch.

</details>

<details>
<summary><strong><code>ModuleNotFoundError: No module named '_tkinter'</code> (Linux / macOS)</strong></summary>

Tkinter ships with Python installers on Windows, but some Linux/Homebrew Pythons package it separately. Install `python3-tk` via your OS package manager (e.g., `sudo apt install python3-tk`) or use a Conda environment with Tk included, then re-run `annotator-studio --check`.

</details>

<details>
<summary><strong>Out of GPU memory when testing two models</strong></summary>

Running two large VLMs simultaneously requires enough combined VRAM for both servers. On a single 12–16 GB GPU, load **Model A**, click **Preview this frame**, unload **Model A** in **Models & downloads**, then load **Model B** and preview the same frame. Both predictions stay cached for instant A/B toggling.

</details>

<details>
<summary><strong>WeVisOne returns boxes instead of points or misses labels</strong></summary>

Ensure the **Model B** prompt starts with `point to:` followed by concise anatomical landmark names matching your project schema (for example: `point to: Nose. Eye. Ear. Back. Tail Base`).

</details>

---

## Feedback & Contributing

Keypoint Studio is released as a research preview (`1.0.0rp`) so researchers and engineers can plug in their own local VLMs without building an annotation and evaluation harness from scratch. Bug reports, adapter ideas, prompt-engineering insights, and pull requests are very welcome—open an issue or PR if you spot a way to make local keypoint review faster or more accurate!

---

## License

The Keypoint Studio source code in this repository is licensed under the **[MIT License](LICENSE)**.

- **Scope:** The MIT License applies to the Keypoint Studio application source code and documentation only.
- **Third-party assets & models:** External model weights (e.g., Qwen, WeVisOne), locally installed runtimes (`llama.cpp`, PyTorch, Transformers), user datasets, and third-party showcase media (such as the SuperAnimal-Quadruped-80K frame shown above) remain governed by their own respective licenses.
