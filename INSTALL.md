# Install Keypoint Studio 1.0.0rp

Use Python 3.11 or newer with Tcl/Tk. `pip install .` (and `setup-studio.cmd`) installs only the lightweight desktop app dependencies—it intentionally does **not** install GPU PyTorch, `transformers`, `llama.cpp`, or model weights. After launching the app, download/install `llama.cpp` and/or `Transformers` (+ GPU PyTorch) from **Models & downloads → Install runtime** (or connect to an existing server). The research preview is labeled `1.0.0rp` in the app and source ZIP. Python package tools identify the corresponding wheel as `1.0.0a0`.

## Windows

Run **setup-studio.cmd** to create a folder-local `.venv`, install the lightweight app (`pip install -e .`), run `annotator.launcher --check`, and optionally prompt `[y/N]` to install the auto-detected PyTorch + Transformers build into `.venv`. Then double-click **start-studio.cmd** to launch Keypoint Studio (or use **start-annotate.cmd** `PATH_TO_PROJECT_OR_CONFIG [options]` to open a specific project directly). The launcher selects `ANNOTATOR_PYTHON`, then the local `.venv`, then Python on PATH.

Manual equivalent:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\annotator-studio.exe
```

On macOS or Linux, activate a virtual environment with Tcl/Tk support, then run `python -m pip install .` and `annotator-studio`. The included Conda environment is another option. The automatic llama.cpp installer currently targets Windows x64. Browse to an existing runtime on other platforms.

## Local model runtimes

- **Existing server.** In **Models & downloads → Connect server**, select a slot, enter its loopback URL and alias, and save. **List served models** helps discover aliases. Use **Preview this frame** to check the model's annotation output.
- **llama.cpp.** In **Run local model**, select an existing `llama-server` executable plus the model GGUF and its matching vision projector. Pick a port and slot, then choose **Load & connect**. The **Install runtime** tab offers a verified Windows x64 download with CPU, CUDA, and Vulkan variants. Choose **Vulkan** for AMD GGUF inference on Windows. [Pinned release](https://github.com/ggml-org/llama.cpp/releases/tag/b11556)
- **Transformers.** In **Install runtime**, review the build Studio suggests from GPU detection. You can change it to CPU, NVIDIA CUDA, AMD ROCm, or **Use installed PyTorch** before confirming. The last option installs the Transformers libraries and checks the existing environment. Studio uses its `.venv` by default when launched with `start-studio.cmd`. Selecting a Transformers interpreter under **Run local model** targets that environment instead. The installer runs a GPU operation before reporting **CUDA ready** or **ROCm ready**. [PyTorch wheel options](https://pytorch.org/get-started/previous-versions/)

  **AMD ROCm on Windows** uses AMD's 7.2.1 build for Windows 11 x64 with Python 3.12 and a supported GPU and graphics driver. If Studio runs on a different Python version, create a separate Python 3.12 environment and select its `python.exe` under **Run local model** before installing ROCm. **AMD ROCm on Linux** uses the PyTorch ROCm 7.2 wheel for Linux x86-64 and requires a compatible AMD GPU and host driver. Detection identifies the vendor. Check the vendor compatibility matrix to confirm your exact GPU. [AMD Windows compatibility matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html) · [AMD Linux compatibility](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)

  In **Run local model**, choose a local checkpoint with config, processor, chat template and safetensors weights. Use `cuda:0` for the first CUDA or ROCm device, or `cpu` for CPU inference. Generic checkpoints must support `AutoModelForImageTextToText` and work without custom repository code. [PyTorch ROCm device API](https://docs.pytorch.org/docs/stable/notes/hip.html) · [Transformers model classes](https://huggingface.co/docs/transformers/model_doc/auto#transformers.AutoModelForImageTextToText)

- **Model downloads.** Inspect an exact Hugging Face repository before downloading. Use your Hugging Face login or `HF_TOKEN` for gated assets. Select all shards and a matching projector for split GGUFs. **Load & connect** is a separate action.

Run `annotator-studio --check` to verify dependencies. Start a saved project by passing the config path to `annotator-studio`. From source, `python -m annotator.launcher` runs the same desktop entry point.

By default, a source checkout stores model connections, local runtime profiles, downloads and logs under `.studio/`. A wheel installation uses a user data directory. Use `--state-dir PATH` for a separate setup. Existing Qwarf installations can supply optional cached assets. Set `ANNOTATOR_NO_QWARF=1` to skip those lookups.
