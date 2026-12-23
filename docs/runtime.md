# ⚙️ Runtime and operations

## Supported configuration

StreamSGL is a Python inference framework built on an external SGLang model executor. The validated target is Qwen4-35B-A3B on one A800 80 GB, BF16, TP1, Triton attention and pinned PLE embedding offload. The launch command binds to loopback. Keep a session on the same replica for its entire lifetime.

The StreamSGL wheel contains the Python API, launcher and benchmark driver. It does not bundle model weights, CUDA, PyTorch or the backend. Use a trusted local checkpoint with its original tokenizer and image processor. Its custom tokenizer code runs in the client. The server runs the checkpoint's custom model code.

For a native client, run `uv pip install -e .` in an active environment from the repository root. HTTP clients only need `openai` and `httpx`. To host a replica, install the package in the engine's Python environment or point the repository scripts to that environment. The tested stack uses Python 3.12.10, PyTorch 2.14.1+cu130, transformers 5.19.0, Pillow 12.3.0, av 19.1.0 and a patched SGLang source tree based on PR 55182. A stock SGLang release has not been validated. The optional [fingerprint check](../ops/check.zsh) identifies the exact model configuration, index and three relevant source files.

The backend must implement native `/open_session`, ordered `/generate` with image_data, input_ids and zero-token prefill, and `/close_session`. The final request uses SSE. An OpenAI chat endpoint alone is insufficient.

## 🔧 Reproduce the SM80 backend

The A800 run used [SGLang PR 55182 at 0fb274f](https://github.com/sgl-project/sglang/commit/0fb274ffb3492ffb2ea3acd1ffe60aa79d0a35f8). One local change selects the existing packed Triton sparse GQA decode path on compute capability 8.0. Use a **dedicated checkout** if you want to reproduce it. From the StreamSGL root, in your activated CUDA environment, run the following.

```bash
git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git runtime/sglang
git -C runtime/sglang fetch origin refs/pull/55182/head
git -C runtime/sglang checkout --detach 0fb274ffb3492ffb2ea3acd1ffe60aa79d0a35f8
export STREAMSGL_SGLANG_SRC="$PWD/runtime/sglang/python"
python ops/prepare_sm80.py "$STREAMSGL_SGLANG_SRC"
python ops/prepare_sm80.py "$STREAMSGL_SGLANG_SRC" --apply
uv pip install -e "$STREAMSGL_SGLANG_SRC" -e '.[examples]'
export PYTHONPATH="$STREAMSGL_SGLANG_SRC:${PYTHONPATH:-}"
export STREAMSGL_MODEL=/path/to/Qwen4-35B-A3B
zsh ops/check.zsh --pinned
```

The [helper](../ops/prepare_sm80.py) checks SHA-256 before and after constructing the change. Only `--apply` writes the matching attention file. Skip this hardware-specific step for other architectures. We verified the three source file hashes and the patched output against the running environment. Clean installation and other CUDA stacks have not been validated end to end. You must supply the checkpoint and compatible GPU dependencies.

## 🚀 Launch

Run the server from an environment containing the Qwen4 executor. For a source checkout, add the directory containing the `sglang` package to `PYTHONPATH` or configure `STREAMSGL_SGLANG_SRC` with the zsh wrappers. Compare your source tree against the fingerprints before reproducing benchmark results.

```bash
export STREAMSGL_MODEL=/path/to/Qwen4-35B-A3B
streamsgl serve --model "$STREAMSGL_MODEL" --gpu 0 --dry-run
streamsgl serve --model "$STREAMSGL_MODEL" --gpu 0 --port 30000 --engine-port 18794 --mtp
```

Choose a free GPU index or UUID. The launcher resolves it to a single GPU UUID, checks process ownership, memory, utilization and port availability, then launches SGLang on port 18794 and starts the [OpenAI gateway](api.md) on port 30000 when the engine is ready. Both bind to 127.0.0.1. `python -m streamsgl --model "$STREAMSGL_MODEL"` is shorthand for the serve command. To launch without the gateway, use `--engine-only` for native clients or `--shell` for interactive chat (`/reset`, `/exit`). Stop with Ctrl-C. Set `--context-length` to fit the **expanded** visual tokens, prompt, generated output and backend overhead. MTP enables NEXTN with 3 steps by default. Adjust `--mtp-steps`, `--max-total-tokens`, `--max-running-requests` and `--mem-fraction-static` explicitly for your hardware. Do not assume the defaults fit a smaller card.

Wait for server readiness. Warm up each resolution and sampling mode before timing. The first call may compile CUDA kernels even after the server reports ready.

```bash
export STREAMSGL_ENDPOINT=http://127.0.0.1:18794
streamsgl warmup --frames 8 --width 640 --height 352
streamsgl generate --model "$STREAMSGL_MODEL" --endpoint "$STREAMSGL_ENDPOINT" --prompt "Describe the motion."
```

## 🛠️ Repository scripts

The zsh wrappers support a colocated runtime or a configured environment. They call the same entry points as the package. Run from the checkout root. Use separate terminals for serving and clients.

```zsh
zsh ops/check.zsh
zsh ops/serve.zsh --model "$STREAMSGL_MODEL" --gpu 0 --mtp
zsh ops/run.zsh warmup --frames 8 --width 640 --height 352
zsh ops/run.zsh generate --prompt "Describe the motion."
zsh ops/bench.zsh --frames 8 --windows 3 --out results/run-01
zsh ops/run.zsh verify results/run-01/priority --baseline results/run-01/full
```

| Variable | Meaning |
|---|---|
| STREAMSGL_MODEL | Local checkpoint. The wrappers default to `$STREAMSGL_RUNTIME/model` |
| STREAMSGL_ENDPOINT | Native server URL. Overrides the client's loopback default |
| STREAMSGL_ENGINE_PORT | Loopback port for the native engine and default native client URL, default 18794 |
| STREAMSGL_RUNTIME | Optional runtime directory, default `runtime/` in the checkout |
| STREAMSGL_PYTHON | Explicit interpreter for the wrappers. Otherwise use the colocated venv if present, then python3 on PATH |
| STREAMSGL_SGLANG_SRC | Directory containing the sglang Python package for a source checkout |

`zsh ops/check.zsh --pinned` checks the exact reference fingerprints, then runs the offline tests. Use the unflagged command for tests on another stack. The scripts disable CUDA for clients. `positions` requires the backend stack for its CPU reference comparison.

## 🧩 Native API lifecycle

- `Session` accepts pre-tokenized text. Encode once or preserve stable boundaries upstream. At most three IDs wait for the next append because Qwen4 requires a prefix divisible by four. Supply a final nonempty suffix to generate. Exit the context to release the session even after failure.
- `LiveStream` is a single-producer API. Open a window with increasing planned timestamps, append base64 JPEGs at the actual capture times, then seal at the monotonic deadline. Query the returned Future for text and trace. `Task` can customize the system instruction, prompt, label and parser. The parser receives the decoded text and sampled timestamps.
- The video adapter renders one template, cuts after image boundaries and borrows up to three already-known template IDs for alignment. It checks expanded lengths and exact cache reuse. New images are never required before arrival. The adapter assumes fixed plans and non-overlapping windows. The video CLI expects constant frame rate and complete windows. It rounds the sampling stride to the nearest source frame, downsizes to at most 1280×720 and uses JPEG quality 85.
- `cancel()` abandons an open window. `end_of_stream()` handles an explicit short ending by replaying the received images with a corrected prompt. Session or parser failures trigger one full replay and set `fallback`. Three outstanding windows trigger backpressure on the next open. Consume each Future to surface failures.

## 🎞️ Video processor

The launcher sets `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=streamsgl.sglang_plugin` unless the environment already supplies a processor. The Qwen4 extension consumes StreamSGL's sampled video batches on the native port. It delegates ordinary requests to the upstream processor. When using a separately launched engine, install this version of StreamSGL in its Python environment, set the variable before startup and keep SGLang's default Python multimodal processor enabled. An existing worker needs a restart to load the extension.

From the checkout, use `zsh ops/run.zsh video-check` with the pinned environment and checkpoint. The CPU check compares whole-clip processing by the checkpoint against incremental expansion using identical decoded JPEGs. It checks token IDs, pre-encoder pixel tensors and M-RoPE positions, including offsets, odd clips and multi-pair batches. The GPU benchmarks additionally verify committed prefix lengths. Floating-point generation can vary across batch shapes.

## Migration

The project was previously called PreludeLM. Version 0.3.0 and the paper’s pinned
commit [f007b8a](https://github.com/strike20023/StreamSGL/tree/f007b8a) use the old names.
For a current checkout, reinstall with `uv pip install -e .` and update Python imports
and CLI commands from `preludelm` to `streamsgl`. Environment variables now use
`STREAMSGL_`. Legacy `PRELUDE_` variables are accepted as fallbacks. If you explicitly
set `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`, update it to `streamsgl.sglang_plugin`
and restart the worker. The HTTP endpoints, model ID and native video format are unchanged.
