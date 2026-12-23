<p align="center">
  <img src="assets/hero.svg" width="100%" alt="StreamSGL · Streaming Prefill for Qwen4">
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="Qwen4 35B-A3B" src="https://img.shields.io/badge/Qwen4-35B--A3B-55efb5?style=flat-square&amp;labelColor=0c2039">
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-52baff?style=flat-square&amp;labelColor=0c2039">
  <a href="LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/badge/License-Apache--2.0-55efb5?style=flat-square&amp;labelColor=0c2039"></a>
  <img alt="API OpenAI compatible" src="https://img.shields.io/badge/API-OpenAI_compatible-ffa14c?style=flat-square&amp;labelColor=0c2039">
</p>

# <img src="assets/mark.svg" width="32" alt=""> StreamSGL

**Start prefill as input arrives. Generate when you ask.** StreamSGL is an independent streaming inference framework for Qwen4 built on [SGLang](https://github.com/sgl-project/sglang). It moves prompt processing into the gaps between events, so the model can start answering shortly after you finish speaking, typing or capturing images.

| Input | What to send |
|:--|:--|
| <img src="assets/text.svg" width="22" alt=""> **Text** | Append chat messages over HTTP or feed token IDs through the [Python API](docs/sdk.md). |
| <img src="assets/audio.svg" width="22" alt=""> **Speech** | Submit finalized transcripts or send WAV/MP3 segments to a [local ASR adapter](docs/api.md#speech). |
| <img src="assets/vision.svg" width="22" alt=""> **Vision** | Use `LiveStream` for individual JPEGs or [`NativeVideoStream`](docs/sdk.md) for time-stamped Qwen4 video patches. |

On a single A800, a 15-second synthetic image stream cut **median wait for first text from 6.830 s to 0.255 s** after the window closed. [See the four paired runs and the all-at-once text control](benchmarks/README.md).

## 🚀 Quick start

The [v0.3.0 release](https://github.com/strike20023/StreamSGL/releases/tag/v0.3.0) predates the rename. Install from this branch for the `streamsgl` package and CLI. [Migration notes](docs/runtime.md#migration)

Use an active Python 3.12 environment with CUDA, a trusted local Qwen4-35B-A3B checkpoint and a **Qwen4-enabled SGLang build with native streaming sessions**. The [tested runtime](docs/runtime.md) uses a patched backend. The package supplies the launcher, gateway, scheduler and clients. Install only `openai` and `httpx` if someone already hosts the gateway for you.

```bash
git clone https://github.com/strike20023/StreamSGL.git
cd StreamSGL
uv pip install -e '.[examples]'
export STREAMSGL_MODEL=/path/to/Qwen4-35B-A3B
python -m streamsgl --model "$STREAMSGL_MODEL" --port 30000 --gpu 0 --mtp
```

For interactive chat, launch `python -m streamsgl --model "$STREAMSGL_MODEL" --shell` instead. The launcher supports one GPU per replica (`--tp 1`). Use `streamsgl serve --help` for memory limits, MTP and port options.

### 💬 Use the OpenAI SDK

Run this in a second terminal after the server is ready. Ordinary chat and completions go straight to the model executor.

```python
from openai import OpenAI

base = "http://127.0.0.1:30000/v1"
model = "Qwen4-35B-A3B"
client = OpenAI(base_url=base, api_key="local", max_retries=0)
reply = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is streaming prefill?"}],
    max_tokens=128,
)
print(reply.choices[0].message.content)
```

### ⏩ Pre-prefill before the question

Keep the same client. Call **`POST /v1/pre-prefill`** once per new chunk. Each call returns a fresh `prefill_id` and generates zero tokens. Ask the final question on the usual chat endpoint.

```python
import httpx


def append(text, previous=None):
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    if previous:
        body["prefill_id"] = previous["prefill_id"]
    response = httpx.post(f"{base}/pre-prefill", json=body, timeout=180)
    response.raise_for_status()
    return response.json()


first = append("The code for the red box is 8294.")
second = append("The code for the blue box is 6317.", first)
assert second["cached_tokens"] == first["prefilled_tokens"]

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is the red box code?"}],
    extra_body={"prefill_id": second["prefill_id"]},
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Send only **new messages** with the latest ID. Each ID is single-use and expires after 90 seconds. See [HTTP reference](docs/api.md) for cancellation, supported options and errors. Try `python examples/stream.py` for a complete example, or pass files in arrival order.

Use `streamsgl generate --video clip.mp4 --native-video --frames 30 --fps 2` for a 15-second clip. The [HTTP example](examples/native_video.py) pre-fills pairs of sampled frames and uses the OpenAI SDK for the final question. The video processor matches whole-clip preprocessing on the tested samples. Repeated GPU session runs can produce different text.

## 🧭 Architecture

![Inputs, prefix preparation and generation on one Qwen4 replica](assets/architecture.svg)

StreamSGL renders the chat template and commits the stable prefix in multiples of four expanded tokens. The gateway checks how much KV state the worker reused on every append. The final call submits the remaining suffix, streams the answer and closes the session. The worker can use Qwen4's multi-token prediction head for decoding.

## 📊 Experiments

![First text and completion after a 15-second window](assets/benchmark.svg)

**Time after the window closes**, in milliseconds. Each cell compares full prefill at close → streaming prefill during collection.

| Synthetic input | Pairs | First text P50 | First text P95 | Completion P95 |
|:--|--:|--:|--:|--:|
| [8 × 640×352](benchmarks/frames-640.json) | 3 | 516 → 228 | 567 → 243 | 1,042 → 720 |
| [30 × 1280×720](benchmarks/frames-720p.json) | 4 | 6,830 → 255 | 6,954 → 273 | 7,329 → 703 |
| [30 × 1280×720 · native video](benchmarks/native-video-720p.json) | 4 | 3,228 → 246 | 3,276 → 248 | 3,683 → 763 |

Native video grouped these frames into 15 temporal patches and used about 55% fewer input tokens. The image and video experiments used different representations. [Compare the timing boundaries and model checks](benchmarks/README.md).

Both paths used the native session API, Qwen4-35B-A3B BF16, one A800 80 GB, 3-step MTP, 2 fps, and 64 output tokens. No fallback occurred. P95 equals the maximum at these sample sizes. The measurements exclude collection time and the OpenAI gateway. They measure response latency only.

**Already have the whole prompt?** Submit it once. In the [unpaced text control](benchmarks/tokens.json), serial chunking raised median total time from 323 ms to 1,495 ms. Overlap with input collection is what makes prefill useful here.

```bash
streamsgl warmup --width 1280 --height 720 --frames 30
streamsgl bench --width 1280 --height 720 --frames 30 --fps 2 --windows 4 \
  --max-new-tokens 64 --policy priority --out results/720p
streamsgl verify results/720p/priority --baseline results/720p/full
```

## 🧰 Resources

[HTTP API](docs/api.md) · [Native Python sessions](docs/sdk.md) · [Serving and operations](docs/runtime.md) · [Benchmark methodology](benchmarks/README.md) · [Examples](examples/stream.py)

Launch and chat conventions follow [mini-sglang](https://github.com/sgl-project/mini-sglang). [SGLang](https://github.com/sgl-project/sglang) executes the model and owns the KV cache. Speech uses transcription with the tested checkpoint.

## 📄 License

StreamSGL is distributed under the [Apache License 2.0](LICENSE). Model weights and external dependencies retain their own licenses.
