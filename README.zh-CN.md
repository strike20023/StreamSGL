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

**输入一段，预填一段。等你提问，再开始生成。** StreamSGL 是基于 [SGLang](https://github.com/sgl-project/sglang) 开发的独立流式推理框架，目前支持 Qwen4。它利用两次输入之间的空档处理已有内容，让说话、打字或采集画面的过程与模型预填同时进行。

| 输入 | 接入方式 |
|:--|:--|
| <img src="assets/text.svg" width="22" alt=""> **文本** | 通过 HTTP 追加聊天消息，或通过 [Python API](docs/sdk.md) 直接提交 token ID。 |
| <img src="assets/audio.svg" width="22" alt=""> **语音** | 提交已确认的转写片段，或通过[本地语音识别服务](docs/api.md#speech)处理 WAV / MP3 音频。 |
| <img src="assets/vision.svg" width="22" alt=""> **视觉** | 用 `LiveStream` 逐张提交 JPEG，或用 [`NativeVideoStream`](docs/sdk.md) 将相邻两帧按 Qwen4 原生视频格式编码并附上时间戳。 |

单张 A800 处理 15 秒合成图像流时，窗口结束后等到首段文本的**中位时间从 6.830 秒降到 0.255 秒**。[查看 4 对窗口的实测结果和一次性文本对照](benchmarks/README.md)。

## 🚀 快速开始

[v0.3.0](https://github.com/strike20023/StreamSGL/releases/tag/v0.3.0) 发布于更名前。请从本分支安装，使用新的 Python 包名与命令名 `streamsgl`。[迁移说明](docs/runtime.md#migration)

在已配置 CUDA 和推理后端的 Python 3.12 环境中运行。服务端需要可信的本地 Qwen4-35B-A3B 权重，以及**支持 Qwen4 和原生流式会话的 SGLang**。[实测环境](docs/runtime.md)使用打过补丁的后端。StreamSGL 提供启动器、HTTP 网关、调度器和客户端。若已有可用的网关，客户端只需安装 `openai` 和 `httpx`。

```bash
git clone https://github.com/strike20023/StreamSGL.git
cd StreamSGL
uv pip install -e '.[examples]'
export STREAMSGL_MODEL=/path/to/Qwen4-35B-A3B
python -m streamsgl --model "$STREAMSGL_MODEL" --port 30000 --gpu 0 --mtp
```

交互式对话可改用 `python -m streamsgl --model "$STREAMSGL_MODEL" --shell` 启动。目前每个副本使用一张 GPU（`--tp 1`）。用 `streamsgl serve --help` 查看显存、MTP 和端口选项。

### 💬 直接使用 OpenAI SDK

服务就绪后，在另一个终端运行下面的代码。普通 chat 和 completions 请求由网关直接转发给推理后端。

```python
from openai import OpenAI

base = "http://127.0.0.1:30000/v1"
model = "Qwen4-35B-A3B"
client = OpenAI(base_url=base, api_key="local", max_retries=0)
reply = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "什么是流式预填充？"}],
    max_tokens=128,
)
print(reply.choices[0].message.content)
```

### ⏩ 在提问前提前预填

沿用上面的客户端。每当一段内容确定下来，调用一次 **`POST /v1/pre-prefill`**。每次返回新的 `prefill_id`，生成 token 数为零。最后仍通过标准聊天接口提问。

```python
import httpx


def append(text, previous=None):
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    if previous:
        body["prefill_id"] = previous["prefill_id"]
    response = httpx.post(f"{base}/pre-prefill", json=body, timeout=180)
    response.raise_for_status()
    return response.json()


first = append("红色盒子的编号是 8294。")
second = append("蓝色盒子的编号是 6317。", first)
assert second["cached_tokens"] == first["prefilled_tokens"]

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "红色盒子的编号是多少？"}],
    extra_body={"prefill_id": second["prefill_id"]},
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

每次只传**新增消息**和最新 ID。每个 ID 只能使用一次，90 秒后过期。[HTTP 接口说明](docs/api.md)列出了取消方式、支持的参数和错误处理。运行 `python examples/stream.py` 可体验完整流程，也可按到达顺序传入文件。

用 `streamsgl generate --video clip.mp4 --native-video --frames 30 --fps 2` 处理 15 秒视频。[HTTP 示例](examples/native_video.py)演示如何按双帧预填，最后用 OpenAI SDK 提问。 测试样本的分块预处理结果与整段视频一致。GPU 流式会话重复运行时，生成文本可能变化。

## 🧭 架构

![三类输入共享一条预填与生成路径](assets/architecture-zh.svg)

StreamSGL 渲染对话模板，把已经确定的前缀按展开后每 4 个 token 对齐提交。每次追加，网关都会核对后端实际复用的 KV 缓存长度。最终请求补齐剩余内容，流式返回答案并释放会话。解码阶段可启用 Qwen4 的多 token 预测（MTP）。

## 📊 实验对比

![15 秒窗口关闭后的首段文本和完整响应耗时](assets/benchmark-zh.svg)

以**窗口结束**为计时起点，单位为毫秒。每格按「窗口结束后一次预填 → 边采集边预填」排列。

| 合成输入 | 窗口对数 | 首段文本 P50 | 首段文本 P95 | 完整响应 P95 |
|:--|--:|--:|--:|--:|
| [8 张 640×352](benchmarks/frames-640.json) | 3 | 516 → 228 | 567 → 243 | 1,042 → 720 |
| [30 张 1280×720](benchmarks/frames-720p.json) | 4 | 6,830 → 255 | 6,954 → 273 | 7,329 → 703 |
| [30 帧 1280×720 · 原生视频](benchmarks/native-video-720p.json) | 4 | 3,228 → 246 | 3,276 → 248 | 3,683 → 763 |

原生视频把 30 帧合为 15 组，输入 token 约减少 55%。两种输入方式的模型表示不同，图中展示的是独立图片实验。[查看计时口径和模型对照](benchmarks/README.md)。

两条路径都通过原生会话接口调用 Qwen4-35B-A3B，使用 BF16、单张 A800 80 GB、3 步 MTP，每秒输入 2 张图，每个窗口输出 64 个 token。所有窗口均无回退。样本较少，P95 等于各组最大值。计时不含采集时间和 OpenAI 网关开销，仅衡量等待时延。

**内容已经全部到齐时，建议一次提交。** [无间隔文本对照](benchmarks/tokens.json)中，分块串行提交让总耗时中位数从 323 毫秒升至 1,495 毫秒。输入陆续到来时，才能利用采集间隔消化预填开销。

```bash
streamsgl warmup --width 1280 --height 720 --frames 30
streamsgl bench --width 1280 --height 720 --frames 30 --fps 2 --windows 4 \
  --max-new-tokens 64 --policy priority --out results/720p
streamsgl verify results/720p/priority --baseline results/720p/full
```

## 🧰 开发指南

[HTTP 接口](docs/api.md) · [原生 Python 会话](docs/sdk.md) · [部署与运维](docs/runtime.md) · [实验方法](benchmarks/README.md) · [完整示例](examples/stream.py)

启动和聊天方式参考 [mini-sglang](https://github.com/sgl-project/mini-sglang)。[SGLang](https://github.com/sgl-project/sglang) 负责模型执行和 KV 缓存。当前验证的模型通过转写接入语音。

## 📄 许可证

StreamSGL 采用 [Apache License 2.0](LICENSE)。模型权重和外部依赖沿用各自的许可证。
