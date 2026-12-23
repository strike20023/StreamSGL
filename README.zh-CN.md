# StreamSGL: Efficient Streaming Video Prefill on SGLang

**Zhe Huang** · 独立研究者

[English](README.md) · [研究方法与实验设置](research/README.md) · [复核表 2](research/check_dispatch.py) · [使用指南](docs/guide.zh-CN.md) · [引用信息](CITATION.cff)

StreamSGL 是基于 [SGLang](https://github.com/sgl-project/sglang) 构建的独立研究框架。我们关注在线视频问答中的一个问题。观众还没有提出问题时，系统能否利用帧与帧之间的时间提前处理已经到达的视频？

## 研究问题

假设客户端只发送每帧一次，语言模型也完整复用了此前的前缀，视觉编码器为什么还会反复处理同一帧画面？

[StreamAhead](https://arxiv.org/abs/2610.25551) 研究提问前应完成多少视频计算，[StreamDelta](https://arxiv.org/abs/2612.28013) 利用相邻帧的视觉相似性减少计算。我们固定抽帧结果和提交时刻，研究服务端如何将一次请求中的视频组织成可供调度的对象，以及这种组织方式如何影响视觉编码器接收的输入。

<p align="center"><img src="assets/dispatch.svg" width="680" alt="追加帧对 D 时，合并查找可能导致 A、B、C 被重新编码。按帧对划分对象后，调度器只需选择 D。"></p>

**图 1**　客户端先一起提交帧对 A 和 B，再分别提交 C 和 D。在所研究的调度路径中，如果 A 和 B 共用一个视频对象，追加 D 时的联合查找一旦未命中视觉缓存，A、B、C 都可能重新进入编码器。按帧对划分对象后，调度器只需选择 D，原有请求批次和时间位置保持不变。

## 主要结果

**按实际时间回放的视频描述任务**　我们在 20 个不同的 15 秒视频片段上以 2 Hz 采样，使用 Qwen4-35B-A3B，每个副本运行在一张 A800 上。首段文本延迟（TTFT）从预定提问时刻开始计算，包含当时尚未完成的预填充。

| 策略 | 预填充请求数 | 每段视频的帧对编码次数 | P95 TTFT |
|:--|--:|--:|--:|
| Eager，逐对提交 | 15 | 15 | 175 ms |
| Grouped，按批次组成对象 | 8 | 71 | 1,575 ms |
| Split，按帧对划分对象 | 8 | 15 | 180 ms |

Split 与 Grouped 发送相同数量的请求，避免了重复编码。Eager 的延迟与 Split 接近，但每段视频需要多发七次请求。

**限时视频问答**　另一个实验包含 42 道题目。Filter、Split 和 Eager 均在两个时限内完成所有请求，分别答对 28、25 和 25 道题。现有样本不足以证明这些策略的准确率等价。[实验条件与局限](research/README.md)

## 复核论文结果

在仓库根目录使用 Python 3.12 运行下列命令，无需模型、GPU 或网络连接。

```bash
python research/check_dispatch.py
```

脚本根据视觉 token 区间推导每次编码的帧对数，与 102 次运行按配置汇总后的记录逐项比较，复核论文表 2。[研究说明](research/README.md) 列出了推导假设及完整 GPU 复现所需的额外条件。

## 代码与数据

| 资源 | 内容 |
|:--|:--|
| [论文配套材料](research/) | token 区间、逐次编码计数和离线核对脚本 |
| [框架源码](streamsgl/) | 会话接口、原生视频处理、流式客户端和推理网关 |
| [运行环境](docs/runtime.md) · [Python](docs/sdk.md) · [HTTP](docs/api.md) | 安装、后端要求与接入示例 |
| [合成数据基准](benchmarks/) | 使用生成的输入单独检查 SDK 与运行时性能 |

论文使用更名前的 [f007b8a 版本](https://github.com/strike20023/StreamSGL/tree/f007b8a) 并在其上做了实验性修改。公开框架尚未包含全部研究改动和评测流程。复核前请先阅读[代码覆盖范围](research/README.md#implementation-coverage)。

## 引用

[获取 BibTeX](README.md#citation) · [软件引用信息](CITATION.cff)

代码按 [Apache 2.0](LICENSE) 发布。模型权重和数据集遵循各自的使用条款。
