# StreamSGL: Efficient Streaming Video Prefill on SGLang

**Zhe Huang** · Independent Researcher

[简体中文](README.zh-CN.md) · [Method and evaluation](research/README.md) · [Reproduce Table 2](research/check_dispatch.py) · [User guide](docs/guide.md) · [Citation](CITATION.cff)

StreamSGL is an independent research framework built on [SGLang](https://github.com/sgl-project/sglang). It studies how a video question answering system can use the time between frame arrivals to process a video before the question is known.

## Research question

If every frame arrives exactly once and the language model has cached the entire prefix, why might the vision encoder still process the same frames again?

[StreamAhead](https://arxiv.org/abs/2610.25551) studies how much video computation to perform before a query. [StreamDelta](https://arxiv.org/abs/2612.28013) exploits similarity across frames. We hold the sampled frames and their arrival schedule fixed and study how the server maps a request to the objects seen by the vision encoder.

<p align="center"><img src="assets/dispatch.svg" width="680" alt="On appending frame pair D, a joint lookup can re-encode A, B and C. Separate objects let the scheduler encode only D."></p>

*Figure 1.* The client sends frame pairs A and B together, followed by C and D separately. On a visual cache miss in the dispatcher studied here, one object containing A and B triggers a joint lookup over the history. Splitting the video tensor at pair boundaries preserves the original request batches and temporal positions while allowing the scheduler to select D alone.

## Findings

**Paced video description.** We replayed 20 distinct 15-second clips sampled at 2 Hz, using Qwen4-35B-A3B on one A800 per replica. Time to first text (TTFT) starts at the scheduled question time and includes any unfinished prefill.

| Policy | Prefill requests | Pair evaluations per clip | P95 TTFT |
|:--|--:|--:|--:|
| Eager | 15 | 15 | 175 ms |
| Grouped | 8 | 71 | 1,575 ms |
| Split | 8 | 15 | 180 ms |

Split avoided repeated encoding at the same request count as Grouped. Eager had similar latency but required seven additional requests.

**Timed video QA.** On 42 separate questions, Filter, Split and Eager met both time limits on every question. They returned 28, 25 and 25 correct answers respectively. The experiment does not establish accuracy equivalence. [Experimental conditions and limitations](research/README.md)

## Reproducibility

Run this from the repository root with Python 3.12. No model, GPU or network access is needed.

```bash
python research/check_dispatch.py
```

The script predicts encoder calls from token ranges and checks the per-call counts against the grouped records of 102 runs. It reproduces Table 2. The [research notes](research/README.md) describe the assumptions and the distinction between this check and a GPU rerun.

## Code and data

| Resource | Scope |
|:--|:--|
| [Research artifacts](research/) | Token intervals, encoder count sequences and an offline verification script |
| [Framework](streamsgl/) | Session interface, native video processing, streaming client and serving gateway |
| [Runtime](docs/runtime.md) · [Python](docs/sdk.md) · [HTTP](docs/api.md) | Installation, backend requirements and usage |
| [Synthetic benchmarks](benchmarks/) | Separate SDK and runtime checks with generated inputs |

The experiments extend [revision f007b8a](https://github.com/strike20023/StreamSGL/tree/f007b8a), which predates the rename. The public framework alone does not contain all experimental modifications or the full evaluation pipeline. See [implementation coverage](research/README.md#implementation-coverage) before comparing results.

## Citation

```bibtex
@unpublished{huang_streamsgl,
  author = {Huang, Zhe},
  title  = {{StreamSGL}: Efficient Streaming Video Prefill on {SGLang}},
  note   = {Research manuscript},
  url    = {https://github.com/strike20023/StreamSGL}
}
```

Code is distributed under [Apache 2.0](LICENSE). Model weights and datasets remain subject to their original terms.
