# Reproducing the visual work analysis

[StreamSGL](../README.md) · [中文概览](../README.zh-CN.md) · [Runtime](../docs/runtime.md)

## Implementation coverage

The manuscript studies how SGLang dispatches a growing native video. Its experimental base is [f007b8a](https://github.com/strike20023/StreamSGL/tree/f007b8a), before the project rename. The [native client](../streamsgl/video.py) and [processor](../streamsgl/sglang_plugin/processor.py) in the public framework handle ordered batches and token positions. The experimental split representation, backend overlap filter, admission changes, trace instrumentation and full benchmark driver are extensions to that base. The current SDK's synthetic benchmark uses a different protocol.

The files here support a CPU check of the work model in Section 3 and the encoder counts in Table 2. They do not reproduce wall-clock latency or model predictions. The video data, checkpoint weights, individual requests and server logs are excluded.

## Token ranges and media objects

Each frame pair has an interval of visual tokens. A chunk intersects a pair if the two half-open intervals overlap. On the studied dispatch path, and assuming distinct keys and no embedding cache hits, the input to the encoder depends on the representation.

- **Grouped** places one batch in one object. If any retained object spans multiple pairs, a miss on the joint key sends the retained history to the encoder.
- **Filter** first removes objects disjoint from the current chunk. An overlapping object contributes all its pairs.
- **Split** makes one object per pair. Only intersecting pairs contribute, including a pair in both chunks if it straddles their boundary.

For a single-chunk append, let $b_i$ be the number of new pairs, $c_i$ the cumulative count, and $h_i$ indicate a retained multi-span object. The grouped dispatcher evaluates $b_i + h_i(c_i-b_i)$ pairs. Counting per chunk generalizes the accounting to larger batches.

## Offline check

Run `python research/check_dispatch.py` from the repository root. The script uses only the Python standard library. [spans.csv](spans.csv) gives the start (inclusive), end (exclusive) and aligned prefix length for each pair of the fixed prompt. [dispatch.csv](dispatch.csv) contains observed counts in invocation order, grouped by identical sequences within each layout, batch size and multi-token prediction (MTP) setting. The runs column records multiplicity. The script checks the complete sequence before summing.

| Pairs per request | Grouped | Filter | Split |
|--:|--:|--:|--:|
| 2 | 71 | 15 | 15 |
| 5 | 30 | 15 | 15 |
| 6 | 51 | 27 | 17 |
| 8 | 46 | 30 | 17 |
| 15 | 45 | 45 | 17 |

The first five pairs occupy 4,064 expanded tokens. Pair six spans positions 4,069 through 4,866 and crosses the 4,096-token boundary. For the first six-pair request, Filter processes six pairs in each chunk. Split processes six and then one. Across the three requests of sizes 6, 6 and 3, the two totals are 27 and 17.

Five batch sizes and three streaming layouts give 15 schedules. Two controls, `full` and `flat`, send all frames with the question in a single grouped or split request. In the other 15 schedules, the question arrives separately. Four clips with MTP and two without MTP yield 102 runs. The comparison checks deterministic layout decisions. It does not estimate the effect of MTP on latency.

## Evaluation protocol

We used the real-time visual understanding portion of [StreamingBench](https://arxiv.org/abs/2411.03628). The replay uses the most recent frame available at each sample time. The paced description study uses 20 clips with 30 frames each at 1280 × 720. The final frame arrives 500 ms before question release. The chunk-size study removes the arrival gaps. The timed QA study uses one question per source for 42 other sources, with a four-token answer budget. Each method receives the same sampled video, prompt and question time within a comparison.

The baseline configuration uses Qwen4-35B-A3B in BF16, one A800 80 GB per replica, [SGLang revision 0fb274f](https://github.com/sgl-project/sglang/commit/0fb274ffb3492ffb2ea3acd1ffe60aa79d0a35f8), native sessions, 4,096-token chunks and zero visual embedding cache budget. The two response limits are 500 ms for first nonempty text and 1.5 s for completion. The reported P95 is the nearest-rank percentile. A cached replay, a change in resolution or a different chunk size can change the counts. Similar latency does not imply identical answers.
