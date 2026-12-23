# 📊 Benchmarking StreamSGL

Start one Qwen4 replica and configure the client as in the [quick start](../docs/guide.md). Both benchmarks exercise real model inference. No dataset, application parser or application-specific prompt is required.

## 📝 Token streams

```bash
streamsgl bench-tokens --chunk-size 512 --requests 3 --repeat 256 --max-new-tokens 16
```

The driver tokenizes one synthetic text prompt. It warms both modes once and alternates their order across repetitions. The full request submits all IDs at once. The stream sends chunks without waiting between them and reserves a suffix for generation. The backend must report zero prefix reuse in the full request and exact reuse of the aligned prefix in the stream.

The following [medians](tokens.json) are from one A800 80 GB PCIe, Qwen4-35B-A3B BF16, native SGLang sessions, MTP with 3 steps, local HTTP. Each mode ran three times on 2,963 input IDs and generated 16 tokens.

| Mode | Cached tokens | Before seal | Seal to first text | Total time |
|---|---:|---:|---:|---:|
| Full | 0 | 0 ms | 235.6 ms | 322.6 ms |
| 512-token chunks | 2,960 | 1,213.5 ms | 187.3 ms | 1,495.1 ms |

**Use full prefill when all input is already available.** The unpaced test exposes the overhead of serial requests and extra engine calls. Streaming can overlap that work with collection when input arrives over time. Total time includes session setup and teardown. The medians are computed independently.

## 🖼️ Paced frame streams

```bash
streamsgl warmup --width 640 --height 352 --frames 8
streamsgl bench --width 640 --height 352 --frames 8 --fps 2 --windows 3 \
  --max-new-tokens 64 --policy priority --out results/demo
streamsgl verify results/demo/priority --baseline results/demo/full
```

The benchmark replays a generated moving rectangle at the requested rate, first with full prefill and then with incremental prefill. Each window has an independent session. The full path waits for the scheduled boundary. The streaming path can prefill released frames but cannot generate until that same boundary. Both paths use identical templates, frame data, timestamps and sampling settings. `verify` rejects gaps, early submission, cache misses, recomputation, fallback and unmatched input fingerprints.

| Mode | Cached at seal | Seal to first text P50 / P95 | Completion P50 / P95 | Mean decode |
|---|---:|---:|---:|---:|
| Full | 0% | 516 / 567 ms | 942 / 1,042 ms | 146.7 tok/s |
| Priority | 99.74% | 228 / 243 ms | 670 / 720 ms | 152.4 tok/s |

Same hardware and runtime as above. Three paired windows, four seconds per window, 64 output tokens per window and zero fallback. P95 here equals the maximum. This short test measures only the illustrated workload. Sustained load and model quality require separate tests.

### 15-second capture at 720p

```bash
streamsgl warmup --width 1280 --height 720 --frames 30
streamsgl bench --width 1280 --height 720 --frames 30 --fps 2 --windows 4 \
  --max-new-tokens 64 --policy priority --out results/720p
streamsgl verify results/720p/priority --baseline results/720p/full
```

![15-second experiment](../assets/benchmark.svg)

The [720p run](frames-720p.json) used the same engine, sampling, hardware and 3-step MTP as the [short run](frames-640.json). All results use the native engine endpoint. Neither mode goes through the OpenAI gateway.

| Mode | First text P50 / P95 | Last frame to first text P50 / P95 | Completion P50 / P95 | Mean decode |
|---|---:|---:|---:|---:|
| Full | 6,830 / 6,954 ms | 7,330 / 7,454 ms | 7,280 / 7,329 ms | 155.2 tok/s |
| Priority | 255 / 273 ms | 754 / 773 ms | 619 / 703 ms | 171.5 tok/s |

Four paired windows. P95 equals the maximum for each mode. The last image arrives about 500 ms before seal. At seal, 97.48% of input tokens had been acknowledged. The final call reused 99.98% after pending work finished. Both modes had a work ratio of 1.0 and zero fallback. The 25.45× ratio applies to post-seal P95 first text only. It excludes the 15 seconds of collection.

### Other workloads

```bash
streamsgl bench --video clip.mp4 --frames 16 --windows 4 --fps 2 \
  --prompt "Describe the camera movement." --policy 1 --out results/video
streamsgl verify results/video/1 --baseline results/video/full
```

Use a fresh output directory for each experiment. Choose a constant-rate clip long enough for all windows. The frame rate is a target and the actual interval follows the nearest integer frame stride. Set `--policy 1` for per-frame submission, another positive integer for fixed-size batches, `adaptive` for deadline-aware batching, or `priority` to defer competing prefill while the preceding window decodes. For stable comparisons, hold the model, shape, token budget, hardware and warmup constant.

### Reading the traces

- `comparison.json` contains paired results, configuration and the ratio of full to streaming P95 first-text latencies. Each mode also writes one trace per window and a summary. Model output text and frame contents are excluded.
- `ttft_s` measures time from the planned seal to the first nonempty text chunk. `completion_s` includes response completion and session closure. `last_to_first_s` starts at the arrival of the last encoded frame. Quantiles use the nearest rank.
- `prefilled_fraction` counts input tokens acknowledged before seal. `cached_fraction` counts tokens reused by the final request. `work_ratio` sums prompt minus cached tokens across requests and divides by the final input length. GPU FLOP measurements require separate profiling.
- `mean_decode_tps` averages per-window client throughput after the first text chunk. It is undefined when there is no measurable decode interval. Natural completion lengths may vary even with greedy decoding.

## 🎞️ Native video prefill

```bash
streamsgl video-check
streamsgl warmup --native-video --width 1280 --height 720 --frames 30
streamsgl bench --native-video --width 1280 --height 720 --frames 30 --fps 2 --windows 4 \
  --max-new-tokens 64 --policy priority --out results/video30
streamsgl verify results/video30/priority --baseline results/video30/full
streamsgl audit --native-video
```

[Native video results](native-video-720p.json) use the same synthetic JPEG sequence, 2 fps, BF16, 3-step MTP, 64 output tokens and A800 80 GB setup as the [earlier image experiment](frames-720p.json). Each row measures four windows. The native full path processes all 30 sampled frames in one request at the boundary. The streaming path sends complete temporal patches as pairs arrive.

| Representation | Schedule | Mean input tokens | First text P50 / P95 | Completion P50 / P95 |
|---|---|---:|---:|---:|
| Native video | Full | 12,145.5 | 3,228 / 3,276 ms | 3,660 / 3,683 ms |
| Native video | Streaming | 12,145.5 | 246 / 248 ms | 628 / 763 ms |
| Independent JPEGs | Full | 26,996 | 6,830 / 6,954 ms | 7,280 / 7,329 ms |
| Independent JPEGs | Streaming | 26,996 | 255 / 273 ms | 619 / 703 ms |

Within the **native video pair**, streaming reduced window-close to first-text P95 by 13.24×. Cache reuse was 99.94%, with no recomputation or fallback. From the last sampled frame, P95 was 747 ms. The last frame arrives 500 ms before the window ends.

The image and video rows are separate runs and represent different model inputs. Qwen4 groups frames in pairs, uses midpoint labels and resizes this clip to 1216 × 672. This reduced the input count by about 55%. Streaming video's completion P95 was higher than streaming images in this small sample. P95 is the maximum with four windows. These timings exclude the OpenAI gateway.

### Inspect model behavior

`video-check` uses the checkpoint's whole-clip processor as the CPU reference. `audit --native-video` tests forward and reverse order on six codes, each covering a full pair. To compare next-token distributions for your own clip, run the command below. Batch 0 submits the complete prompt, the largest batch prefills all visual patches together, and smaller batches divide them across appends. The time labels and source samples stay fixed.

```bash
streamsgl audit --native-video --video clip.mp4 --offset 0 --frames 8
```

On an 8-frame sample from a synthetic 30000/1001 fps MP4, the first audit matched the highest-probability token at all three offsets. Repeating the audit changed the first token for the single-pair schedule. With fixed inputs and greedy decoding, three single-request runs started with “Based”. Four single-pair session runs started with “Based” once and “The” three times. The processor checks were exact. The source of the variation in the session runs is unresolved. Use `--policy full --native-video` for the single-request reference when testing output sensitivity.
