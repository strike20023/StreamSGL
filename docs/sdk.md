# 🧰 Native Python API

Set `STREAMSGL_MODEL` to the trusted local checkpoint and `STREAMSGL_ENDPOINT=http://127.0.0.1:18794` for the native session endpoint. For OpenAI clients use [the HTTP API](api.md) on port 30000.

### Token streams

Pass already tokenized IDs in arrival order. Reserve a nonempty suffix for the transition to decode. In this example the prompt is split locally to illustrate the API.

```python
from streamsgl import SamplingParams, Session
from streamsgl.qwen4 import tokenizer

tok = tokenizer()
ids = tok.apply_chat_template(
    [{"role": "user", "content": "Explain prefix caching in one sentence."}],
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=False,
)
with Session(sampling=SamplingParams(max_new_tokens=64)) as session:
    for i in range(0, len(ids) - 1, 8):
        session.prefill(ids[i : min(i + 8, len(ids) - 1)])
    print(session.generate(ids[-1:]))
```

### Video streams

`LiveStream` accepts ordered base64 JPEG events. Supply a known media timestamp schedule and a monotonic wall-clock deadline. The default result is plain text. Use `Task(parse=...)` to provide your own output parser.

```python
from time import monotonic, sleep
from streamsgl import LiveStream, Task
from streamsgl.warmup import cards

task = Task(prompt="Describe the object's motion in one sentence.")
with LiveStream.from_pretrained(task=task, policy="1") as stream:
    start = monotonic()
    stream.open([0.0, 0.5, 1.0, 1.5], deadline=start + 2)
    for i, image in enumerate(cards(640, 352, 4)):
        sleep(max(0, start + i / 2 - monotonic()))
        stream.append(i, i / 2, image)
    sleep(max(0, start + 2 - monotonic()))
    future = stream.seal()
    # You can open the next window before waiting on this future.
    text, trace = future.result()
    print(text, trace["first_s"])
```

## 🎞️ Native video

Use `NativeVideoStream` to feed **one video** per window. The Python producer submits one sampled JPEG at a time. The worker waits for the second frame of a pair, then sends the complete temporal patch to Qwen4. The last frame of an odd window is repeated inside the visual processor. Its timestamp stays unchanged.

```python
from time import monotonic, sleep
from streamsgl import NativeVideoStream, Task
from streamsgl.warmup import cards

times = [0.0, 0.5, 1.0, 1.5, 2.0]
task = Task(prompt="Which direction is the rectangle moving?")
with NativeVideoStream.from_pretrained(task=task) as stream:
    start = monotonic()
    stream.open(times, deadline=start + 2.5)
    for i, jpeg in enumerate(cards(640, 352, len(times))):
        sleep(max(0, start + times[i] - monotonic()))
        stream.append(i, times[i], jpeg)
    sleep(max(0, start + 2.5 - monotonic()))
    answer, trace = stream.seal().result()
    print(answer, trace["cached"], trace["first_s"])
```

- Plan 1–768 nonnegative, strictly increasing timestamps in **seconds** and use a constant image size within each window. Timestamps may start at an offset. A one-frame window is treated as a duplicated frame. Use `end_of_stream()` for an unplanned short clip. It replays the shortened clip because the resize budget and the prompt can change.
- The native template uses midpoint timestamps rounded to one decimal place and a single video placeholder. The checkpoint processes two adjacent sampled frames together. A fixed integer policy counts **pairs**. The default policy sends each complete pair promptly and combines already queued pairs under load.
- Keep `LiveStream` for independent images, custom `Task.label` strings, or prompts that ask for an individual frame index. Video mode uses the native labels. The parser still receives all original sample timestamps.
- This API takes already sampled frames. Frame selection, JPEG compression and the sampling grid affect the result. A file submitted to another server can be decoded, resized or sampled differently. The equivalence check fixes the exact same decoded samples on both paths.
