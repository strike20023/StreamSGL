# 🔌 HTTP API

Start [one replica](runtime.md) and use `http://127.0.0.1:30000/v1`. The OpenAI client needs a nonempty API key. The loopback service has no authentication. Keep both ports private.

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/models` | Discover the served model |
| POST | `/v1/chat/completions` | Ordinary chat or generate with a `prefill_id` |
| POST | `/v1/completions` | Ordinary text completion |
| POST | `/v1/pre-prefill` | Create a prefix or append to one without generating |
| DELETE | `/v1/pre-prefill/{prefill_id}` | Discard the session and free its KV state |

Ordinary chat and text completions forward the JSON payload to SGLang, including `stream: true`. The **pre-prefill** extension works with chat only. Its handles belong to the gateway process. Keep every request for one prefix on the same replica.

## ⏩ Prepare, append, generate

```bash
curl -sS http://127.0.0.1:30000/v1/pre-prefill \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"The code for the red box is 8294."}]}'
```

Example receipt with an abbreviated handle (token counts depend on the tokenizer).

```json
{
  "object": "prefill",
  "model": "Qwen4-35B-A3B",
  "prefill_id": "pf_...",
  "prefilled_tokens": 32,
  "cached_tokens": 0,
  "completion_tokens": 0,
  "expires_in": 90
}
```

1. Send one or more completed messages. `prefilled_tokens` counts the cumulative committed prefix after image expansion and alignment. `cached_tokens` reports the part reused from the previous call.
2. To append, send the same model, **only the new messages**, and the latest `prefill_id` to `/v1/pre-prefill`. Replace the previous handle with the returned one. Keep unfinished words and revisable transcripts on the client.
3. Call `/v1/chat/completions` with the latest ID and the final messages. Use `messages: []` when the question is already in the prefix. The OpenAI SDK accepts the ID via `extra_body={"prefill_id": key}`. For JSON responses, inspect `usage.prompt_tokens_details.cached_tokens`. Streaming returns SSE deltas and `[DONE]`.
4. To abandon an unused prefix, send `DELETE /v1/pre-prefill/{prefill_id}` and expect HTTP 204.

One append or generation claims the ID. Do not branch, concurrently reuse, or automatically retry an ID. Each successful prefill resets the 90 s deadline. If a request fails after claim, rebuild from the original messages. Server restarts also invalidate IDs. The default launcher allows eight active prefix sessions (`--prefix-slots`). Capacity and KV memory are separate limits.

### Message formats

Plain text supports `system`, `user` and `assistant`. A `user` message may also contain a list of parts.

```json
[
  {"type": "text", "text": "The next object is blue."},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "input_audio", "input_audio": {"format": "wav", "data": "..."}}
]
```

Use inline JPEGs up to 16 megapixels and at most 16 MiB of base64 per attachment. Replace `...` with real base64. Remote URLs are rejected. If the image boundary cannot align, include a short text part after the image. Qwen4 needs a stable chat template and a prefix length divisible by four. After tokenization the gateway holds back the unstable tail and sends it with the next chunk.

With an ID, generation supports `model`, `messages`, `stream`, `temperature`, `top_p` and one of `max_tokens` or `max_completion_tokens`. Defaults are greedy decoding, 128 output tokens and thinking disabled. Tools and additional sampling options are outside this path. Pre-prefill accepts `model`, `messages`, an optional `prefill_id` and the optional sampled `video` object below.

## Speech

Send confirmed transcript segments as ordinary text. To pass WAV or MP3 parts, start a separate loopback transcription service, then supply its full URL and model name at launch.

```bash
python -m streamsgl --model "$STREAMSGL_MODEL" --gpu 0 --mtp \
  --asr-url http://127.0.0.1:7000/v1/audio/transcriptions --asr-model local-asr

# In a second terminal, with your own files
python examples/stream.py first.wav second.mp3 --question "What did the speakers decide?"
python examples/stream.py notes.txt photo.jpg --question "Do the notes match the picture?"
```

The adapter posts multipart fields `file` and `model`, reads a JSON `text` field and inserts the transcript into the user message. The tested Qwen4 checkpoint receives text for speech. The ASR adapter has a mock integration test. ASR accuracy and latency depend on your service and are excluded from the benchmarks.

## 🧯 Errors

| Status | Handling |
|---|---|
| 400 | Check the message schema, attachment, sampling options, immutable prefix and context budget. |
| 404 | ID expired, was consumed or belongs to a different process. Start a new prefix. |
| 429 | Wait for a slot or cancel an unused prefix. |
| 502 | Check the model worker, transcription service or cache accounting. |

An error after SSE headers have been sent appears as an `error` event payload. Treat the stream as incomplete. [Run the example](../examples/stream.py) for a complete append loop.

## 🎞️ Native video chunks

Start a new prefix on a [video-enabled replica](runtime.md). Send an optional system message, one user prompt and the planned timestamps for the entire clip. Each string in `frames` holds one base64 JPEG without a data URL prefix. The first request below includes the first two frames of a three-frame window.

```json
{
  "model": "Qwen4-35B-A3B",
  "messages": [{"role": "user", "content": "Watch this clip."}],
  "video": {"timestamps": [0, 0.5, 1], "start": 0, "frames": ["...", "..."]}
}
```

Send each chunk to `POST /v1/pre-prefill`. Use the last receipt's `next_frame` as the next zero-based `start`. For subsequent chunks omit the timestamps and messages. Submit one or more complete pairs per call. Only the final chunk may end with a single frame.

```json
{
  "model": "Qwen4-35B-A3B",
  "prefill_id": "pf_...",
  "video": {"start": 2, "frames": ["..."]}
}
```

After the entire window arrives, supply the newest handle to chat completions. Use `messages: []` to answer the original prompt, or append a text question from the user. Cancellation, ID rotation, context limits and expiry follow the same rules as ordinary prefixes. Dimensions must remain fixed, and video prefixes cannot be mixed with other media. [Run the five-frame example](../examples/native_video.py) for SDK streaming.
