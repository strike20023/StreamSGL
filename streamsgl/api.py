"""Loopback OpenAI routes and short-lived, single-owner prefill handles."""

import asyncio
import contextlib
import json
import secrets
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from .config import SamplingParams
from .prefix import InvalidInput, Prefix, build_video, normalize, require

MODEL = "Qwen4-35B-A3B"


def error(message, status=400):
    return JSONResponse(
        {"error": {"message": message, "type": "prelude_error"}}, status_code=status
    )


class UnknownPrefix(Exception):
    """The handle was consumed or expired."""


class Store:
    def __init__(self, client, tokenizer, *, ttl=90, capacity=16, context=32768):
        self.client = client
        self.tokenizer = tokenizer
        self.ttl = ttl
        self.capacity = capacity
        self.context = context
        self.slots = {}
        self.active = 0

    async def post(self, path, data):
        r = await self.client.post(path, json=data)
        r.raise_for_status()
        return r.json()

    async def claim(self, key):
        # One event loop owns this map. Pop before any await to defeat races.
        if key is not None:
            require(isinstance(key, str) and key, "Invalid prefill_id")
            slot = self.slots.pop(key, None)
            if slot is None:
                raise UnknownPrefix
            if slot.expires <= time.monotonic():
                await self.close(slot)
                raise UnknownPrefix
            return slot
        if self.active >= self.capacity:
            raise OverflowError
        self.active += 1
        try:
            sid = await self.post(
                "/open_session",
                {"capacity_of_str_len": 131072, "streaming": True, "timeout": 180},
            )
            if not isinstance(sid, str) or not sid:
                raise httpx.ProtocolError("Missing native session")
            return Prefix(sid)
        except BaseException:
            self.active -= 1
            raise

    async def close(self, slot):
        if not slot.sid:
            return
        sid, slot.sid = slot.sid, ""
        self.active -= 1
        with contextlib.suppress(httpx.HTTPError):
            await self.client.post(
                "/close_session", json={"session_id": sid}, timeout=5
            )

    async def expire(self, all_slots=False):
        now = time.monotonic()
        stale = [
            self.slots.pop(key)
            for key, s in list(self.slots.items())
            if all_slots or s.expires <= now
        ]
        await asyncio.gather(*(self.close(s) for s in stale))

    async def sweep(self):
        while True:
            await asyncio.sleep(2)
            await self.expire()

    async def prepare(self, key, messages, images, params=None, *, video=None):
        slot = await self.claim(key)
        try:
            final = params is not None
            batch = None
            if video is not None or slot.video is not None:
                require(not images, "Cannot mix image and native video")
                tail, size, batch = build_video(
                    slot, self.tokenizer, messages, video, final
                )
            else:
                tail, size = slot.build(self.tokenizer, messages, images, final=final)
            expected = slot.committed + size
            require(
                expected + (params.max_new_tokens if final else 0) <= self.context,
                "Context budget exceeded",
            )
            body = {
                "input_ids": tail,
                "session_params": {"id": slot.sid},
                "sampling_params": {"max_new_tokens": 0, "temperature": 0}
                if not final
                else vars(params),
            }
            if batch:
                body["video_data"] = batch.payload()
            elif images:
                body["image_data"] = images
            if final:
                return slot, body, expected
            event = await self.post("/generate", body)
            meta = checked(event, slot.committed, expected)
            if event.get("text") or meta.get("completion_tokens", 0) or expected % 4:
                raise RuntimeError("Unexpected decode or alignment")
            if slot.video is None:
                slot.messages.extend(messages)
                slot.ids.extend(tail)
            slot.committed = expected
            slot.expires = time.monotonic() + self.ttl
            new_key = "pf_" + secrets.token_urlsafe(24)
            self.slots[new_key] = slot
            return {
                "prefill_id": new_key,
                **({"next_frame": slot.video.next_frame} if slot.video else {}),
                "object": "prefill",
                "model": MODEL,
                "expires_in": self.ttl,
                "prefilled_tokens": expected,
                "cached_tokens": meta.get("cached_tokens", 0),
                "completion_tokens": 0,
            }
        except BaseException:
            await asyncio.shield(self.close(slot))
            raise


def checked(event, cached, expected):
    meta = event.get("meta_info", {})
    if (
        (meta.get("finish_reason") or {}).get("type") == "abort"
        or meta.get("cached_tokens", 0) != cached
        or meta.get("prompt_tokens") != expected
    ):
        raise RuntimeError("Engine could not resume this prefix")
    return meta


def sampling(body):
    require(
        not (
            body.keys()
            - {
                "model",
                "messages",
                "prefill_id",
                "max_tokens",
                "max_completion_tokens",
                "temperature",
                "top_p",
                "stream",
            }
        ),
        "Unsupported option with prefill_id",
    )
    require(isinstance(body.get("stream", False), bool), "Expected boolean stream")
    require(
        not ("max_tokens" in body and "max_completion_tokens" in body),
        "Set one token limit",
    )
    try:
        return SamplingParams(
            body.get("max_completion_tokens", body.get("max_tokens", 128)),
            body.get("temperature", 0.0),
            body.get("top_p", 1.0),
        )
    except (TypeError, ValueError):
        raise InvalidInput("Invalid sampling settings") from None


def make_app(
    tokenizer,
    endpoint,
    *,
    asr_url=None,
    asr_model=None,
    context=32768,
    capacity=16,
    transport=None,
):
    client = httpx.AsyncClient(
        base_url=endpoint, transport=transport, timeout=180, trust_env=False
    )
    store = Store(client, tokenizer, context=context, capacity=capacity)

    @asynccontextmanager
    async def lifespan(app):
        async with client:
            task = asyncio.create_task(store.sweep())
            try:
                yield
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                await store.expire(True)

    app = FastAPI(title="StreamSGL", lifespan=lifespan)
    app.state.store = store

    async def transcribe(raw, fmt):
        r = await client.post(
            asr_url,
            data={"model": asr_model},
            files={
                "file": (
                    f"part.{fmt}",
                    raw,
                    "audio/wav" if fmt == "wav" else "audio/mpeg",
                )
            },
        )
        r.raise_for_status()
        text = r.json().get("text")
        require(isinstance(text, str) and text.strip(), "Empty transcript")
        return text

    async def proxy(request, body=None):
        r = await client.send(
            client.build_request(request.method, request.url.path, json=body),
            stream=True,
        )
        return StreamingResponse(
            r.aiter_bytes(),
            status_code=r.status_code,
            media_type=r.headers.get("content-type"),
            background=BackgroundTask(r.aclose),
        )

    @app.get("/v1/models")
    async def models(request: Request):
        try:
            return await proxy(request)
        except httpx.HTTPError:
            return error("Inference backend unavailable", 502)

    @app.delete("/v1/pre-prefill/{key}")
    async def release(key: str):
        try:
            await store.close(await store.claim(key))
        except UnknownPrefix:
            return error("Unknown or expired prefill_id", 404)
        return Response(status_code=204)

    @app.post("/v1/pre-prefill")
    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def submit(request: Request):
        try:
            body = await request.json()
            require(isinstance(body, dict), "Expected a JSON object")
            path = request.url.path
            prepare = path == "/v1/pre-prefill"
            if not prepare and "prefill_id" not in body:
                return await proxy(request, body)
            require(
                path != "/v1/completions", "Use chat completions to consume a prefix"
            )
            require(body.get("model") == MODEL, "Unexpected model")
            key = body.get("prefill_id")
            if "prefill_id" in body:
                require(isinstance(key, str) and key, "Invalid prefill_id")
            if prepare:
                require(
                    not body.keys() - {"model", "messages", "prefill_id", "video"},
                    "Prefill accepts only model, messages, video and prefill_id",
                )
                if "video" in body:
                    require(isinstance(body["video"], dict), "Expected a video object")
                else:
                    require(body.get("messages"), "Append at least one message")
            msgs, images = await normalize(
                body.get("messages", [] if prepare else None),
                transcribe if asr_url else None,
            )
            if prepare:
                return await store.prepare(key, msgs, images, video=body.get("video"))
            slot, payload, expected = await store.prepare(
                key, msgs, images, sampling(body)
            )
            base = {
                "id": "chatcmpl-" + secrets.token_hex(12),
                "created": int(time.time()),
                "model": MODEL,
            }
            if body.get("stream"):
                return StreamingResponse(
                    stream_reply(client, store, slot, payload, expected, base),
                    media_type="text/event-stream",
                    background=BackgroundTask(store.close, slot),
                )
            try:
                event = await store.post("/generate", payload)
                meta = checked(event, slot.committed, expected)
                count = meta["completion_tokens"]
                return {
                    **base,
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": event["text"]},
                            "finish_reason": reason(meta),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": expected,
                        "completion_tokens": count,
                        "total_tokens": expected + count,
                        "prompt_tokens_details": {"cached_tokens": slot.committed},
                    },
                }
            finally:
                await asyncio.shield(store.close(slot))
        except InvalidInput as exc:
            return error(str(exc))
        except UnknownPrefix:
            return error("Unknown or expired prefill_id", 404)
        except OverflowError:
            return error("No free prefix slots", 429)
        except (httpx.HTTPError, RuntimeError, KeyError):
            return error("Inference backend rejected the request", 502)
        except (json.JSONDecodeError, UnicodeError):
            return error("Invalid JSON")

    return app


def reason(meta):
    return (
        "length"
        if (meta.get("finish_reason") or {}).get("type") == "length"
        else "stop"
    )


async def stream_reply(client, store, slot, payload, expected, base):
    def chunk(delta, finish=None):
        data = {
            **base,
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        return "data: " + json.dumps(data) + "\n\n"

    try:
        text = ""
        meta = None
        async with client.stream(
            "POST", "/generate", json={**payload, "stream": True}
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                event = json.loads(raw)
                if meta is None:
                    yield chunk({"role": "assistant"})
                meta = checked(event, slot.committed, expected)
                current = event.get("text", "")
                if not current.startswith(text):
                    raise RuntimeError("Expected cumulative native SSE")
                if current != text:
                    yield chunk({"content": current[len(text) :]})
                    text = current
        if not meta or not meta.get("finish_reason"):
            raise RuntimeError("Incomplete generation")
        yield chunk({}, reason(meta))
    except (httpx.HTTPError, RuntimeError, ValueError):
        yield 'data: {"error":{"message":"Incomplete inference stream"}}\n\n'
    finally:
        await asyncio.shield(store.close(slot))
    yield "data: [DONE]\n\n"
