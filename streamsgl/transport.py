"""Single-owner, ordered SGLang streaming sessions. No image/text logging."""

import json
import time
from contextlib import contextmanager

import requests

from .config import SamplingParams, setting
from .video import VideoBatch


class Engine:
    def __init__(self, sampling=None, endpoint=None):
        self.sampling = sampling or SamplingParams()
        self.url = (
            endpoint
            or setting("ENDPOINT")
            or f"http://127.0.0.1:{int(setting('ENGINE_PORT', '18794'))}"
        ).rstrip("/")
        self.client = requests.Session()
        self.client.trust_env = False

    def post(self, path, data, stream=False):
        r = self.client.post(
            self.url + path, json=data, stream=stream, timeout=(4, 180)
        )
        if not r.ok:
            raise RuntimeError(f"{path} HTTP {r.status_code}")
        return r

    @contextmanager
    def session(self):
        sid = self.post(
            "/open_session",
            {"capacity_of_str_len": 131072, "streaming": True, "timeout": 180},
        ).json()
        if not isinstance(sid, str):
            raise TypeError("Missing streaming session")
        try:
            yield sid
        finally:
            self.post("/close_session", {"session_id": sid}).close()

    def run(self, ids, images, limit=0, sid=None, score=False):
        body = {
            "input_ids": ids,
            "sampling_params": {"max_new_tokens": limit, "temperature": 0},
            "stream": bool(limit),
        }
        if limit:
            body["sampling_params"].update(
                temperature=self.sampling.temperature, top_p=self.sampling.top_p
            )
        if score:
            body.update(return_logprob=True, top_logprobs_num=5)
        if isinstance(images, VideoBatch):
            body["video_data"] = images.payload()
        elif images:
            body["image_data"] = images
        if sid:
            body["session_params"] = {"id": sid}
        start = time.monotonic()
        first = None
        event = None
        with self.post("/generate", body, bool(limit)) as r:
            if limit:
                for line in r.iter_lines(chunk_size=128):
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    event = json.loads(payload)
                    if event.get("text") and first is None:
                        first = time.monotonic()
            else:
                event = r.json()
        stop = time.monotonic()
        if not event or "meta_info" not in event:
            raise RuntimeError("missing engine metadata")
        meta = event["meta_info"]
        if (meta.get("finish_reason") or {}).get("type") == "abort":
            raise RuntimeError("engine aborted")
        metrics = {
            "prompt": meta["prompt_tokens"],
            "cached": meta.get("cached_tokens", 0),
            "generated": meta.get("completion_tokens", 0),
            "start": start,
            "first": first,
            "stop": stop,
            "elapsed": round(stop - start, 5),
        }
        if score:
            metrics["top"] = [(x[1], x[0]) for x in meta["output_top_logprobs"][0]]
        if not limit and (event.get("text") or metrics["generated"]):
            raise ValueError("prefill generated text")
        return metrics, event.get("text", "")
