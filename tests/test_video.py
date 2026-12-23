"""No weights or GPU needed. The video-check command audits real tensor equality."""

import json
import unittest
from contextlib import contextmanager
from threading import Event
from time import monotonic
from unittest.mock import Mock

import httpx
from fastapi.testclient import TestClient

from streamsgl import NativeVideoStream
from streamsgl.api import MODEL, make_app
from streamsgl.video import VideoBatch, video_plan, video_size
from streamsgl.warmup import cards


class Tokens:
    def apply_chat_template(self, messages, **kwargs):
        return [11, 12, 1, 2, 3, 14, 15, 16, 17] + [18] * (len(messages) - 2)

    def convert_tokens_to_ids(self, name):
        assert name == "<|video_pad|>"
        return 2

    def tokenize_segment(self, text, allow_special):
        assert allow_special
        return [8, 9, 10, text.split(">")[0], 1, 2, 3]


def expanded(ids):
    return len(ids) + ids.count(2) * (8 - 1)


class Backend:
    def __init__(self):
        self.n = 0
        self.calls = []
        self.client = Mock()
        self.appended = Event()

    @contextmanager
    def session(self):
        yield "sid"

    def run(self, ids, images, limit=0, sid=None):
        self.calls.append((ids, images))
        prev = self.n
        self.n += expanded(ids)
        self.appended.set()
        now = monotonic()
        return {
            "prompt": self.n,
            "cached": prev,
            "elapsed": 0.01,
            "start": now,
            "first": now if limit else None,
            "stop": now,
            "generated": int(bool(limit)),
        }, "OK" if limit else ""


class TestVideo(unittest.TestCase):
    def setUp(self):
        self.frames = list(cards(128, 64, 5))
        self.times = [10, 10.5, 11, 11.5, 12]
        self.backend = Backend()

    def test_complete_pairs_only_and_final_singleton(self):
        with NativeVideoStream(
            Tokens(), policy="1", engine_factory=lambda: self.backend
        ) as stream:
            stream.open(self.times, monotonic())
            stream.append(0, 10, self.frames[0])
            self.assertTrue(stream.current.queue.empty())
            stream.append(1, 10.5, self.frames[1])
            self.assertTrue(self.backend.appended.wait(2))
            for i in range(2, 5):
                stream.append(i, self.times[i], self.frames[i])
            text, row = stream.seal().result(timeout=3)
        self.assertEqual(text, "OK")
        self.assertIsNone(row["fallback"])
        self.assertEqual(
            [(c["lo"], c["hi"]) for c in row["trace"][:-1]], [(0, 2), (2, 4), (4, 5)]
        )
        self.assertEqual(row["prompt"], row["work"])
        ids = [tok for part, _ in self.backend.calls for tok in part]
        self.assertEqual(
            [t for t in ids if isinstance(t, str)],
            ["<10.2 seconds", "<11.2 seconds", "<12.0 seconds"],
        )
        self.assertEqual(
            ids, [t for part in video_plan(Tokens(), self.times) for t in part]
        )
        self.assertTrue(
            all(isinstance(b, VideoBatch) for _, b in self.backend.calls[:-1])
        )
        self.assertEqual(
            [f for _, b in self.backend.calls[:-1] for f in b.frames], self.frames
        )

    def test_budget_and_short_clip(self):
        self.assertEqual(video_size(30, 720, 1280), (672, 1216))
        self.assertEqual(video_size(2, 720, 1280), (704, 1280))
        with NativeVideoStream(
            Tokens(), policy="full", engine_factory=lambda: self.backend
        ) as s:
            s.open(self.times, monotonic())
            s.append(0, 10, self.frames[0])
            with self.assertRaises(ValueError):
                s.append(1, 10.5, next(cards(256, 64, 1)))
            _, row = s.end_of_stream().result(timeout=3)
            self.assertEqual(row["fallback"], "eos_replay")
            self.assertEqual(self.backend.calls[0][1].total, 1)

    def test_http(self):
        def engine(req):
            path = req.url.path
            if path == "/open_session":
                self.backend.n = 0
                return httpx.Response(200, json="sid")
            if path == "/close_session":
                return httpx.Response(200, json={})
            body = json.loads(req.content)
            limit = body["sampling_params"]["max_new_tokens"]
            if not limit:
                self.assertEqual(VideoBatch.unpack(body["video_data"][0]).total, 5)
                self.assertNotIn("image_data", body)
            out, text = self.backend.run(body["input_ids"], None, limit)
            return httpx.Response(
                200,
                json={
                    "text": text,
                    "meta_info": {
                        "prompt_tokens": out["prompt"],
                        "cached_tokens": out["cached"],
                        "completion_tokens": out["generated"],
                    },
                },
            )

        app = make_app(Tokens(), "http://engine", transport=httpx.MockTransport(engine))
        with TestClient(app) as c:

            def send(start, frames, key=None):
                body = {"model": MODEL, "video": {"start": start, "frames": frames}}
                if key:
                    body["prefill_id"] = key
                else:
                    body["messages"] = [{"role": "user", "content": "Observe."}]
                    body["video"]["timestamps"] = self.times
                return c.post("/v1/pre-prefill", json=body)

            def ask(key):
                return c.post(
                    "/v1/chat/completions",
                    json={
                        "model": MODEL,
                        "prefill_id": key,
                        "messages": [{"role": "user", "content": "Which way?"}],
                    },
                )

            for start, frames in [
                (1, self.frames[:2]),
                (0, self.frames[:1]),
                (0, ["bad", "jpeg"]),
            ]:
                self.assertEqual(send(start, frames).status_code, 400)
            key = send(0, self.frames[:2]).json()["prefill_id"]
            self.assertEqual(ask(key).status_code, 400)
            self.assertEqual(app.state.store.active, 0)
            first = send(0, self.frames[:2]).json()
            last = send(2, self.frames[2:], first["prefill_id"]).json()
            self.assertEqual(last["cached_tokens"], first["prefilled_tokens"])
            self.assertEqual(last["next_frame"], 5)
            self.assertEqual(ask(first["prefill_id"]).status_code, 404)
            self.assertEqual(
                ask(last["prefill_id"]).json()["choices"][0]["message"]["content"], "OK"
            )
            self.assertEqual(app.state.store.active, 0)

    def test_invalid_plan(self):
        for times in ([], [-1, 0], [2, 2], [0, float("nan")], list(range(769))):
            with self.assertRaises(ValueError):
                video_plan(Tokens(), times)

    def test_window_processing_is_invariant_to_batch_size(self):
        for policy in ("2", "priority", "full"):
            backend = Backend()
            with NativeVideoStream(
                Tokens(), policy=policy, engine_factory=lambda backend=backend: backend
            ) as stream:
                stream.open(self.times, monotonic())
                for i, frame in enumerate(self.frames):
                    stream.append(i, self.times[i], frame)
                _, row = stream.seal().result(timeout=3)
            self.assertIsNone(row["fallback"])
            self.assertEqual(
                [i for ids, _ in backend.calls for i in ids],
                [i for piece in video_plan(Tokens(), self.times) for i in piece],
            )
            self.assertEqual(row["work"], row["prompt"])
            self.assertEqual(
                [
                    im
                    for _, batch in backend.calls
                    if batch
                    for im in VideoBatch.unpack(batch.payload()[0]).frames
                ],
                self.frames,
            )
