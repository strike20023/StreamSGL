"""Exercise both public request paths against a deterministic in-memory engine."""

import json
import unittest

import httpx
from fastapi.testclient import TestClient

from streamsgl.api import MODEL, make_app

PRE = "/v1/pre-prefill"
CHAT = "/v1/chat/completions"


class Tokens:
    def apply_chat_template(self, turns, add_generation_prompt, **_):
        text = "".join(m["role"] + str(m["content"]) + "\n" for m in turns)
        return list((text + ("assistant" if add_generation_prompt else "")).encode())


class TestHTTP(unittest.TestCase):
    def setup_server(self, **kw):
        self.size = 0
        self.closed = 0
        self.calls = []

        def backend(req):
            path = req.url.path
            self.calls.append(path)
            if getattr(self, "unavailable", False):
                raise httpx.ConnectError("unavailable")
            if path == "/generate" and getattr(self, "malformed", False):
                return httpx.Response(
                    200,
                    json={
                        "meta_info": {
                            "cached_tokens": self.size,
                            "prompt_tokens": self.size
                            + len(json.loads(req.content)["input_ids"]),
                        }
                    },
                )
            if path == "/v1/audio/transcriptions":
                return httpx.Response(200, json={"text": "meeting notes"})
            if path == "/open_session":
                self.size = 0
                return httpx.Response(200, json="session-one")
            if path == "/close_session":
                self.closed += 1
                return httpx.Response(200, json={})
            if path == "/generate":
                data = json.loads(req.content)
                prev = self.size
                self.size += len(data["input_ids"])
                generate = bool(data["sampling_params"]["max_new_tokens"])
                meta = {
                    "prompt_tokens": self.size,
                    "cached_tokens": prev,
                    "completion_tokens": 2 if generate else 0,
                    "finish_reason": {"type": "stop"},
                }
                if data.get("stream"):
                    lines = [
                        "data: " + json.dumps({"text": t, "meta_info": meta})
                        for t in ("O", "OK")
                    ]
                    return httpx.Response(
                        200, text="\n\n".join(lines + ["data: [DONE]", ""])
                    )
                return httpx.Response(
                    200, json={"text": "OK" if generate else "", "meta_info": meta}
                )
            return httpx.Response(200, json={"path": path})

        app = make_app(
            Tokens(), "http://engine", transport=httpx.MockTransport(backend), **kw
        )
        self.store = app.state.store
        self.client = self.enterContext(TestClient(app))

    def send(self, path=PRE, content="hello", **opts):
        return self.client.post(
            path,
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": content}],
                **opts,
            },
        )

    def test_passthrough(self):
        self.setup_server()
        for path in (CHAT, "/v1/completions"):
            self.assertEqual(self.send(path).json(), {"path": path})
        self.assertEqual(self.client.get("/v1/models").status_code, 200)
        self.assertFalse(self.store.active)

    def test_append_and_consume(self):
        self.setup_server()
        first = self.send().json()
        self.assertEqual(first["completion_tokens"], 0)
        second = self.send(prefill_id=first["prefill_id"]).json()
        self.assertEqual(second["cached_tokens"], first["prefilled_tokens"])
        self.assertEqual(
            self.send(CHAT, prefill_id=first["prefill_id"]).status_code, 404
        )
        result = self.send(CHAT, prefill_id=second["prefill_id"], messages=[]).json()
        self.assertEqual(
            result["usage"]["prompt_tokens_details"]["cached_tokens"],
            second["prefilled_tokens"],
        )
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")
        self.assertEqual(self.closed, 1)
        self.assertFalse(self.store.active)

    def test_expire_cancel_and_capacity(self):
        self.setup_server(capacity=1)
        key = self.send().json()["prefill_id"]
        self.assertEqual(self.send().status_code, 429)
        self.store.slots[key].expires = 0
        self.assertEqual(self.send(CHAT, prefill_id=key).status_code, 404)
        new = self.send().json()["prefill_id"]
        self.assertEqual(self.client.delete(PRE + "/" + new).status_code, 204)
        self.assertEqual(self.closed, 2)

    def test_sse(self):
        self.setup_server()
        key = self.send().json()["prefill_id"]
        reply = self.send(CHAT, prefill_id=key, stream=True)
        self.assertTrue(reply.text.rstrip().endswith("[DONE]"))
        chunks = [
            json.loads(x[6:])["choices"][0]
            for x in reply.text.splitlines()
            if x.startswith("data: {")
        ]
        self.assertEqual("".join(c["delta"].get("content", "") for c in chunks), "OK")
        self.assertEqual(chunks[-1]["finish_reason"], "stop")
        self.assertEqual(self.closed, 1)

    def test_context_failure(self):
        self.setup_server(context=5)
        self.assertEqual(self.send().status_code, 400)
        self.assertEqual(self.closed, 1)
        self.assertFalse(self.store.active)

    def test_media(self):
        self.setup_server()
        self.assertEqual(self.send(content=[{"type": "input_audio"}]).status_code, 400)
        self.assertEqual(
            self.send(
                content=[
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://invalid.example"},
                    }
                ]
            ).status_code,
            400,
        )
        self.assertFalse(self.calls)

    def test_transcription(self):
        self.setup_server(
            asr_url="http://127.0.0.1:7000/v1/audio/transcriptions", asr_model="asr"
        )
        audio = {
            "type": "input_audio",
            "input_audio": {"format": "wav", "data": "YXVkaW8="},
        }
        self.assertEqual(self.send(content=[audio]).status_code, 200)
        self.assertEqual(self.calls[:2], ["/v1/audio/transcriptions", "/open_session"])

    def test_backend_down(self):
        self.setup_server()
        self.unavailable = True
        self.assertEqual(self.client.get("/v1/models").status_code, 502)
        self.assertEqual(self.send().status_code, 502)
        self.assertEqual(self.store.active, 0)

    def test_incomplete_backend_reply_releases_handle(self):
        self.setup_server()
        key = self.send().json()["prefill_id"]
        self.malformed = True
        self.assertEqual(self.send(CHAT, prefill_id=key).status_code, 502)
        self.assertEqual(self.closed, 1)
        self.assertEqual(self.send(CHAT, prefill_id=key).status_code, 404)

    def test_audio_requires_asr_and_settings_are_explicit(self):
        self.setup_server()
        self.assertEqual(self.send(content=[{"type": "input_audio"}]).status_code, 400)
        self.assertEqual(self.send(stream=True).status_code, 400)
        self.assertEqual(self.send(CHAT, prefill_id="pf_x", tools=[]).status_code, 400)
        self.assertFalse(self.calls)
