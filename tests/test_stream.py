import unittest
from contextlib import contextmanager
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

from streamsgl.live import LiveStream
from streamsgl.qwen4 import aligned, check_prefix
from streamsgl.verify import verify
from streamsgl.window import Window, choose_batch

SAMPLE = "the blue box moves right"


class Tokens:
    def apply_chat_template(self, messages, **kw):
        assert not kw["enable_thinking"]
        return (
            [1]
            + [2, 2, 2, 3, 4]
            * sum(p["type"] == "image" for p in messages[1]["content"])
            + [9, 10, 11, 12]
        )

    def convert_tokens_to_ids(self, token):
        return 4


class Runner:
    def __init__(self, fail=False):
        self.client = Mock()
        self.appended = Event()
        self.calls = []
        self.closed = False
        self.fail = fail
        self.position = 0

    @contextmanager
    def session(self):
        try:
            yield "one"
        finally:
            self.closed = True

    def run(self, ids, images, limit=0, sid=None):
        self.calls.append((ids, images, limit, sid))
        if not limit:
            self.appended.set()
        if self.fail and sid:
            raise RuntimeError("broken device")
        cached = self.position if sid else 0
        self.position = cached + len(ids)
        return {
            "prompt": self.position,
            "cached": cached,
            "elapsed": 0.1,
            "first": monotonic(),
            "stop": monotonic(),
            "generated": int(bool(limit)),
        }, SAMPLE if limit else ""


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.vis = patch("streamsgl.qwen4.visual_tokens", return_value=1)
        self.vis.start()
        self.addCleanup(self.vis.stop)

    def test_stream(self):
        for policy in ("1", "2", "adaptive", "priority", "full"):
            e = Runner()
            w = Window(e, Tokens(), [0.0, 0.5, 1.0], monotonic(), policy)
            for i in range(3):
                w.append(i, i * 0.5, i)
            w.seal()
            _, data = w.consume()
            self.assertIsNone(data["fallback"])
            self.assertEqual(data["work"], 20)
            self.assertEqual(
                [i for p, _, _, _ in e.calls for i in p],
                [1] + [2, 2, 2, 3, 4] * 3 + [9, 10, 11, 12],
            )
            self.assertEqual(
                [x for _, images, _, _ in e.calls for x in images], [0, 1, 2]
            )
            self.assertEqual(sum(bool(c[2]) for c in e.calls), 1)
            self.assertEqual(e.closed, policy != "full")

    def test_failure_replays_once(self):
        engine = Runner(True)
        w = Window(engine, Tokens(), [0.0], monotonic(), "1")
        w.append(0, 0, "frame")
        w.seal()
        _, row = w.consume()
        self.assertEqual(row["fallback"], "RuntimeError")
        self.assertTrue(engine.closed)
        self.assertIsNone(engine.calls[-1][-1])

    def test_boundaries(self):
        w = Window(Runner(), Tokens(), [0.0, 0.5], monotonic() + 60, "1")
        with self.assertRaises(ValueError):
            w.append(1, 0.5, 1)
        with self.assertRaises(ValueError):
            w.append(0, 0.5, 0)
        w.append(0, 0, 0)
        with self.assertRaises(ValueError):
            w.append(0, 0, 0)
        with self.assertRaises(ValueError):
            w.seal()
        w.append(1, 0.5, 1)
        with self.assertRaises(ValueError):
            w.seal()
        w.cancel()
        with self.assertRaises(ValueError):
            w.append(2, 1, 1)

    def test_policy(self):
        self.assertEqual(choose_batch("adaptive", 29, 30, 0.1, 0.3), 1)
        self.assertGreater(choose_batch("adaptive", 0, 30, 15, 0.3), 1)

    def test_live(self):
        e = Runner()
        with LiveStream(Tokens(), engine_factory=lambda: e, policy="1") as stream:
            stream.open([1, 1.5], monotonic())
            stream.append(0, 1, "a")
            self.assertTrue(e.appended.wait(1))
            self.assertEqual(e.calls[0][2], 0)
            stream.append(1, 1.5, "b")
            _, row = stream.seal().result(1)
            self.assertEqual(row["frames"], 2)
            self.assertIsNone(row["fallback"])
            e.client.close.assert_called_once()
            with self.assertRaises(RuntimeError):
                stream.seal()

    def test_tail(self):
        with LiveStream(Tokens(), engine_factory=Runner) as stream:
            stream.open([1, 1.5, 2], monotonic() + 10)
            stream.append(0, 1, "a")
            _, row = stream.end_of_stream().result(1)
            self.assertEqual(row["pts"], [1])
            self.assertEqual(row["fallback"], "eos_replay")
            self.assertEqual(row["cached"], 0)

    def test_alignment(self):
        for n in range(4, 8):
            ids, carry, size = aligned(
                [list(range(n)), [20, 21, 22, 23]], 0, 1, 0, ["frame"]
            )
            self.assertEqual(len(ids), size)
            self.assertEqual(carry, (-n) % 4)
            check_prefix({"prompt": size}, 0, size)
            with self.assertRaises(ValueError):
                check_prefix({"prompt": size + 1}, 0, size)

    def test_verify(self):
        row = {
            "trace": [
                {
                    "start": 1.6,
                    "stop": 1.7,
                    "generated": 0,
                    "prompt": 4,
                    "cached": 0,
                    "lo": 0,
                    "hi": 2,
                },
                {"start": 2.1, "first": 2.2, "stop": 2.4, "prompt": 6, "cached": 4},
            ],
            "frames": 2,
            "pts": [0, 0.5],
            "arrivals": [1.03, 1.55],
            "deadline": 2,
            "seal": 2.01,
            "visible": 2.5,
            "policy": "priority",
            "prompt": 6,
            "cached": 4,
            "work": 6,
            "prefilled": 4,
            "fallback": None,
            "first_s": 0.2,
            "valid_s": 0.5,
        }
        self.assertEqual(verify(row), 1)
        for change in (
            {"cached": 3},
            {"seal": 1.9},
            {"arrivals": [1, 1.61]},
            {"fallback": "retry"},
        ):
            with self.assertRaises(ValueError):
                verify(row | change)


class FrameworkTest(unittest.TestCase):
    def test_arbitrary_token_chunks(self):
        from streamsgl import SamplingParams, Session

        e = Runner()
        with Session(engine=e, sampling=SamplingParams(max_new_tokens=17)) as s:
            self.assertEqual(s.prefill([0, 1]), 0)
            self.assertEqual(s.prefill([2, 3, 4]), 4)
            self.assertEqual(s.prefill(range(5, 11)), 8)
            self.assertEqual(s.generate([11]), SAMPLE)
            self.assertEqual(s.trace[-1]["cached"], 8)
            with self.assertRaises(RuntimeError):
                s.prefill([12])
            with self.assertRaises(RuntimeError):
                s.generate([12])
        self.assertEqual(
            [item for chunk, *_ in e.calls for item in chunk], list(range(12))
        )
        self.assertEqual([record[2] for record in e.calls], [0, 0, 17])
        self.assertTrue(e.closed)

    def test_session_error(self):
        from streamsgl import Session

        e = Runner(fail=True)
        with Session(engine=e) as s:
            with self.assertRaises(ValueError):
                s.generate()
            with self.assertRaises(RuntimeError):
                s.prefill([1, 2, 3, 4])
            with self.assertRaises(RuntimeError):
                s.generate([1])
        self.assertTrue(e.closed)

    def test_task_hook(self):
        from streamsgl import SamplingParams, Task

        e = Runner()
        t = Tokens()
        render = Mock(side_effect=t.apply_chat_template)
        t.apply_chat_template = render
        with (
            patch("streamsgl.qwen4.visual_tokens", return_value=1),
            LiveStream(
                t,
                engine_factory=lambda: e,
                task=Task(
                    prompt="Count vehicles",
                    system="Follow the instructions.",
                    parse=lambda text, ts: len(ts),
                ),
                sampling=SamplingParams(max_new_tokens=4),
            ) as stream,
        ):
            stream.open([0.0], monotonic())
            stream.append(0, 0.0, "img")
            answer, row = stream.seal().result(1)
            self.assertEqual(answer, 1)
            self.assertIsNone(row["fallback"])
            self.assertEqual(e.calls[-1][2], 4)
            messages = render.call_args.args[0]
            self.assertEqual(messages[1]["content"][0]["text"], "Count vehicles")

    def test_generation_settings(self):
        from streamsgl import SamplingParams

        for invalid in (
            {"max_new_tokens": -1},
            {"temperature": -1},
            {"top_p": 0},
            {"temperature": float("nan")},
        ):
            with self.assertRaises(ValueError):
                SamplingParams(**invalid)
