"""A single producer pushes sampled JPEG events. Each seal returns a Future."""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from time import monotonic

from .config import SamplingParams, Task
from .window import Window


class LiveStream:
    window_class = Window

    def __init__(
        self,
        tokenizer,
        *,
        policy="priority",
        sampling=SamplingParams(),
        task=Task(),
        endpoint=None,
        engine_factory=None,
        on_result=None,
    ):
        if engine_factory is None:
            from .transport import Engine

            engine_factory = partial(Engine, sampling, endpoint)
        self.sampling = sampling
        self.task_spec = task
        self.factory = engine_factory
        self.on_result = on_result
        self.index = 0
        self.pending = []
        self.policy = policy
        self.tokenizer = tokenizer
        self.current = self.previous = None
        self.pool = ThreadPoolExecutor(max_workers=3)

    @classmethod
    def from_pretrained(cls, model=None, **kwargs):
        from .qwen4 import tokenizer

        return cls(tokenizer(model), **kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.current is not None:
            self.current.cancel()
        self.pool.shutdown()

    def _start(self, times, deadline, policy, origin=None):
        index = self.index
        win = self.window_class(
            self.factory(),
            self.tokenizer,
            times,
            deadline,
            policy,
            previous=self.previous,
            sampling=self.sampling,
            task=self.task_spec,
        )

        def finish():
            try:
                obj, row = win.consume()
                row["pts"] = win.times
                row["index"] = index
                if origin:
                    row["fallback"] = origin
                if self.on_result:
                    self.on_result(win, obj, row)
                return obj, row
            finally:
                win.engine.client.close()

        self.current = win
        self.task = self.pool.submit(finish)

    def open(self, times, deadline):
        """times are planned media seconds, deadline is the local monotonic seal time."""
        if self.current is not None:
            raise RuntimeError("seal or cancel the previous window first")
        if not math.isfinite(deadline):
            raise ValueError("invalid deadline")
        self.pending = [f for f in self.pending if not f.done()]
        if len(self.pending) >= 3:
            raise BufferError("stream backlog exceeds worker capacity")
        self._start(list(times), deadline, self.policy)

    def append(self, index, pts, jpeg_base64):
        if self.current is None:
            raise RuntimeError("no open window")
        self.current.append(index, pts, jpeg_base64)

    def cancel(self):
        if self.current is not None:
            self.current.cancel()
            self.current = None

    def seal(self):
        if self.current is None:
            raise RuntimeError("no open window")
        self.current.seal()
        self.current = None
        self.index += 1
        self.pending.append(self.task)
        self.previous = self.task
        return self.task

    def end_of_stream(self):
        """Explicit EOS only. A shorter header invalidates the original prefix."""
        win = self.current
        if not win or not win.frames:
            raise ValueError("no frames")
        now = monotonic()
        if len(win.frames) == len(win.times) and now >= win.deadline:
            return self.seal()
        self.cancel()
        self._start(win.times[: len(win.frames)], now, "full", origin="eos_replay")
        for i, (_, encoded) in enumerate(win.frames):
            self.append(i, win.times[i], encoded)
        return self.seal()
