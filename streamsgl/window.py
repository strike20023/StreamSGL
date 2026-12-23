"""A window owns exactly one append-only session, including during idle periods."""

import itertools
import math
from concurrent.futures import Future
from concurrent.futures import wait as wait_for
from queue import Empty, Queue
from time import monotonic

from .config import SamplingParams, Task
from .qwen4 import aligned, plan
from .session import Session


def choose_batch(policy, done, count, slack, seconds_per_frame):
    if policy not in ("adaptive", "priority"):
        return min(count - done, int(policy))
    pending = count - done
    room = slack - pending * seconds_per_frame
    if pending <= 3 or slack < 1.6:
        return 1
    if room < 0.4:
        return min(5, pending)
    return min(3 if pending > 8 else 2, pending)


class Window:
    """Producer calls append then seal. A bounded executor runs consume concurrently."""

    stride = 1
    build_plan = staticmethod(plan)

    def __init__(
        self,
        engine,
        tokenizer,
        times,
        deadline,
        policy,
        sampling=SamplingParams(),
        previous=None,
        task=Task(),
    ):
        if (
            not times
            or not all(map(math.isfinite, times))
            or any(a >= b for a, b in itertools.pairwise(times))
        ):
            raise ValueError("strict frame order required")
        if policy not in ("adaptive", "full", "priority") and int(policy) < 1:
            raise ValueError("invalid batch size")
        self.times = list(times)
        self.deadline = deadline
        self.engine = engine
        self.tokenizer = tokenizer
        self.policy = policy
        self.previous = previous
        self.sampling = sampling
        self.task = task
        self.frames = []
        self.trace = []
        self.queue = Queue()
        self.sealed = Future()
        self.pieces = self.build_plan(tokenizer, self.times, task)

    def append(self, index, pts, encoded):
        if self.sealed.done() or index != len(self.frames) or index >= len(self.times):
            raise ValueError("late or non-contiguous frame")
        if not math.isfinite(pts) or abs(pts - self.times[index]) > 0.00051:
            raise ValueError("unexpected presentation time")
        self.frames.append((monotonic(), encoded))
        if (index + 1) % self.stride == 0 or index + 1 == len(self.times):
            self.queue.put(index // self.stride)

    def seal(self):
        if len(self.frames) != len(self.times):
            raise ValueError("incomplete input")
        if monotonic() < self.deadline:
            raise ValueError("early seal")
        self.sealed.set_result(monotonic())

    def cancel(self):
        if not self.sealed.done():
            self.sealed.cancel()
            self.queue.put(None)

    def _batch(self, lo, hi):
        return [img for _, img in self.frames[lo:hi]]

    def _align(self, batch, done, end, carry):
        return aligned(self.pieces, done, end, carry, batch)

    def _stream(self, session):
        done = 0
        carry = 0
        per_frame = 0.3
        count = len(self.pieces) - 1
        # Give the earlier decode a bounded head start. The producer keeps
        # accepting frames. Fall back to bulk prefill when slack runs low.
        if self.policy == "priority" and self.previous is not None:
            budget = max(
                0.0, min(4.5, self.deadline - monotonic() - 0.3 * count - 0.65)
            )
            wait_for([self.previous], timeout=budget)
        while done < count:
            first = self.queue.get(timeout=120)
            if first is None:
                raise RuntimeError("window cancelled")
            if first != done:
                raise RuntimeError("sequence gap")
            end = done + 1
            target = choose_batch(
                self.policy, done, count, self.deadline - monotonic(), per_frame
            )
            if self.policy == "priority" and self.queue.qsize() >= 2:
                target = min(4, 1 + self.queue.qsize(), count - done)
            if self.stride == 2 and self.policy in ("adaptive", "priority"):
                # A full temporal patch is already available. Never wait for another.
                target = min(4, 1 + self.queue.qsize(), count - done)
            while end - done < target:
                wait = max(0.0, self.deadline - monotonic() - 0.55)
                if self.policy in ("adaptive", "priority"):
                    wait = min(
                        wait,
                        max(
                            0.0, self.frames[done * self.stride][0] + 1.1 - monotonic()
                        ),
                    )
                try:
                    item = self.queue.get(timeout=wait)
                except Empty:
                    break
                if item is None:
                    raise RuntimeError("window cancelled")
                end += 1
            lo, hi = done * self.stride, min(end * self.stride, len(self.times))
            batch = self._batch(lo, hi)
            ids, carry, expected = self._align(batch, done, end, carry)
            stats = session._commit(ids, batch, expected)
            stats.update(lo=lo, hi=hi)
            self.trace.append(stats)
            per_frame = 0.6 * per_frame + 0.4 * stats["elapsed"] / (end - done)
            done = end
        self.sealed.result(120)
        text = session.generate(self.pieces[-1][carry:])
        return session.trace[-1], text

    def _full(self):
        self.sealed.result(120)
        return self.engine.run(
            [tok for part in self.pieces for tok in part],
            self._batch(0, len(self.times)),
            self.sampling.max_new_tokens,
        )

    def consume(self):
        fallback = None
        stats = None
        try:
            if self.policy == "full":
                stats, text = self._full()
            else:
                with Session(engine=self.engine, sampling=self.sampling) as session:
                    stats, text = self._stream(session)
            obj = self.task.parse(text, self.times)
        except Exception as exc:
            if self.sealed.cancelled():
                raise
            if stats:
                self.trace.append(stats)
            fallback = type(exc).__name__
            stats, text = self._full()
            obj = self.task.parse(text, self.times)
        self.trace.append(stats)
        visible = monotonic()
        if not stats["first"]:
            raise ValueError("missing first token")
        return obj, {
            "policy": self.policy,
            "modality": "video" if self.stride == 2 else "images",
            "frames": len(self.frames),
            "deadline": self.deadline,
            "arrivals": [t for t, _ in self.frames],
            "seal": self.sealed.result(),
            "visible": visible,
            "first_s": stats["first"] - self.deadline,
            "valid_s": visible - self.deadline,
            "last_to_first_s": stats["first"] - self.frames[-1][0],
            "prompt": stats["prompt"],
            "output": stats["generated"],
            "cached": stats["cached"],
            "work": sum(s["prompt"] - s["cached"] for s in self.trace),
            "prefilled": max(
                (s["prompt"] for s in self.trace if s["stop"] <= self.deadline),
                default=0,
            ),
            "fallback": fallback,
            "trace": self.trace,
        }
