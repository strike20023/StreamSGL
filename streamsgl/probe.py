"""Isolated kernel/session checks; intentionally unpaced, never published as online."""

import argparse
import json
from pathlib import Path

from .config import SamplingParams
from .media import jpeg, samples
from .qwen4 import aligned, check_prefix, plan, tokenizer
from .transport import Engine


def probe(t, path, offset, count, batches, limit, score, sampling=None):
    frames = list(samples(path, offset, count))
    times = [pts for pts, _, _ in frames]
    images = [jpeg(f) for _, _, f in frames]
    pieces = plan(t, times)
    engine = Engine(sampling)

    def report(name, stats, text):
        if stats["first"]:
            stats["ttft"] = round(stats["first"] - stats["start"], 5)
        print(json.dumps(dict(method=name, frames=count, **stats)), flush=True)

    full, text = engine.run(
        [tok for part in pieces for tok in part], images, limit, score=score
    )
    report("full", full, text)
    for batch in batches:
        with engine.session() as sid:
            last = carry = 0
            for i in range(0, count, batch):
                ids, carry, expected = aligned(
                    pieces, i, min(count, i + batch), carry, images[i : i + batch]
                )
                stats, _ = engine.run(
                    ids,
                    images[i : i + batch],
                    sid=sid,
                )
                report(f"append-{batch}", stats, "")
                check_prefix(stats, last, expected)
                last = stats["prompt"]
            tail, out = engine.run(pieces[-1][carry:], [], limit, sid, score)
            tail["identical"] = text == out
            report(f"seal-{batch}", tail, out)
            if tail["prompt"] != full["prompt"]:
                raise ValueError("token count mismatch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--offset", type=float, default=10)
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--batches", type=int, nargs="+", default=[1])
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    probe(
        tokenizer(),
        a.video,
        a.offset,
        a.frames,
        a.batches,
        a.limit,
        a.score,
        SamplingParams(temperature=a.temperature, top_p=a.top_p),
    )


if __name__ == "__main__":
    main()
