"""Unpaced benchmark of text prefill, seal latency and total request time."""

import argparse
import json
from statistics import median
from time import monotonic

from .config import SamplingParams
from .qwen4 import tokenizer
from .session import Session
from .transport import Engine


def measure(engine, ids, sampling, chunk):
    begin = monotonic()
    if chunk:
        with Session(engine=engine, sampling=sampling) as session:
            for i in range(0, len(ids) - 1, chunk):
                session.prefill(ids[i : min(len(ids) - 1, i + chunk)])
            seal = monotonic()
            session.generate(ids[-1:])
            meta = session.trace[-1]
            if meta["cached"] != (len(ids) - 1) // 4 * 4:
                raise RuntimeError("incomplete prefix reuse")
    else:
        seal = begin
        meta, _ = engine.run(ids, [], sampling.max_new_tokens)
        if meta["cached"]:
            raise RuntimeError("baseline reused cache")
    end = monotonic()
    if meta["prompt"] != len(ids) or meta["first"] is None:
        raise RuntimeError("incomplete generation or input mismatch")
    return {
        "cached_tokens": meta["cached"],
        "output_tokens": meta["generated"],
        "pre_seal_ms": (seal - begin) * 1000,
        "seal_to_first_ms": (meta["first"] - seal) * 1000,
        "total_ms": (end - begin) * 1000,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--endpoint")
    p.add_argument("--chunk-size", type=int, default=512)
    p.add_argument("--requests", type=int, default=3)
    p.add_argument(
        "--repeat", type=int, default=256, help="Number of synthetic input lines"
    )
    p.add_argument("--max-new-tokens", type=int, default=16)
    a = p.parse_args()
    if min(a.requests, a.repeat, a.chunk_size) < 1:
        p.error("requests, repeat and chunk-size must be positive")
    text = "".join(f"Sample {i} has value {i % 97}.\n" for i in range(a.repeat))
    text += "Return the first ten values in order."
    ids = tokenizer(a.model).apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    if len(ids) <= a.chunk_size:
        p.error("decrease chunk-size or increase repeat to measure multiple chunks")
    params = SamplingParams(max_new_tokens=a.max_new_tokens)
    engine = Engine(params, a.endpoint)
    batches = [0, a.chunk_size]
    rows = {n: [] for n in batches}
    try:
        for n in batches:
            measure(engine, ids, params, n)
        for i in range(a.requests):
            for n in batches if i % 2 == 0 else reversed(batches):
                rows[n].append(measure(engine, ids, params, n))
    finally:
        engine.client.close()
    report = {
        "input_tokens": len(ids),
        "chunk_size": a.chunk_size,
        "requests_per_mode": a.requests,
    }
    for n, values in rows.items():
        report["stream_median" if n else "full_median"] = {
            k: round(median(row[k] for row in values), 3) for k in values[0]
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
