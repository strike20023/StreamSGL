"""Audit complete replays and compare identical samples. Never read generated prose."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(row):
    trace, arrivals = row["trace"], row["arrivals"]
    n, pts = row["frames"], row["pts"]
    require(n == len(pts) == len(arrivals) and n > 1, "missing frames")
    step = (pts[-1] - pts[0]) / (n - 1)
    start = row["deadline"] - n * step
    require(
        step > 0 and all(t >= start + i * step - 0.002 for i, t in enumerate(arrivals)),
        "early arrival",
    )
    require(row["seal"] >= max(row["deadline"], *arrivals), "early seal")
    require(not row["fallback"], "fallback window")
    prev = cursor = 0
    for chunk in trace[:-1]:
        hi = chunk["hi"]
        require(cursor == chunk["lo"] < hi <= n, "frame gap")
        if row.get("modality") == "video":
            require(
                cursor % 2 == 0 and (hi % 2 == 0 or hi == n), "split temporal patch"
            )
        require(chunk["start"] >= max(arrivals[cursor:hi]), "future image")
        require(
            chunk["stop"] >= chunk["start"] and chunk["generated"] == 0,
            "invalid append",
        )
        require(
            chunk["cached"] == prev
            and chunk["prompt"] > prev
            and chunk["prompt"] % 4 == 0,
            "invalid prefix",
        )
        prev, cursor = chunk["prompt"], hi
    seal = trace[-1]
    require((cursor == 0 if row["policy"] == "full" else cursor == n), "missing append")
    require(prev == seal["cached"] == row["cached"], "missed cache")
    require(row["work"] == row["prompt"] == seal["prompt"] > prev, "recomputation")
    require(
        row["seal"] <= seal["start"] <= seal["first"] <= seal["stop"] <= row["visible"],
        "invalid generation",
    )
    require(
        abs(row["first_s"] - (seal["first"] - row["deadline"])) < 1e-6
        and abs(row["valid_s"] - (row["visible"] - row["deadline"])) < 1e-6,
        "inconsistent metric",
    )
    require(
        row["prefilled"]
        == max(
            (c["prompt"] for c in trace[:-1] if c["stop"] <= row["deadline"]), default=0
        ),
        "invalid prefill counter",
    )
    return start


def load(folder):
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("trace-*.json"))]
    require(len(rows) == summary["n"] and len(rows) > 0, "incomplete replay")
    for i, row in enumerate(rows):
        require(row["index"] == i, "missing window")
        start = verify(row)
        if i:
            require(abs(start - rows[i - 1]["deadline"]) < 0.003, "playback drift")
    return rows


def stats(rows):
    result = {
        "windows": len(rows),
        "fallback": sum(bool(r["fallback"]) for r in rows),
        "input_tokens_mean": round(mean(r["prompt"] for r in rows), 1),
        "output_tokens_mean": round(mean(r["output"] for r in rows), 1),
        "prefilled_fraction": round(
            sum(r["prefilled"] for r in rows) / sum(r["prompt"] for r in rows), 6
        ),
        "work_ratio": sum(r["work"] for r in rows) / sum(r["prompt"] for r in rows),
        "mean_decode_tps": round(
            mean(
                (r["output"] - 1) / (r["trace"][-1]["stop"] - r["trace"][-1]["first"])
                for r in rows
                if r["output"] > 1 and r["trace"][-1]["stop"] > r["trace"][-1]["first"]
            ),
            2,
        )
        if any(
            r["output"] > 1 and r["trace"][-1]["stop"] > r["trace"][-1]["first"]
            for r in rows
        )
        else None,
    }
    result["cached_fraction"] = round(
        sum(r["cached"] for r in rows) / sum(r["prompt"] for r in rows), 6
    )
    fields = ["first_s", "valid_s", "last_to_first_s"]
    if all("published_s" in r for r in rows):
        fields.append("published_s")
    for field in fields:
        values = sorted(r[field] for r in rows)
        result[{"first_s": "ttft_s", "valid_s": "completion_s"}.get(field, field)] = {
            q: round(values[math.ceil(len(values) * p) - 1], 4)
            for q, p in (("p50", 0.5), ("p95", 0.95), ("max", 1))
        }
    return result


def compare(stream, base):
    require(0 < len(base) <= len(stream), "expected one baseline per paired window")
    keys = ["pts", "frames", "prompt", "input_sha256"]
    for a, b in zip(stream[: len(base)], base, strict=True):
        require(
            a["policy"] != "full" and b["policy"] == "full",
            "expected incremental vs full",
        )
        require(
            a.get("modality", "images") == b.get("modality", "images")
            and all(a[k] == b[k] for k in keys)
            and a.get("sampling", "greedy") == b.get("sampling", "greedy"),
            "unmatched inputs or sampling",
        )
    inc = stats(stream[: len(base)])
    full = stats(base)
    return {
        "paired_stream": inc,
        "paired_full": full,
        "ttft_p95_speedup": round(full["ttft_s"]["p95"] / inc["ttft_s"]["p95"], 2)
        if inc["ttft_s"]["p95"]
        else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stream", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    stream = load(args.stream)
    result = {"all": stats(stream)}
    if args.baseline:
        result.update(compare(stream, load(args.baseline)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
