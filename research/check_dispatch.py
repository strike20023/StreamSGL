"""Check the paper's encoder counts using the recorded token intervals."""

import csv
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def predict(spans, batch, layout, chunk_size=4096):
    """Return one count per visual chunk, assuming distinct keys and cache misses."""
    if batch < 1 or chunk_size < 1:
        raise ValueError("Batch and chunk size must be positive")
    if layout not in {"grouped", "filter", "split", "flat", "full"}:
        raise ValueError(layout)
    counts = []
    for i in range(0, len(spans), batch):
        current = spans[i : i + batch]
        start = spans[i - 1][2] if i else 0
        stop = current[-1][2]
        for lo in range(start, stop, chunk_size):
            hi = min(stop, lo + chunk_size)
            hits = sum(left < hi and right > lo for left, right, _ in current)
            if not hits:
                continue
            if layout in {"split", "flat"} or batch == 1:
                counts.append(hits)
            elif layout == "filter":
                # The chunk overlaps one object containing the whole current batch.
                counts.append(len(current))
            else:
                # A multi-span object in the history triggers the joint lookup.
                counts.append(i + len(current))
    return counts


def main():
    spans = [
        (int(row["start"]), int(row["end"]), int(row["prefix_length"]))
        for row in read("spans.csv")
    ]
    if len(spans) != 15 or any(
        not (spans[i - 1][2] if i else 0) <= a < b <= n
        for i, (a, b, n) in enumerate(spans)
    ):
        raise ValueError("Invalid ordered token intervals")
    batches = (2, 5, 6, 8, 15)
    layouts = ("grouped", "filter", "split")
    schedules = {(b, mode) for b in batches for mode in layouts}
    schedules.update({(15, "flat"), (15, "full")})
    expected = Counter(
        {
            (b, mode, mtp): n
            for b, mode in schedules
            for mtp, n in [("on", 4), ("off", 2)]
        }
    )
    observed = Counter()
    for row in read("dispatch.csv"):
        batch, layout = int(row["pairs_per_request"]), row["layout"]
        actual = list(map(int, row["encoder_counts"].split()))
        predicted = predict(spans, batch, layout)
        if predicted != actual:
            raise ValueError(f"{layout}, batch {batch}: {predicted} != {actual}")
        observed[batch, layout, row["mtp"]] += int(row["runs"])
    if observed != expected:
        raise ValueError("Unexpected coverage of schedules or MTP settings")
    print("Pairs/call   Grouped   Filter   Split")
    for b in batches:
        counts = [sum(predict(spans, b, m)) for m in layouts]
        print(f"{b:10d}{counts[0]:10d}{counts[1]:9d}{counts[2]:8d}")
    print(f"Matched {sum(observed.values())} runs across {len(schedules)} schedules.")


if __name__ == "__main__":
    main()
