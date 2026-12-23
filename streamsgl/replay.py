"""1x causal playback. The producer never waits for the previous window to decode."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep

from .config import SamplingParams, Task
from .live import LiveStream
from .qwen4 import tokenizer
from .verify import compare, load, stats
from .video import NativeVideoStream


def until(t):
    sleep(max(0, t - monotonic()))


def replay(
    t,
    path,
    offset,
    windows,
    count,
    policy,
    folder=None,
    save=False,
    sampling=SamplingParams(),
    *,
    task=Task(),
    endpoint=None,
    fps=2,
    width=640,
    height=352,
    verbose=False,
    native_video=False,
):
    if windows < 1 or count < 1 or fps <= 0 or width <= 0 or height <= 0 or offset < 0:
        raise ValueError("invalid stream dimensions or timing")
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
    pending = []
    from .media import jpeg, samples
    from .warmup import cards

    if path is None:
        frames = (
            (
                (offset + i / fps if native_video else round(offset + i / fps, 3)),
                1 / fps,
                img,
            )
            for i, img in enumerate(cards(width, height, count * windows))
        )
    else:
        frames = samples(path, offset, windows * count, fps, exact=native_video)

    def finish(window, observation, row):
        if folder is None:
            print(
                observation
                if isinstance(observation, str)
                else json.dumps(observation, ensure_ascii=False),
                flush=True,
            )
            return
        index = row["index"]
        digest = hashlib.sha256(json.dumps(window.pieces).encode())
        for _, image in window.frames:
            digest.update(b"\0")
            digest.update(image.encode("ascii"))
        row["input_sha256"] = digest.hexdigest()
        if save:
            output = folder / f"output-{index:04d}.json"
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(observation, ensure_ascii=False))
            tmp.replace(output)
            row["published_s"] = monotonic() - row["deadline"]
        row["sampling"] = asdict(sampling)
        dest = folder / f"trace-{index:04d}.json"
        dest.write_text(json.dumps(row))
        if verbose:
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("trace", "arrivals", "pts")
                    }
                ),
                flush=True,
            )

    cls = NativeVideoStream if native_video else LiveStream
    with cls(
        t,
        policy=policy,
        sampling=sampling,
        task=task,
        endpoint=endpoint,
        on_result=finish,
    ) as stream:
        for i, (pts, step, frame) in enumerate(frames):
            if not i:
                start = monotonic()
                base = pts
            idx = i % count
            release = start + (pts - base)
            until(release)
            if not idx:
                # Keep fractional CFR rates (e.g. 30000/1001) until the checkpoint
                # rounds each timestamp. Rounding twice can move a midpoint.
                times = [pts + j * step for j in range(count)]
                if not native_video:
                    times = [round(ts, 3) for ts in times]
                deadline = release + count * step
                stream.open(times, deadline)
            stream.append(idx, pts, jpeg(frame) if path else frame)
            if idx + 1 == count:
                until(deadline)
                pending.append(stream.seal())
                for future in pending[-4:]:
                    if future.done():
                        future.result()
        rows = [f.result()[1] for f in pending]
    if len(rows) != windows:
        raise RuntimeError("missing windows")
    if folder:
        (folder / "summary.json").write_text(
            json.dumps(dict(n=len(rows), **stats(rows)), indent=2)
        )
    return rows


def main(benchmark=False):
    p = argparse.ArgumentParser(
        description="Paced Qwen4 frame inference. Without --video use synthetic images."
    )
    p.add_argument("--video", type=Path)
    p.add_argument(
        "--native-video",
        action="store_true",
        help="Pair sampled frames as Qwen4 video. Numeric policy counts temporal patches.",
    )
    p.add_argument(
        "--model", help="Trusted local checkpoint for tokenization (STREAMSGL_MODEL)"
    )
    p.add_argument("--endpoint", help="SGLang native endpoint (STREAMSGL_ENDPOINT)")
    p.add_argument("--offset", type=float, default=0)
    p.add_argument("--windows", type=int, default=3 if benchmark else 1)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--width", type=int, default=640, help="Synthetic image width")
    p.add_argument("--height", type=int, default=352, help="Synthetic image height")
    p.add_argument("--prompt", default=Task().prompt)
    p.add_argument("--system", default=Task().system)
    p.add_argument("--max-new-tokens", type=int, default=64 if benchmark else 128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument(
        "--policy",
        default="priority",
        help="priority, adaptive, positive batch size, or full (generate only)",
    )
    if benchmark:
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    if a.policy not in ("priority", "adaptive", "full") and not (
        a.policy.isdecimal() and int(a.policy) > 0
    ):
        p.error("unknown policy")
    if benchmark and (a.frames < 2 or a.policy == "full"):
        p.error("benchmark requires at least two frames and an incremental policy")
    if a.video and not a.video.is_file():
        p.error("missing video")
    t = tokenizer(a.model)
    sampling = SamplingParams(a.max_new_tokens, a.temperature, a.top_p)
    if benchmark:
        a.out.mkdir(parents=True, exist_ok=False)
    for method in ("full", a.policy) if benchmark else (a.policy,):
        replay(
            t,
            a.video,
            a.offset,
            a.windows,
            a.frames,
            method,
            a.out / method if benchmark else None,
            sampling=sampling,
            task=Task(prompt=a.prompt, system=a.system),
            endpoint=a.endpoint,
            fps=a.fps,
            native_video=a.native_video,
            width=a.width,
            height=a.height,
            verbose=getattr(a, "verbose", False),
        )
    if benchmark:
        result = compare(load(a.out / a.policy), load(a.out / "full"))
        result["config"] = {
            "backend": "qwen4",
            "modality": "video" if a.native_video else "images",
            "source": "video" if a.video else "synthetic",
            "policy": a.policy,
            "frames": a.frames,
            "fps": a.fps,
            "sampling": asdict(sampling),
        }
        if not a.video:
            result["config"].update(width=a.width, height=a.height)
        report = json.dumps(result, indent=2)
        (a.out / "comparison.json").write_text(report + "\n")
        print(report)


if __name__ == "__main__":
    main()
