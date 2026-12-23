"""Prime a replica with generated test cards, without reading any future video."""

import argparse
import base64
import json
from io import BytesIO
from time import monotonic

from PIL import Image, ImageDraw

from .audit import preload
from .config import SamplingParams
from .qwen4 import plan, tokenizer
from .transport import Engine
from .video import VideoWindow


def cards(width, height, frames):
    for index in range(frames):
        image = Image.new("RGB", (width, height), (28, 47, 61))
        x = index * width // frames
        ImageDraw.Draw(image).rectangle(
            (x, height // 4, min(width - 1, x + width // frames), height * 3 // 4),
            fill=(255, 220, 128),
        )
        buf = BytesIO()
        image.save(buf, "JPEG", quality=85)
        yield base64.b64encode(buf.getvalue()).decode("ascii")


def prime(engine, t, images):
    parts = plan(t, [600 + i * 0.48 for i in range(len(images))])
    with engine.session() as sid:
        ids, rest, cached = preload(engine, parts, images, 3, sid)
        meta, text = engine.run(ids, rest, 24, sid)
        if not text or meta["cached"] != cached or meta["prompt"] != cached + len(ids):
            raise ValueError("warmup did not resume the full prefix")
        return meta["first"] - meta["start"]


def prime_video(engine, tokenizer, frames):
    times = [i / 2 for i in range(len(frames))]
    window = VideoWindow(
        engine, tokenizer, times, monotonic(), "1", sampling=engine.sampling
    )
    for i, frame in enumerate(frames):
        window.append(i, times[i], frame)
    window.seal()
    text, row = window.consume()
    if not text or row["fallback"] or row["work"] != row["prompt"]:
        raise ValueError("Video warmup failed to reuse the prefix")
    final = row["trace"][-1]
    return final["first"] - final["start"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--native-video", action="store_true")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    args = p.parse_args()
    e = Engine(
        SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=24 if args.native_video else 128,
        )
    )
    t = tokenizer()
    images = list(cards(args.width, args.height, args.frames))
    for attempt in range(3):
        begin = monotonic()
        latency = (prime_video if args.native_video else prime)(e, t, images)
        elapsed = monotonic() - begin
        ready = latency <= 1 and elapsed < args.frames * 0.48
        print(
            json.dumps(
                {
                    "pass": attempt + 1,
                    "seal_to_first_s": round(latency, 4),
                    "elapsed": round(elapsed, 4),
                    "ready": ready,
                }
            )
        )
        if ready:
            break
    else:
        raise SystemExit("warmup did not meet latency budget")


if __name__ == "__main__":
    main()
