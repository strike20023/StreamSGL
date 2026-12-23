"""Check end-to-end media ordering and conditional continuation likelihood."""

import argparse
import base64
import io
import json
import re
from contextlib import nullcontext
from math import exp

from PIL import Image, ImageDraw, ImageFont

from .config import Task
from .media import jpeg, samples
from .qwen4 import aligned, check_prefix, plan, tokenizer
from .transport import Engine
from .video import VideoBatch, video_plan


def render(number):
    img = Image.new("RGB", (512, 320), "white")
    ImageDraw.Draw(img).text(
        (256, 160),
        f"{number}",
        fill="black",
        anchor="mm",
        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 135),
    )
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def preload(e, parts, images, batch, sid, *, native_video=False):
    whole = [x for part in parts for x in part]
    if not sid:
        return whole, VideoBatch(images, len(images)) if native_video else images, 0
    sent = []
    last = carry = 0
    for i in range(0, len(parts) - 1, batch):
        end = min(i + batch, len(parts) - 1)
        if native_video:
            section = VideoBatch(images[2 * i : 2 * end], len(images))
            ids, carry, expected = section.aligned(parts, i, end, carry)
        else:
            section = images[i:end]
            ids, carry, expected = aligned(parts, i, end, carry, section)
        sent += ids
        meta, _ = e.run(ids, section, sid=sid)
        check_prefix(meta, last, expected)
        if meta["cached"] != last:
            raise ValueError("cache miss")
        last = meta["prompt"]
    suffix = parts[-1][carry:]
    if sent + suffix != whole:
        raise ValueError("prompt changed")
    return suffix, [], last


def order(e, t, *, native_video=False):
    numbers = [413, 865, 729, 256, 918, 370]
    parts = (video_plan if native_video else plan)(
        t,
        [i * 0.5 for i in range(len(numbers) * (2 if native_video else 1))],
        Task(
            system="Read the large number in each image carefully.",
            prompt="Return only the six 3-digit numbers in order of appearance, separated by spaces.",
        ),
    )
    checks = []
    for target in (numbers, numbers[::-1]):
        images = [render(n) for n in target]
        if native_video:
            # One distinct code per temporal patch.
            images = [x for x in images for _ in range(2)]
        for batch in (0, 1, 3):
            with e.session() if batch else nullcontext() as sid:
                ids, imgs, cached = preload(
                    e, parts, images, batch, sid, native_video=native_video
                )
                stats, text = e.run(ids, imgs, 64, sid)
                correct = [int(n) for n in re.findall(r"\d+", text)] == target
                checks.append(correct and cached == stats["cached"])
                print(
                    json.dumps(
                        {
                            "test": "order",
                            "reverse": target != numbers,
                            "batch": batch,
                            "ok": checks[-1],
                            "prompt": stats["prompt"],
                            "cached": cached,
                        }
                    )
                )
    return all(checks)


def likelihood(e, t, path, offset, count, *, native_video=False):
    frames = list(samples(path, offset, count, exact=native_video))
    parts = (video_plan if native_video else plan)(t, [pts for pts, _, _ in frames])
    images = [jpeg(frame) for _, _, frame in frames]
    full_ids, media, _ = preload(e, parts, images, 0, None, native_video=native_video)
    full, answer = e.run(full_ids, media, 96)
    continuation = t.encode(answer)[:64]
    # This SGLang revision suppresses input_logprobs on session requests.
    # Compare output distributions on identical, forced text prefixes instead.
    for position in (0, 24, 48):
        if position > len(continuation):
            break
        reference = None
        for b in (0, 0, len(parts) - 1, 1, 3) if native_video else (0, 0, 1, 3):
            with e.session() if b else nullcontext() as sid:
                ids, imgs, cached = preload(
                    e, parts, images, b, sid, native_video=native_video
                )
                stats, _ = e.run(
                    ids + continuation[:position], imgs, 1, sid, score=True
                )
                if (
                    stats["prompt"] != full["prompt"] + position
                    or stats["cached"] != cached
                ):
                    raise ValueError("misaligned continuation")
                probs = {token: exp(lp) for token, lp in stats["top"]}
                if reference is None:
                    reference = probs
                print(
                    json.dumps(
                        {
                            "test": "forced",
                            "frames": count,
                            "batch": b,
                            "position": position,
                            "same_top1": max(probs, key=probs.get)
                            == max(reference, key=reference.get),
                            "top5_l1": sum(
                                abs(probs.get(k, 0) - reference.get(k, 0))
                                for k in probs.keys() | reference.keys()
                            ),
                        }
                    ),
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video")
    p.add_argument("--native-video", action="store_true")
    p.add_argument("--offset", type=float, default=100)
    p.add_argument("--frames", type=int, default=30)
    args = p.parse_args()
    eng = Engine()
    tok = tokenizer()
    if args.video:
        likelihood(
            eng,
            tok,
            args.video,
            args.offset,
            args.frames,
            native_video=args.native_video,
        )
    else:
        raise SystemExit(0 if order(eng, tok, native_video=args.native_video) else 1)


if __name__ == "__main__":
    main()
