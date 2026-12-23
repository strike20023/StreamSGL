"""CPU-only audit of the pinned image processor and SGLang image M-RoPE builder."""

import argparse
import base64
import functools
import io
import json
import operator
from types import SimpleNamespace

import torch
from PIL import Image
from transformers import AutoProcessor

from .config import setting
from .media import jpeg, samples
from .qwen4 import aligned, plan


def verify(path, offset, count):
    from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

    model = setting("MODEL")
    if not model:
        raise ValueError("Set STREAMSGL_MODEL to a trusted local checkpoint")
    proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    t = proc.tokenizer
    frames = list(samples(path, offset, count))
    parts = plan(t, [ts for ts, _, _ in frames])
    encoded = [jpeg(f) for _, _, f in frames]
    pixels = [
        Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB") for b in encoded
    ]
    pad = t.convert_tokens_to_ids("<|image_pad|>")
    builder = SimpleNamespace(
        model_type="qwen4_exp",
        _spatial_merge_size=2,
        _as_grid_batch=QwenVLImageProcessor._as_grid_batch,
    )

    def compute(ids, images):
        # The engine can use a legacy decode/encode path for media.
        if t.encode(t.decode(ids)) != ids:
            raise ValueError("tokenizer roundtrip changed ids")
        out = proc(input_ids=ids, images=images, return_tensors="pt")
        expanded = out["input_ids"][0].tolist()
        items = []
        cursor = 0
        for grid in out["image_grid_thw"]:
            start = expanded.index(pad, cursor)
            cursor = start + int(grid.prod()) // 4
            if expanded[start:cursor] != [pad] * (cursor - start):
                raise ValueError("discontinuous image")
            items.append(
                SimpleNamespace(
                    offsets=[(start, cursor - 1)],
                    is_image=lambda: True,
                    model_specific_data={"image_grid_thw": grid},
                )
            )
        positions, _ = (
            QwenVLImageProcessor._compute_image_only_mrope_positions_from_offsets(
                builder, len(expanded), items, torch.long, torch.device("cpu")
            )
        )
        return expanded, positions[:, 0, :], out["pixel_values"]

    whole, reference, values = compute(
        functools.reduce(operator.iadd, parts, []), pixels
    )
    for batch in (1, 3, 4, 29):
        carry = position = patch = 0
        joined = []
        chunks = []
        for lo in range(0, count, batch):
            hi = min(count, lo + batch)
            ids, carry, expected = aligned(parts, lo, hi, carry, encoded[lo:hi])
            expanded, pos, features = compute(ids, pixels[lo:hi])
            if len(expanded) != expected or not torch.equal(
                features, values[patch : patch + len(features)]
            ):
                raise ValueError("image preprocessing drift")
            patch += len(features)
            joined.extend(expanded)
            chunks.append(pos + position)
            position = int(chunks[-1].max()) + 1
        tail = parts[-1][carry:]
        chunks.append(torch.arange(position, position + len(tail)).expand(3, -1))
        if (
            patch != len(values)
            or joined + tail != whole
            or not torch.equal(torch.cat(chunks, 1), reference)
        ):
            raise ValueError("expanded input or position mismatch")
        print(
            json.dumps(
                {
                    "frames": count,
                    "batch": batch,
                    "prompt": len(whole),
                    "pixels_ids_mrope": True,
                }
            )
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--offset", type=float, default=100.0)
    p.add_argument("--frames", type=int, default=30)
    a = p.parse_args()
    verify(a.video, a.offset, a.frames)


if __name__ == "__main__":
    main()
