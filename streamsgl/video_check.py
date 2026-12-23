"""CPU audit against the unmodified Qwen4 checkpoint video processor."""

import argparse
import json

import torch
from sglang.srt.multimodal.mrope_rope_index import get_rope_index
from torchvision.transforms.functional import pil_to_tensor
from transformers import AutoProcessor

from .config import setting
from .sglang_plugin.processor import encode_batch
from .video import VideoBatch, open_jpeg, video_plan, video_prompt
from .warmup import cards


def check(processor, width, height, n, step):
    tok = processor.tokenizer
    pad = tok.convert_tokens_to_ids("<|video_pad|>")

    def positions(ids, grid):
        return get_rope_index(
            spatial_merge_size=2,
            image_token_id=tok.convert_tokens_to_ids("<|image_pad|>"),
            video_token_id=pad,
            vision_start_token_id=tok.convert_tokens_to_ids("<|vision_start|>"),
            model_type="qwen4_exp",
            input_ids=torch.tensor([ids]),
            video_grid_thw=grid,
        )[0][:, 0, :]

    # An offset tests that timestamps never restart at zero on append.
    indices = [20 + 5 * i for i in range(n)]
    times = [i / 10 for i in indices]
    frames = list(cards(width, height, n))
    pixels = []
    for f in frames:
        with open_jpeg(f) as im:
            pixels.append(pil_to_tensor(im.convert("RGB")))
    reference = processor(
        input_ids=video_prompt(tok, times),
        videos=[torch.stack(pixels)],
        do_sample_frames=False,
        video_metadata=[
            {"fps": 10, "total_num_frames": indices[-1] + 1, "frames_indices": indices}
        ],
        return_tensors="pt",
    )
    target = reference.input_ids[0].tolist()
    expected_pos = positions(target, reference["video_grid_thw"])
    pieces = video_plan(tok, times)
    cursor = offset = pos = carry = 0
    for lo in range(0, n, step * 2):
        hi = min(n, lo + step * 2)
        batch = VideoBatch(frames[lo:hi], n)
        ids, carry, length = batch.aligned(pieces, lo // 2, (hi + 1) // 2, carry)
        expanded, _, data = encode_batch(processor.video_processor, batch, ids, pad)
        if (
            length % 4
            or expanded != target[cursor : cursor + length]
            or len(expanded) != length
        ):
            raise ValueError(f"Template or alignment drift at frame {lo}")
        values = data["pixel_values_videos"]
        if not torch.equal(
            values, reference["pixel_values_videos"][offset : offset + len(values)]
        ):
            raise ValueError(f"Visual tensor drift at frame {lo}")
        part = positions(expanded, data["video_grid_thw"]) + pos
        if not torch.equal(part, expected_pos[:, cursor : cursor + length]):
            raise ValueError(f"M-RoPE drift at frame {lo}")
        pos = part.max().item() + 1
        cursor += length
        offset += len(values)
    suffix = pieces[-1][carry:]
    if (
        target[cursor:] != suffix
        or len(reference["pixel_values_videos"]) != offset
        or not torch.equal(
            expected_pos[:, cursor:],
            torch.arange(pos, pos + len(suffix))[None, :].expand(3, -1),
        )
    ):
        raise ValueError("Suffix drift")
    return {
        "frames": n,
        "pairs_per_append": step,
        "input_tokens": len(target),
        "grid_thw": reference["video_grid_thw"].tolist()[0],
        "exact": True,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default=setting("MODEL"))
    args = cli.parse_args()
    processor = AutoProcessor.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True
    )
    for cfg in [
        (640, 352, 4, 1),
        (640, 352, 5, 1),
        (640, 352, 9, 3),
        (1280, 720, 30, 1),
    ]:
        print(json.dumps(check(processor, *cfg)), flush=True)
