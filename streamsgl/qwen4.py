"""Qwen4 chat rendering, visual token expansion and sparse attention alignment."""

import itertools
import math

from .config import Task, setting


def tokenizer(model=None):
    from transformers import AutoTokenizer

    model = model or setting("MODEL")
    if not model:
        raise ValueError(
            "Set STREAMSGL_MODEL or pass --model pointing to a trusted local Qwen4 checkpoint"
        )
    return AutoTokenizer.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )


def plan(tokenizer, times, task=Task()):
    prompt = task.prompt(times) if callable(task.prompt) else task.prompt
    content = [{"type": "text", "text": prompt}]
    for i, ts in enumerate(times):
        content.extend([{"type": "text", "text": task.label(i, ts)}, {"type": "image"}])
    ids = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": task.system},
            {"role": "user", "content": content},
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )
    end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    cuts = [0] + [i + 1 for i, token in enumerate(ids) if token == end] + [len(ids)]
    if len(cuts) != len(times) + 2 or cuts[-1] <= cuts[-2]:
        raise ValueError("unexpected Qwen4 image boundaries")
    return [ids[a:b] for a, b in itertools.pairwise(cuts)]


def visual_tokens(image):
    # Mirror the pinned Qwen4 16x16 patch, 2x2 spatial merge and min/max area.
    # Read JPEG metadata only. The actual expanded length is checked before resume.
    import base64
    import io

    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(image))) as img:
        w, h = img.size
    nw, nh = round(w / 32), round(h / 32)
    if nw * nh < 64:
        scale = math.sqrt(65536 / (w * h))
        nw, nh = math.ceil(w * scale / 32), math.ceil(h * scale / 32)
    if nw * nh > 16384:
        raise ValueError("image exceeds Qwen4 visual token budget")
    return nw * nh


def aligned(pieces, start, end, carry, images):
    """Keep QSA prefix lengths divisible by four, without padding the prompt.

    Borrow at most 3 *existing* text/control IDs. No future image is needed.
    Each image replaces exactly one placeholder in the unexpanded input.
    """
    ids = [tok for part in pieces[start:end] for tok in part][carry:]
    expanded = len(ids) + sum(visual_tokens(img) - 1 for img in images)
    take = (-expanded) % 4
    if take >= len(pieces[end]):
        raise ValueError("insufficient boundary text")
    return ids + pieces[end][:take], take, expanded + take


def check_prefix(stats, previous, expected):
    n = stats["prompt"]
    if n != previous + expected or n % 4:
        raise ValueError(f"unsafe QSA prefix {n}, expected {previous + expected}")
