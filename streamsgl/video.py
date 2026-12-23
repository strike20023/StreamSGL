"""One Qwen4 video per window. Only completed temporal patches can enter KV."""

import base64
import itertools
import math
from dataclasses import dataclass
from io import BytesIO

from PIL import Image

from .config import Task
from .live import LiveStream
from .window import Window


def video_prompt(tokenizer, times, task=Task(), *, followup=()):
    prompt = task.prompt(times) if callable(task.prompt) else task.prompt
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": task.system},
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, {"type": "video"}],
            },
            *followup,
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=False,
    )


def video_plan(tokenizer, times, task=Task(), *, followup=()):
    """Mirror Qwen4VLProcessor.replace_video_token including the outer delimiters."""
    if (
        not 1 <= len(times) <= 768
        or times[0] < 0
        or not all(map(math.isfinite, times))
        or any(a >= b for a, b in itertools.pairwise(times))
    ):
        raise ValueError("Expected 1 to 768 increasing nonnegative timestamps")
    ids = video_prompt(tokenizer, times, task, followup=followup)
    pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    if ids.count(pad) != 1:
        raise ValueError("Expected exactly one video placeholder")
    index = ids.index(pad)
    pieces = []
    for i in range(0, len(times), 2):
        mid = (times[i] + times[min(i + 1, len(times) - 1)]) / 2
        part = tokenizer.tokenize_segment(
            f"<{mid:.1f} seconds><|vision_start|><|video_pad|><|vision_end|>",
            allow_special=True,
        )
        if part.count(pad) != 1 or part.index(pad) < 3:
            raise ValueError("Invalid video timestamp boundary")
        pieces.append(list(part))
    pieces[0][:0] = ids[:index]
    pieces.append(ids[index + 1 :])
    return pieces


def video_size(count, height, width):
    """Pinned Qwen4 video smart_resize, in pixels, using the *whole* clip budget."""
    if (
        not 1 <= count <= 768
        or min(height, width) < 1
        or max(height, width) > 200 * min(height, width)
    ):
        raise ValueError("Unsupported video length or aspect ratio")
    count = max(count, 2)
    if min(height, width) < 32:
        scale = 32 / min(height, width)
        height, width = int(height * scale), int(width * scale)
    h, w = round(height / 32) * 32, round(width / 32) * 32
    pixels = round(count / 2) * 2 * h * w
    if pixels > 25165824:
        ratio = math.sqrt(count * height * width / 25165824)
        h, w = (max(1, math.floor(x / ratio / 32)) * 32 for x in (height, width))
    elif pixels < 4096:
        ratio = math.sqrt(4096 / (count * height * width))
        h, w = (math.ceil(x * ratio / 32) * 32 for x in (height, width))
    return h, w


def open_jpeg(data):
    if not isinstance(data, str) or len(data) > 16 * 1024**2:
        raise ValueError("Invalid JPEG payload")
    image = Image.open(BytesIO(base64.b64decode(data, validate=True)))
    if image.format != "JPEG" or image.width * image.height > 16777216:
        image.close()
        raise ValueError("Expected JPEG up to 16 MP")
    return image


@dataclass(frozen=True)
class VideoBatch:
    frames: list[str]
    total: int

    # Retain the v1 wire marker for existing native workers.
    MARKER = "preludelm-video-v1:"

    def payload(self):
        # SGLang accepts strings or schema-checked URLs. Base64 JPEGs never
        # contain commas. One string corresponds to one logical video.
        return [f"{self.MARKER}{self.total}:" + ",".join(self.frames)]

    @classmethod
    def unpack(cls, payload):
        total, frames = payload.removeprefix(cls.MARKER).split(":", 1)
        return cls(frames.split(","), int(total))

    def size(self):
        with open_jpeg(self.frames[0]) as image:
            return video_size(self.total, image.height, image.width)

    def aligned(self, pieces, start, end, carry):
        ids = [t for part in pieces[start:end] for t in part][carry:]
        h, w = self.size()
        expanded = len(ids) + (end - start) * (h * w // 1024 - 1)
        take = -expanded % 4
        if len(pieces[end]) <= take:
            raise ValueError("Missing generation suffix")
        return ids + pieces[end][:take], take, expanded + take


class VideoWindow(Window):
    stride = 2
    build_plan = staticmethod(video_plan)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shape = None

    def append(self, index, pts, encoded):
        with open_jpeg(encoded) as image:
            shape = image.size
        if self.shape and shape != self.shape:
            raise ValueError("A video window requires a fixed frame size")
        super().append(index, pts, encoded)
        self.shape = shape

    def _batch(self, lo, hi):
        return VideoBatch(super()._batch(lo, hi), len(self.times))

    def _align(self, batch, done, end, carry):
        return batch.aligned(self.pieces, done, end, carry)


class NativeVideoStream(LiveStream):
    """Prefill one native Qwen4 video, in pairs of sampled JPEG frames."""

    window_class = VideoWindow
