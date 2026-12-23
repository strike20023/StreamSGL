"""Prepare immutable Qwen4 chat prefixes without sampling or padding."""

import base64
from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image

from .config import Task
from .qwen4 import visual_tokens
from .video import VideoBatch, open_jpeg, video_plan


class InvalidInput(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise InvalidInput(message)


def decode(data):
    require(
        isinstance(data, str) and 0 < len(data) <= 16 * 1024**2,
        "Invalid or oversized base64 payload",
    )
    try:
        return base64.b64decode(data, validate=True)
    except ValueError:
        raise InvalidInput("Invalid base64") from None


async def normalize(messages, transcribe=None):
    """Discard media bytes after processing. Keep placeholders for prefix checks."""
    result, images = [], []
    require(isinstance(messages, list), "Expected messages")
    for message in messages:
        require(
            isinstance(message, dict) and set(message) == {"role", "content"},
            "Expected role and content",
        )
        role = message["role"]
        require(role in ("system", "user", "assistant"), "Unsupported role")
        content = message["content"]
        if not isinstance(content, str):
            require(
                role == "user" and isinstance(content, list) and content,
                "Invalid content",
            )
            parts = []
            for part in content:
                require(isinstance(part, dict), "Invalid content part")
                kind = part.get("type")
                if kind == "text":
                    require(isinstance(part.get("text"), str), "Expected text")
                    parts.append({"type": "text", "text": part["text"]})
                elif kind == "image_url":
                    uri = part.get("image_url")
                    require(isinstance(uri, dict), "Expected image_url.url")
                    url = uri.get("url")
                    marker = "data:image/jpeg;base64,"
                    require(
                        isinstance(url, str) and url.startswith(marker),
                        "Use an inline JPEG data URL",
                    )
                    data = url[len(marker) :]
                    try:
                        with Image.open(BytesIO(decode(data))) as img:
                            require(
                                img.format == "JPEG"
                                and img.width * img.height <= 16777216,
                                "Expected JPEG up to 16 MP",
                            )
                            img.verify()
                    except (OSError, Image.DecompressionBombError):
                        raise InvalidInput("Invalid JPEG") from None
                    images.append(data)
                    parts.append({"type": "image"})
                elif kind == "input_audio":
                    require(
                        transcribe is not None,
                        "Configure local ASR or send finalized transcript text",
                    )
                    audio = part.get("input_audio")
                    require(
                        isinstance(audio, dict)
                        and audio.get("format") in ("wav", "mp3"),
                        "Expected wav or mp3",
                    )
                    raw = decode(audio.get("data"))
                    parts.append(
                        {"type": "text", "text": await transcribe(raw, audio["format"])}
                    )
                else:
                    raise InvalidInput("Unsupported content part")
            content = parts
        result.append({"role": role, "content": content})
    return result, images


@dataclass
class Prefix:
    sid: str
    messages: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    committed: int = 0
    expires: float = 0
    video: "VideoPrefix | None" = None

    def build(self, tokenizer, messages, images, *, final):
        history = self.messages + messages
        require(history, "Empty conversation")

        def render(turns, generate):
            return tokenizer.apply_chat_template(
                turns,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=generate,
                enable_thinking=False,
            )

        try:
            ids = render(history, True)
            if not final:
                # Future turns and immediate generation both start with IM_START.
                # Only their longest common prefix may be committed now.
                other = render(history + [{"role": "user", "content": "."}], False)
                common = next(
                    (
                        i
                        for i, (l, r) in enumerate(zip(ids, other, strict=False))
                        if l != r
                    ),
                    min(len(ids) - 1, len(other)),
                )
                ids = ids[:common]
        except (KeyError, TypeError, ValueError):
            raise InvalidInput("Qwen4 could not render these messages") from None
        require(
            ids[: len(self.ids)] == self.ids, "Template changed the committed prefix"
        )
        tail = ids[len(self.ids) :]
        extra = sum(visual_tokens(img) - 1 for img in images)
        if not final:
            trim = (len(tail) + extra) % 4
            if trim:
                tail = tail[:-trim]
        require(tail, "Not enough new tokens to commit")
        if images:
            require(
                tail.count(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
                == len(images),
                "Image boundary is unaligned. Append a text part after the image.",
            )
        return tail, len(tail) + extra


@dataclass
class VideoPrefix:
    times: list
    task: Task
    pieces: list
    next_frame: int = 0
    carry: int = 0
    shape: tuple | None = None

    @classmethod
    def begin(cls, tokenizer, messages, video):
        roles = [m["role"] for m in messages]
        require(
            roles in (["user"], ["system", "user"])
            and all(isinstance(m["content"], str) for m in messages),
            "Expected an optional system message and a user prompt",
        )
        times = video.get("timestamps")
        require(
            isinstance(times, list)
            and 1 <= len(times) <= 768
            and all(type(t) in (float, int) for t in times),
            "Expected the planned timestamps in seconds",
        )
        task = Task(
            prompt=messages[-1]["content"],
            system=messages[0]["content"] if len(messages) == 2 else Task().system,
        )
        return cls(times, task, video_plan(tokenizer, times, task))

    def append(self, video):
        start = video.get("start")
        frames = video.get("frames")
        require(
            type(start) is int
            and start == self.next_frame
            and isinstance(frames, list)
            and frames,
            "Expected contiguous video frames",
        )
        end = start + len(frames)
        require(
            end <= len(self.times) and (end % 2 == 0 or end == len(self.times)),
            "Submit complete pairs except for the final frame",
        )
        for encoded in frames:
            with open_jpeg(encoded) as frame:
                require(self.shape in (None, frame.size), "Video dimensions changed")
                self.shape = frame.size
        batch = VideoBatch(frames, len(self.times))
        tail, self.carry, size = batch.aligned(
            self.pieces, start // 2, (end + 1) // 2, self.carry
        )
        self.next_frame = end
        return tail, size, batch

    def finish(self, tokenizer, messages):
        require(self.next_frame == len(self.times), "Incomplete video")
        require(
            all(
                m["role"] == "user" and isinstance(m["content"], str) for m in messages
            ),
            "Only text questions can follow a video",
        )
        pieces = (
            video_plan(tokenizer, self.times, self.task, followup=messages)
            if messages
            else self.pieces
        )
        require(
            pieces[:-1] == self.pieces[:-1]
            and pieces[-1][: self.carry] == self.pieces[-1][: self.carry],
            "Video prefix changed",
        )
        suffix = pieces[-1][self.carry :]
        require(suffix, "Missing video suffix")
        return suffix, len(suffix), None


def build_video(slot, tokenizer, messages, video, final):
    try:
        if final:
            return slot.video.finish(tokenizer, messages)
        require(
            isinstance(video, dict)
            and not video.keys() - {"start", "timestamps", "frames"},
            "Invalid video chunk",
        )
        if slot.video is None:
            require(not slot.committed, "Start video in a new prefix")
            slot.video = VideoPrefix.begin(tokenizer, messages, video)
        else:
            require(
                not messages and "timestamps" not in video,
                "Send only the next video frames",
            )
        return slot.video.append(video)
    except InvalidInput:
        raise
    except (
        TypeError,
        ValueError,
        OverflowError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        raise InvalidInput("Invalid sampled video") from exc
