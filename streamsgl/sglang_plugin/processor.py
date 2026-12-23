"""SGLang extension for already sampled frames with an immutable window plan."""

import asyncio

import torch
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import pil_to_tensor
from torchvision.transforms.v2.functional import resize

from streamsgl.video import VideoBatch, open_jpeg, video_size


def encode_batch(processor, batch, ids, pad):
    """Keep Qwen4 normalization and 2-frame patchification. Never resample."""
    frames, total = batch.frames, batch.total
    if (
        not isinstance(frames, list)
        or not 0 < len(frames) <= total <= 768
        or (len(frames) + 1) // 2 != ids.count(pad)
    ):
        raise ValueError("Video frames and placeholders disagree")
    pixels = []
    for raw in frames:
        with open_jpeg(raw) as image:
            h, w = video_size(total, image.height, image.width)
            if pixels and (image.height, image.width) != pixels[0].shape[-2:]:
                raise ValueError("Frame dimensions changed")
            pixels.append(pil_to_tensor(image.convert("RGB")))
    video = resize(
        torch.stack(pixels),
        [h, w],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    data = processor(
        videos=[video], do_sample_frames=False, do_resize=False, return_tensors="pt"
    )
    grid = data["video_grid_thw"]
    if grid.tolist() != [[(len(frames) + 1) // 2, h // 16, w // 16]]:
        raise ValueError("Unexpected Qwen4 video grid")
    out, offsets = [], []
    length = h * w // 1024
    for token in ids:
        if token == pad:
            offsets.append((len(out), len(out) + length - 1))
            out.extend([pad] * length)
        else:
            out.append(token)
    return out, offsets, data


class StreamSGLProcessor(QwenVLImageProcessor):
    models = (Qwen4ExpForConditionalGeneration,)

    async def _process_mm_data_uncached(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        videos = request_obj.video_data
        payload = getattr(videos[0], "url", videos[0]) if videos else None
        if not isinstance(payload, str) or not payload.startswith(VideoBatch.MARKER):
            return await super()._process_mm_data_uncached(
                image_data, input_text, request_obj, *args, **kwargs
            )
        if (
            len(videos) != 1
            or image_data
            or request_obj.audio_data
            or not isinstance(input_text, list)
        ):
            raise ValueError("Expected one sampled video with token IDs")
        ids, offsets, data = await asyncio.to_thread(
            encode_batch,
            self._processor.video_processor,
            VideoBatch.unpack(payload),
            input_text,
            self.mm_tokens.video_token_id,
        )
        item = MultimodalDataItem(
            modality=Modality.VIDEO,
            offsets=offsets,
            feature=data["pixel_values_videos"],
            model_specific_data={"video_grid_thw": data["video_grid_thw"]},
        )
        positions, delta = self.compute_mrope_positions(ids, [item])
        items = self._finalize_mm_items([item], images=None)
        self._mark_cuda_ipc_features_for_deferred_reconstruction(items)
        return MultimodalProcessorOutput(
            input_ids=ids,
            padded_input_ids=MultimodalProcessorOutput.build_padded_input_ids(
                ids, items
            ),
            mm_items=items,
            im_start_id=self.vision_start_token_id,
            im_end_id=self.vision_end_token_id,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            audio_token_id=self.mm_tokens.audio_token_id,
            mrope_positions=positions,
            mrope_position_delta=delta,
        )
