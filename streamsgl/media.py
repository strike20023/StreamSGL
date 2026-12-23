import base64
from io import BytesIO

from PIL import Image


def jpeg(frame):
    image = frame.to_image()
    image.thumbnail((1280, 720), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def samples(path, offset, total, fps=2, *, exact=False):
    import av

    with av.open(path) as video:
        stream = video.streams.video[0]
        stream.thread_count = 4
        rate = float(stream.average_rate)
        stride = max(1, round(rate / fps))
        origin = (video.start_time or 0) / av.time_base
        if offset:
            video.seek(int((origin + offset) * av.time_base))
        frame_count = 0
        for frame in video.decode(video=0):
            pts = float(frame.pts * frame.time_base) - origin
            if pts < offset - 1e-5:
                continue
            if frame_count % stride == 0:
                yield (pts if exact else round(pts, 3)), stride / rate, frame
            frame_count += 1
            if frame_count > (total - 1) * stride:
                return
        raise ValueError("incomplete window")
