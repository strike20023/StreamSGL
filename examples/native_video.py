"""Stream a five-frame synthetic clip over HTTP, including the odd final frame."""

from time import sleep

import httpx
from openai import OpenAI

from streamsgl.warmup import cards

BASE = "http://127.0.0.1:30000/v1"
MODEL = "Qwen4-35B-A3B"


def main():
    times = [0, 0.5, 1, 1.5, 2]
    frames = []
    key = None
    with httpx.Client(base_url=BASE, timeout=180, trust_env=False) as http:
        client = OpenAI(base_url=BASE, api_key="local", http_client=http, max_retries=0)
        try:
            for i, frame in enumerate(cards(640, 352, len(times))):
                if i:
                    sleep(times[i] - times[i - 1])
                frames.append(frame)
                if len(frames) < 2 and i + 1 < len(times):
                    continue
                video = {"start": i + 1 - len(frames), "frames": frames}
                body = {"model": MODEL, "video": video}
                if key is None:
                    video["timestamps"] = times
                    body["messages"] = [
                        {"role": "user", "content": "Watch this clip closely."}
                    ]
                else:
                    body["prefill_id"] = key
                r = http.post("pre-prefill", json=body)
                r.raise_for_status()
                result = r.json()
                key = result["prefill_id"]
                print(
                    "frames",
                    result["next_frame"],
                    "committed",
                    result["prefilled_tokens"],
                    "reused",
                    result["cached_tokens"],
                )
                frames = []
            stream = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": "Which way does the yellow rectangle move?",
                    }
                ],
                extra_body={"prefill_id": key},
                stream=True,
                max_tokens=64,
            )
            key = None
            for chunk in stream:
                if chunk.choices:
                    print(chunk.choices[0].delta.content or "", end="", flush=True)
            print()
        finally:
            if key:
                http.delete("pre-prefill/" + key)


if __name__ == "__main__":
    main()
