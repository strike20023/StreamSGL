"""Qwen4 single-replica launcher. Preserve session affinity on a loopback port."""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .config import setting


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model", type=Path, required=True, help="Trusted local Qwen4 checkpoint"
    )
    p.add_argument("--gpu", default="0", help="One GPU index or UUID")
    p.add_argument("--port", type=int, default=30000, help="Loopback OpenAI port")
    p.add_argument(
        "--engine-port",
        type=int,
        default=int(setting("ENGINE_PORT", "18794")),
    )
    p.add_argument("--tp", type=int, choices=[1], default=1)
    p.add_argument(
        "--shell",
        action="store_true",
        help="Interactive local chat instead of HTTP serving",
    )
    p.add_argument(
        "--asr-url", help="Optional local OpenAI audio transcription endpoint"
    )
    p.add_argument("--asr-model")
    p.add_argument("--prefix-slots", type=int, default=8)
    p.add_argument(
        "--engine-only",
        action="store_true",
        help="Only launch the native SGLang worker",
    )
    p.add_argument("--context-length", type=int, default=32768)
    p.add_argument(
        "--mtp",
        action="store_true",
        help="Use the checkpoint's multi-token prediction head",
    )
    p.add_argument("--mtp-steps", type=int, choices=range(1, 8), default=3)
    p.add_argument("--max-running-requests", type=int)
    p.add_argument("--max-total-tokens", type=int)
    p.add_argument("--mem-fraction-static", type=float, default=0.94)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the engine arguments without accessing a GPU",
    )
    a = p.parse_args()
    if (
        not 0 < a.port <= 65535
        or a.context_length <= 0
        or not 0 < a.mem_fraction_static < 1
        or (a.max_running_requests is not None and a.max_running_requests < 1)
        or (a.max_total_tokens is not None and a.max_total_tokens < a.context_length)
    ):
        p.error("invalid port, context, memory or request budget")
    if not 0 < a.engine_port < 65536 or a.engine_port == a.port or a.prefix_slots < 1:
        p.error("use distinct API and engine ports and a positive prefix capacity")
    from urllib.parse import urlsplit

    if bool(a.asr_url) != bool(a.asr_model) or (
        a.asr_url
        and (
            urlsplit(a.asr_url).hostname not in ("127.0.0.1", "localhost", "::1")
            or urlsplit(a.asr_url).scheme not in ("http", "https")
        )
    ):
        p.error("configure --asr-model and a loopback --asr-url together")
    if not a.gpu.isdigit() and not (a.gpu.startswith("GPU-") and "," not in a.gpu):
        p.error("select a single GPU by index or UUID")
    return a


def command(a):
    n = str(a.max_running_requests or (4 if a.mtp else 6))
    args = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(a.model.resolve()),
        "--served-model-name",
        "Qwen4-35B-A3B",
        "--host",
        "127.0.0.1",
        "--port",
        str(a.engine_port),
        "--tp",
        "1",
        "--dp",
        "1",
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--context-length",
        str(a.context_length),
        "--mem-fraction-static",
        str(a.mem_fraction_static),
        "--max-running-requests",
        n,
        "--attention-backend",
        "triton",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--cuda-graph-max-bs-decode",
        n,
        "--chunked-prefill-size",
        "4096",
        "--ple-offload-embedding",
        "--ple-offload-backend",
        "pinned",
        "--disable-radix-cache",
        "--enable-streaming-session",
    ]
    if a.mtp:
        args += [
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            str(a.mtp_steps),
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            str(a.mtp_steps + 1),
        ]
    if a.max_total_tokens or a.mtp:
        args += [
            "--max-total-tokens",
            str(a.max_total_tokens or max(81920, a.context_length)),
        ]
    return args


def main():
    import shlex

    a = get_args()
    cmd = command(a)
    if a.dry_run:
        print(shlex.join(cmd))
        return
    if not (a.model / "config.json").is_file():
        raise SystemExit("Missing checkpoint config.json")

    def query(field):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                a.gpu,
                "--query-" + field,
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()

    gpu = query("gpu=index,uuid,memory.used,utilization.gpu")
    print("GPU index, UUID, memory MiB, utilization %", gpu, flush=True)
    _, uuid, memory, util = [v.strip() for v in gpu.split(",")]
    pids = query("compute-apps=pid").splitlines()
    if pids:
        subprocess.run(
            ["ps", "-p", ",".join(pids), "-o", "user,pid,ppid,comm"], check=False
        )
    if pids or int(memory) >= 256 or int(util) > 0:
        raise SystemExit("GPU is busy")
    for port in (
        [a.engine_port] if a.engine_only or a.shell else [a.engine_port, a.port]
    ):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ.setdefault(
        "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", "streamsgl.sglang_plugin"
    )
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.umask(0o077)
    if a.engine_only:
        os.execv(cmd[0], cmd)
    import requests

    endpoint = f"http://127.0.0.1:{a.engine_port}"
    proc = subprocess.Popen(cmd, start_new_session=True)

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    try:
        with requests.Session() as session:
            session.trust_env = False
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise SystemExit("Engine exited during startup")
                try:
                    if session.get(endpoint + "/v1/models", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise SystemExit("Engine readiness timeout")
            if a.shell:
                return shell(session, endpoint)
        import uvicorn

        from .api import make_app
        from .qwen4 import tokenizer

        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        app = make_app(
            tokenizer(str(a.model)),
            endpoint,
            asr_url=a.asr_url,
            asr_model=a.asr_model,
            context=a.context_length,
            capacity=a.prefix_slots,
        )
        uvicorn.run(app, host="127.0.0.1", port=a.port, access_log=False, workers=1)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def shell(session, endpoint):
    history = []
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            history.clear()
            continue
        if not text:
            continue
        history.append({"role": "user", "content": text})
        response = session.post(
            endpoint + "/v1/chat/completions",
            json={
                "model": "Qwen4-35B-A3B",
                "messages": history,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=180,
        )
        response.raise_for_status()
        reply = response.json()["choices"][0]["message"]["content"]
        print(reply)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
