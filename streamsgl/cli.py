"""StreamSGL · Qwen4 streaming prefill inference."""

import argparse
import sys
from importlib import import_module


def main():
    if (
        len(sys.argv) > 1
        and sys.argv[1].startswith("-")
        and sys.argv[1] not in ("-h", "--help")
    ):
        from .serve import main as launch

        return launch()
    commands = {
        "serve": ("serve", "Launch one Qwen4 replica with native streaming sessions"),
        "generate": ("replay", "Generate text from a video or synthetic frame stream"),
        "bench": ("replay", "Compare full prefill with streaming on identical input"),
        "bench-tokens": (
            "token_bench",
            "Measure text prefix reuse and unpaced request time",
        ),
        "warmup": ("warmup", "Prime the replica with synthetic images"),
        "verify": ("verify", "Verify saved traces and compare paired runs"),
        "probe": ("probe", "Profile unpaced frame batches"),
        "audit": ("audit", "Check image order or prefix scores"),
        "video-check": (
            "video_check",
            "Compare temporal patches against whole-video Qwen4 processing on CPU",
        ),
        "positions": ("positions", "Check Qwen4 image processing and M-RoPE on CPU"),
    }
    p = argparse.ArgumentParser(
        prog="streamsgl",
        description=__doc__,
        epilog="Start a server with python -m streamsgl --model PATH [--port 30000] [--mtp]. See streamsgl serve --help for all flags.",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name, (_, desc) in commands.items():
        sub.add_parser(name, help=desc, add_help=False)
    args = p.parse_args(sys.argv[1:2])
    module = commands[args.command][0]
    sys.argv = [f"{p.prog} {args.command}", *sys.argv[2:]]
    entry = import_module("streamsgl." + module)
    if module == "replay":
        entry.main(benchmark=args.command == "bench")
    else:
        entry.main()
