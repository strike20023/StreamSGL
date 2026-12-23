#!/usr/bin/env zsh
set -eu
source "${0:A:h}/env.zsh"
if [[ "${1:-}" == serve ]]; then
  shift
  exec zsh "$ROOT/ops/serve.zsh" "$@"
fi
export CUDA_VISIBLE_DEVICES=""
export TRANSFORMERS_VERBOSITY=error
exec "$STREAMSGL_PYTHON" -u -m streamsgl "$@"
