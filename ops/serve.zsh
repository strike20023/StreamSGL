#!/usr/bin/env zsh
set -eu
source "${0:A:h}/env.zsh"
ulimit -c 0
if [[ -f "$cu/lib/libcudart.so.13" && ! -e "$STREAMSGL_RUNTIME/lib/libcudart.so" ]]; then
  mkdir -p "$STREAMSGL_RUNTIME/lib"
  ln -s "$cu/lib/libcudart.so.13" "$STREAMSGL_RUNTIME/lib/libcudart.so"
fi
exec "$STREAMSGL_PYTHON" -m streamsgl.serve --model "$STREAMSGL_MODEL" "$@"
