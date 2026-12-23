#!/usr/bin/env zsh
set -eu
source "${0:A:h}/env.zsh"
export CUDA_VISIBLE_DEVICES=""
cd "$ROOT"
if [[ "${1:-}" == --pinned ]]; then
sha256sum --check <<EOF
0095eb95813ec9070b7a8a5e81c535f73b4e5f2065c95b5f226e32cfaf01d259  $STREAMSGL_SGLANG_SRC/sglang/srt/models/qwen4_exp.py
fde8a6234dd61474c78e2d38b5a7490f721d75f9a0ac15cccb2bb2af6b82dc48  $STREAMSGL_SGLANG_SRC/sglang/srt/session/streaming_session.py
9af880ce2c0d7fbd76585737b81d06d9291892ded6e4066cdb4ca9e72fbcd3a3  $STREAMSGL_SGLANG_SRC/sglang/srt/layers/attention/qwen_sparse_attn_backend.py
14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba  $STREAMSGL_MODEL/config.json
0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947  $STREAMSGL_MODEL/model.safetensors.index.json
EOF
fi
"$STREAMSGL_PYTHON" -m unittest discover -s tests
