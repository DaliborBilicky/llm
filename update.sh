#!/usr/bin/env bash
set -euo pipefail
cd ~/llm/llama
git pull
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
