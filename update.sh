#!/usr/bin/env bash
set -euo pipefail
cd ~/llm/llama
git pull
cmake --build build --config Release -j 8
