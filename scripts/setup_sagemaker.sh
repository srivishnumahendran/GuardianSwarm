#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PY'
import platform,sys
if not (3,10)<=sys.version_info[:2]<=(3,12):
    raise SystemExit('Use a SageMaker Python 3.10, 3.11 or 3.12 image.')
if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
    raise SystemExit('This setup targets SageMaker Linux x86_64. See README for other platforms.')
print('Base interpreter:',sys.executable,sys.version)
PY
# Reuse the image's CUDA-enabled Torch, while keeping project packages isolated.
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade 'pip<26' 'setuptools<81' wheel
python -m pip install numpy==1.26.4
# Python 3.12 may need a source build of PyBullet; use available GNU compilers.
if command -v gcc >/dev/null 2>&1; then export CC=gcc; fi
if command -v g++ >/dev/null 2>&1; then export CXX=g++; fi
python -m pip install -r requirements.txt
if ! python -c 'import torch; print("Reusing Torch",torch.__version__)'; then
  python -m pip install 'torch==2.6.0'
fi
python scripts/preflight.py
echo 'Setup finished. Activate for each new terminal: source .venv/bin/activate'
