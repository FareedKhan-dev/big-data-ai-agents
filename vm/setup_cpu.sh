#!/usr/bin/env bash
# vm/setup_cpu.sh: the one environment a CPU machine needs for the tier fill (vm/tierfill.py), with the versions of the
# tier's packages that session C and C2's venv-work ran (their logs/freeze_work.txt): pyarrow, numpy, httpx,
# google-re2 and fastText. No card, no PyTorch, no model downloads, no key or token.
set -euo pipefail
cd ~/pr
mkdir -p logs runs
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=~/pr/.uv-cache PR_ON_VM=1
grep -q 'PR_ON_VM=1' ~/.bashrc 2>/dev/null || echo 'export PR_ON_VM=1' >> ~/.bashrc
[ -d ~/venv-work ] || uv venv --python 3.12 ~/venv-work
uv pip install --python ~/venv-work/bin/python "pyarrow==26.0.1" "numpy==2.5.5" "httpx==0.29.0" \
  "google-re2==1.1.20261208" "fasttext-numpy2-wheel==0.9.2" 2>&1 | tail -3
~/venv-work/bin/python -c "import pyarrow, numpy, httpx, re2, fasttext; print('setup ok', pyarrow.__version__)"
nproc
free -g | head -2
