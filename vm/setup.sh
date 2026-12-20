#!/usr/bin/env bash
# vm/setup.sh: the three environments on the A6000 machine for pdf-refinery, and the model downloads, started together.
#
#   venv-serve: vLLM 0.32.0 (CUDA 12.9 build) with its own PyTorch, for the
#               two readers (Qwen3.5-0.8B text, Qwen3.5-4B pages), plus what their clients need.
#   venv-work:  the CPU pipeline and the tagger: PyTorch (the same version as venv-serve's), transformers 5.27.0,
#               google-re2, fastText, datatrove 0.11.0, pyarrow, and the kernel hub for FlashAttention.
#   venv-train: the text reader's LoRA (vm/train_lora.py, vm/export.py): fla 0.6.1's Gated DeltaNet kernels, peft 0.22.0
#               and transformers 5.27.0.
# Every environment marks itself with PR_ON_VM=1, so the size guard lets big work run here and only here.
# The dataset needs no login: no key or token ever comes to this machine. The resolved versions are written to
# logs/freeze_*.txt. Downloads go to ~/pr/.hf-home with the hub's shared blob store off.
set -euo pipefail
cd ~/pr
mkdir -p logs runs
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=~/pr/.uv-cache HF_HOME=~/pr/.hf-home HF_HUB_DISABLE_SHARED_BLOBS=1 PR_ON_VM=1
grep -q 'PR_ON_VM=1' ~/.bashrc 2>/dev/null || echo 'export PR_ON_VM=1' >> ~/.bashrc

# model downloads run in the background while the environments install; each gets three tries, and its log ends in
# its exit code, which the check after `wait` reads (a subshell under set -e would die before writing it)
uv tool run --from "huggingface_hub[cli]" hf --help > /dev/null 2>&1 || true
dl() {
  local name=$1; shift
  ( set +e
    for try in 1 2 3; do
      if uv tool run --from "huggingface_hub[cli]" hf download "$@" >> "logs/dl_$name.log" 2>&1; then
        echo "exit 0" >> "logs/dl_$name.log"; exit 0
      fi
      sleep 20
    done
    echo "exit 1" >> "logs/dl_$name.log" ) &
}
dl reader_text Qwen/Qwen3.5-0.8B
dl reader_page Qwen/Qwen3.5-4B
dl embedder Qwen/Qwen3-Embedding-0.6B
dl ettin17 jhu-clsp/ettin-encoder-17m
dl ettin32 jhu-clsp/ettin-encoder-32m
dl minilm microsoft/MiniLM-L12-H384-uncased

VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
[ -d ~/venv-serve ] || uv venv --python 3.12 ~/venv-serve
uv pip install --python ~/venv-serve/bin/python "$VLLM_WHL" pyarrow httpx numpy huggingface_hub pypdfium2 \
  "google-re2==1.1.20261208" --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match 2>&1 | tail -3
# torchcodec arrives built for CUDA 13 and stops vLLM from starting on this image
uv pip uninstall --python ~/venv-serve/bin/python torchcodec 2>&1 | tail -1 || true
TORCH=$(~/venv-serve/bin/python -c "import torch; print(torch.__version__.split('+')[0])")

[ -d ~/venv-work ] || uv venv --python 3.12 ~/venv-work
uv pip install --python ~/venv-work/bin/python "torch==$TORCH" --index-url https://download.pytorch.org/whl/cu129 2>&1 | tail -2
uv pip install --python ~/venv-work/bin/python "transformers==5.27.0" accelerate safetensors numpy pyarrow httpx \
  huggingface_hub scikit-learn kernels "google-re2==1.1.20261208" "fasttext-numpy2-wheel==0.9.2" "datatrove==0.11.0" \
  pypdfium2 pillow \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match 2>&1 | tail -3
# pypdfium2 and Pillow: vm/readers.py pages runs here and renders page 1 of each crawled PDF
# fla first, then transformers pinned after it, so a version bound in fla cannot pull transformers back
[ -d ~/venv-train ] || uv venv --python 3.12 ~/venv-train
uv pip install --python ~/venv-train/bin/python "torch==$TORCH" --index-url https://download.pytorch.org/whl/cu129 2>&1 | tail -2
uv pip install --python ~/venv-train/bin/python "flash-linear-attention==0.6.1" "fla-core==0.6.1" "einops==0.8.2" \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match 2>&1 | tail -2
uv pip install --python ~/venv-train/bin/python "transformers==5.27.0" "peft==0.22.0" numpy safetensors huggingface_hub \
  accelerate pyarrow httpx "google-re2==1.1.20261208" --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match 2>&1 | tail -3
for v in serve work train; do
  grep -q 'PR_ON_VM=1' ~/venv-$v/bin/activate || echo 'export PR_ON_VM=1' >> ~/venv-$v/bin/activate
  uv pip freeze --python ~/venv-$v/bin/python > logs/freeze_$v.txt
done

~/venv-serve/bin/python - <<'EOF'
import importlib.metadata as md, shutil, torch
for p in ("vllm", "torch", "transformers", "pypdfium2", "google-re2"):
    try:
        print(f"serve {p:<14} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"serve {p:<14} not installed")
print("gpu           ", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
total, used, free = shutil.disk_usage("/")
print("root disk free", round(free / 2**30, 1), "GiB of", round(total / 2**30, 1))
EOF
~/venv-work/bin/python - <<'EOF'
import importlib.metadata as md, os
for p in ("torch", "transformers", "google-re2", "fasttext-numpy2-wheel", "datatrove", "pyarrow", "kernels",
          "pypdfium2", "pillow"):
    try:
        print(f"work  {p:<22} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"work  {p:<22} not installed")
import re2, fasttext, datatrove, pyarrow.compute, pypdfium2, PIL  # noqa: F401  each one the pipeline needs
print("work  imports ok; vCPUs", os.cpu_count(), "PR_ON_VM", os.environ.get("PR_ON_VM"))
EOF
~/venv-train/bin/python - <<'PYEOF'
import importlib.metadata as md
for p in ("torch", "transformers", "peft", "flash-linear-attention"):
    try:
        print(f"train {p:<22} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"train {p:<22} not installed")
from transformers import Qwen3_5ForCausalLM  # noqa: F401  the export and the training need it
try:
    import fla.ops.gated_delta_rule  # noqa: F401  the kernel vm/train_lora.py's gate requires
    print("train fla ok")
except Exception as exc:  # noqa: BLE001  reported now; the training gate stops a run without it
    print("train fla FAILED:", type(exc).__name__, str(exc)[:300])
PYEOF
free -g | head -2
wait
for f in logs/dl_*.log; do
  last=$(tail -n 1 "$f")
  echo "$f: $last"
  [ "$last" = "exit 0" ] || { echo "download failed: $f"; exit 1; }
done
du -sh ~/pr/.hf-home ~/venv-serve ~/venv-work ~/venv-train 2>/dev/null || true
df -h / | tail -1
