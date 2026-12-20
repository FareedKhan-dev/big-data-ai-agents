#!/usr/bin/env bash
# vm/side_readers.sh: session B's reader steps that do not need the trial, run beside it (D41).
#
# The trial keeps the card mostly idle (its tagger runs about a sixth of the time), so the 4B baseline, the
# reader's data, its tuning and its development read run next to it instead of after it. Each step's output is
# the same as the chain's own step; the chain's plan then waits for logs/side.exit before the steps that read the
# trial's lake. The exit code of the first failed step (or 0) goes to logs/side.exit.
cd ~/pr || exit 1
export PR_ON_VM=1 HF_HOME=~/pr/.hf-home TIKTOKEN_CACHE_DIR=~/pr/.hf-home/tiktoken
source ~/venv-work/bin/activate
mkdir -p logs
rm -f logs/side.exit
for step in baseline prep tune dev; do
  echo "[$(date -u +%H:%M:%S)] $step" >> logs/side.log
  python -u vm/readers.py "$step" > "logs/side_$step.log" 2>&1
  code=$?
  echo "[$(date -u +%H:%M:%S)] $step exit $code" >> logs/side.log
  if [ "$code" != 0 ]; then
    echo "$code" > logs/side.exit
    exit "$code"
  fi
done
echo 0 > logs/side.exit
