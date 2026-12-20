#!/usr/bin/env bash
# vm/side_gates.sh: session B's CPU gates again with the new code (D43), once the trial and the exam pass are done.
#
# The 200M tier with D38 and D39 (its pooled speed was last measured with the RE2 Set), then the 10M's plain-code
# part with the real release, whole and capped. Both run beside the chain's later steps (the hard documents and the
# readers, which wait on the card more than on the CPU). Results: runs/gates/gate_cpu200_real.json and
# gate_cpu10m_real.json, copied home with the session's small copy.
cd ~/pr || exit 1
export PR_ON_VM=1 HF_HOME=~/pr/.hf-home TIKTOKEN_CACHE_DIR=~/pr/.hf-home/tiktoken
source ~/venv-work/bin/activate
mkdir -p logs
until python3 -c "import json,sys;s=json.load(open('runs/chain/state.json'));sys.exit(0 if s['steps'].get('exams',{}).get('ok') else 1)"; do
  sleep 20
done
echo "[$(date -u +%H:%M:%S)] cpu200" >> logs/side_gates.log
python -u vm/gates.py cpu200 --real --shards 28 > logs/side_gate_cpu200.log 2>&1
echo "[$(date -u +%H:%M:%S)] cpu200 exit $?" >> logs/side_gates.log
python -u vm/gates.py cpu10m --real --shards 28 > logs/side_gate_cpu10m.log 2>&1
echo "[$(date -u +%H:%M:%S)] cpu10m exit $?" >> logs/side_gates.log
