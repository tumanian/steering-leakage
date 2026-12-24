#!/bin/bash
# Remote runner for Stage 1.5 Pure-Code Onion-Peel Audit (L0..L4 x steer/rand x L<->Q).
set -euo pipefail
cd ~/steering_leakage/src
R=../runs/paper/onion
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS; }
step START_ONION

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
  ~/p1env/bin/pip install -q "transformers==4.48.3" "scikit-learn==1.5.2" tqdm
fi
PY=~/p1env/bin/python
if ! $PY -c "from transformers import ModernBertModel; print('ModernBERT ok')" 2>/dev/null; then
  ~/p1env/bin/pip install -q --upgrade "torch>=2.4,<2.7" "transformers==4.48.3"
  $PY -c "from transformers import ModernBertModel; print('ModernBERT ok')"
fi

for lv in L0_full L1_prose L2_code_raw L3_pure_code L4_pure_nostr; do
  for task in steer_vs_unsteered rand_vs_unsteered; do
    if [ ! -s $R/pred_L2Q_${lv}_${task}.jsonl ]; then
      $PY paper_onion_bert.py --rollouts $R/llama_${lv}.jsonl --task $task --alpha 0.5 \
        --eval_extra $R/qwen_${lv}.jsonl --extra_alpha 0.08 \
        --out $R/pred_L2L_${lv}_${task}.jsonl --out_extra $R/pred_L2Q_${lv}_${task}.jsonl
    fi
    if [ ! -s $R/pred_Q2L_${lv}_${task}.jsonl ]; then
      $PY paper_onion_bert.py --rollouts $R/qwen_${lv}.jsonl --task $task --alpha 0.08 \
        --eval_extra $R/llama_${lv}.jsonl --extra_alpha 0.5 \
        --out $R/pred_Q2Q_${lv}_${task}.jsonl --out_extra $R/pred_Q2L_${lv}_${task}.jsonl
    fi
    step DONE_${lv}_${task}
  done
done

step ALL_DONE_ONION
