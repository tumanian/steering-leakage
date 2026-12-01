#!/bin/bash
# Phase 1 stage B on a Lambda GPU box: classifier training. Needs runs/phase1/{rollouts.jsonl,surprisal.npz} uploaded.
# Uses a separate venv with newer transformers (ModernBERT needs >= 4.48).
set -euo pipefail
cd ~/steering_leakage
python3 -m venv --system-site-packages ~/p1env && ~/p1env/bin/pip install -q "transformers>=4.48,<5" "scikit-learn==1.5.2" tqdm
PY=~/p1env/bin/python
cd src; R=../runs/phase1; L=../experiments/phase0/lexicon.json
echo "START $(date -u +%T)"
for t in steer_vs_unsteered rand_vs_unsteered emotion4 afraid75_vs_unsteered; do
  $PY train_surprisal.py --rollouts $R/rollouts.jsonl --surprisal $R/surprisal.npz --task $t --out $R/pred_surp_$t.jsonl
  $PY train_bert.py --rollouts $R/rollouts.jsonl --task $t --model answerdotai/ModernBERT-base --max_len 512 \
    --epochs 3 --bs 32 --out $R/pred_modernbert_$t.jsonl
  echo "DONE $t $(date -u +%T)"
done
for t in steer_vs_unsteered emotion4; do
  $PY train_bert.py --rollouts $R/rollouts.jsonl --task $t --model answerdotai/ModernBERT-base --max_len 512 \
    --epochs 3 --bs 32 --mask_lexicon $L --out $R/pred_modernbert_masked_$t.jsonl
done
$PY train_bert.py --rollouts $R/rollouts.jsonl --task steer_vs_unsteered --model google/byt5-small --max_len 1536 \
  --epochs 2 --bs 16 --lr 1e-4 --out $R/pred_byt5_steer_vs_unsteered.jsonl
echo "ALL_DONE $(date -u +%T)"
