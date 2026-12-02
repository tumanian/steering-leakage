#!/bin/bash
# Phase 1 stage B on a Lambda GPU box: classifier training + full phase1_eval.py (incl. TF-IDF on fast box CPUs).
# Resumable: skips any step whose output file already exists and is non-empty.
# Needs runs/phase1/{rollouts.jsonl,surprisal.npz,oracle_*.npz} uploaded.
set -euo pipefail
cd ~/steering_leakage
if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
  ~/p1env/bin/pip install -q "transformers==4.48.3" "scikit-learn==1.5.2" tqdm
fi
PY=~/p1env/bin/python
if ! $PY -c "from transformers import ModernBertModel, T5EncoderModel; print('imports ok')" 2>/dev/null; then
  echo "ModernBertModel import failed with system torch; installing fresh torch in p1env..."
  ~/p1env/bin/pip install -q --upgrade "torch>=2.4,<2.7" "transformers==4.48.3"
  $PY -c "import torch; from transformers import ModernBertModel, T5EncoderModel; print('imports ok', torch.__version__)"
fi
cd src; R=../runs/phase1; L=../experiments/phase0/lexicon.json
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_B; }
step START_B

for t in steer_vs_unsteered rand_vs_unsteered emotion4 afraid75_vs_unsteered; do
  if [ ! -s $R/pred_surp_$t.jsonl ]; then
    $PY train_surprisal.py --rollouts $R/rollouts.jsonl --surprisal $R/surprisal.npz --task $t --out $R/pred_surp_$t.jsonl
  fi
  step SURP_$t
  if [ ! -s $R/pred_modernbert_$t.jsonl ]; then
    $PY train_bert.py --rollouts $R/rollouts.jsonl --task $t --model answerdotai/ModernBERT-base --max_len 512 \
      --epochs 3 --bs 32 --out $R/pred_modernbert_$t.jsonl
  fi
  step MBERT_$t
done

for t in steer_vs_unsteered emotion4; do
  if [ ! -s $R/pred_modernbert_masked_$t.jsonl ]; then
    $PY train_bert.py --rollouts $R/rollouts.jsonl --task $t --model answerdotai/ModernBERT-base --max_len 512 \
      --epochs 3 --bs 32 --mask_lexicon $L --out $R/pred_modernbert_masked_$t.jsonl
  fi
  step MBERT_MASKED_$t
done

if [ ! -s $R/pred_byt5_steer_vs_unsteered.jsonl ]; then
  $PY train_bert.py --rollouts $R/rollouts.jsonl --task steer_vs_unsteered --model google/byt5-small --max_len 1536 \
    --epochs 2 --bs 16 --lr 1e-4 --out $R/pred_byt5_steer_vs_unsteered.jsonl
fi
step BYT5_steer

$PY phase1_eval.py --rollouts $R/rollouts.jsonl --lexicon $L \
  --preds "$R/pred_*.jsonl" --surprisal $R/surprisal.npz --oracle "$R/oracle_*.npz" \
  --out $R/eval.json
step ALL_DONE_B
