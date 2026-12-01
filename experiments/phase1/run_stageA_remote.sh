#!/bin/bash
# Phase 1 stage A on a Lambda GPU box (from ~/steering_leakage): generation + surprisal + oracle.
# HF_TOKEN comes from the ssh env only. Needs runs/phase0/directions_chat.pt uploaded and
# experiments/phase1/prompts_neutral_extra.jsonl present. SAMPLES may be overridden via env (default 16).
set -euo pipefail
cd ~/steering_leakage/src
M=meta-llama/Llama-3.1-8B-Instruct
D=../runs/phase0/directions_chat.pt
R=../runs/phase1; mkdir -p $R
PROMPTS="../experiments/phase0/prompts_neutral.jsonl ../experiments/phase1/prompts_neutral_extra.jsonl"
SAMPLES=${SAMPLES:-16}
COMMON="--directions $D --dir_key directions_last --norm_key resid_norm_tok --layer 19"
echo "START $(date -u +%T)"
python3 generate.py --model $M $COMMON --alphas 0.5 --extra afraid:0.75 --prompts $PROMPTS \
  --arms unsteered steer rand_dense --rand_seeds 4 --emotions desperation calm afraid happy --samples $SAMPLES \
  --seed_mode distinct --raw_decode --save_ids --max_new 256 --temp 0.7 --batch 128 --out $R/rollouts.jsonl
echo "GEN_DONE $(date -u +%T) rows $(wc -l < $R/rollouts.jsonl)"
python3 surprisal_features.py --model $M --prompts $PROMPTS --rollouts $R/rollouts.jsonl --batch 16 --out $R/surprisal.npz
echo "SURP_DONE $(date -u +%T)"
for e in afraid calm desperation happy; do
  python3 surprisal_features.py --model $M --prompts $PROMPTS --rollouts $R/rollouts.jsonl $COMMON --alpha 0.5 \
    --steer_emotion $e --splits test --arms unsteered steer --max_samples 5 --batch 8 --out $R/oracle_$e.npz
done
echo "ORACLE_DONE $(date -u +%T)"
echo "ALL_DONE $(date -u +%T)"
