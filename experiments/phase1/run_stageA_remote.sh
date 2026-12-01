#!/bin/bash
# Phase 1 stage A on a Lambda GPU box (from ~/steering_leakage): generation + surprisal + oracle.
# HF_TOKEN comes from the ssh env only. Needs runs/phase0/directions_chat.pt uploaded.
# Every step writes its own file(s) under runs/phase1 and appends a marker to runs/phase1/STEPS, so the Mac
# watcher can sync after each step and partial results stay usable. Generation is sample-major and resumable.
set -euo pipefail
cd ~/steering_leakage/src
M=meta-llama/Llama-3.1-8B-Instruct
D=../runs/phase0/directions_chat.pt
R=../runs/phase1; mkdir -p $R
PROMPTS="../experiments/phase0/prompts_neutral.jsonl ../experiments/phase1/prompts_neutral_extra.jsonl"
SAMPLES=${SAMPLES:-16}
COMMON="--directions $D --dir_key directions_last --norm_key resid_norm_tok --layer 19"
step(){ echo "$1 $(date -u +%T)" | tee -a $R/STEPS; }
step START
python3 generate.py --model $M $COMMON --alphas 0.5 --extra afraid:0.75 --prompts $PROMPTS \
  --arms unsteered steer rand_dense --rand_seeds 4 --emotions desperation calm afraid happy --samples $SAMPLES \
  --seed_mode distinct --raw_decode --save_ids --max_new 256 --temp 0.7 --batch 300 \
  --sample_major --resume --out $R/rollouts.jsonl
step "GEN_DONE rows=$(wc -l < $R/rollouts.jsonl)"
# oracle first (small, decides the gate), then full surprisal in 4 shards
for e in afraid calm desperation happy; do
  [ -f $R/oracle_$e.npz ] || python3 surprisal_features.py --model $M --prompts $PROMPTS --rollouts $R/rollouts.jsonl \
    $COMMON --alpha 0.5 --steer_emotion $e --splits test --arms unsteered steer --max_samples 5 --batch 8 \
    --out $R/oracle_$e.npz
  step "ORACLE_$e"
done
for s in 0 1 2 3; do
  [ -f $R/surprisal_s$s.npz ] || python3 surprisal_features.py --model $M --prompts $PROMPTS \
    --rollouts $R/rollouts.jsonl --batch 16 --shard $s --nshards 4 --out $R/surprisal_s$s.npz
  step "SURP_s$s"
done
step ALL_DONE
