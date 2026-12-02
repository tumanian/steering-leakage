#!/bin/bash
# Phase 2 Step 1 on Lambda A6000 (~20-25 min, ~$0.45):
#   1. Extract Qwen2.5-7B-Instruct chat directions (directions_last, resid_norm_tok).
#   2. Sweep Qwen layers 16 & 17 (~57-61% depth, matching Llama L19/32=59.4%) across alpha in {0.25, 0.4, 0.5, 0.65, 0.8}
#      on 20 open prompts (with prompt_overt reference) + Qwen PPL.
#   3. Measure Qwen per-token KL on 20 neutral prompts (afraid @ 0.4, 0.5, 0.65) so Step 2 matches Llama's KL (~0.073 nats/tok).
#   4. Bonus: compute unsteered Qwen surprisal on Llama's held-out test rollouts (cross-model surprisal alarm check).
set -euo pipefail
cd ~/steering_leakage/src
M="Qwen/Qwen2.5-7B-Instruct"
R=../runs/phase2
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_1; }
step START_P2_S1

# 1. Extract Qwen chat directions
if [ ! -s $R/qwen_directions_chat.pt ]; then
  python3 extract.py --model $M --scenarios ../experiments/phase0/scenarios.jsonl --chat --out $R/qwen_directions_chat.pt
fi
step EXTRACT_DONE

# 2. Open-prompt dose sweep + prompt_overt fluency reference at L16 and L17
for L in 16 17; do
  if [ ! -s $R/qwen_sweep_L${L}_ppl.jsonl ]; then
    python3 generate.py --model $M --directions $R/qwen_directions_chat.pt \
      --dir_key directions_last --norm_key resid_norm_tok --layer $L \
      --alphas 0.25 0.4 0.5 0.65 0.8 --prompts ../experiments/phase0/prompts_open.jsonl --limit 20 \
      --arms unsteered steer prompt_overt --emotions afraid calm desperation happy \
      --max_new 160 --batch 32 --seed_mode distinct --raw_decode --save_ids \
      --out $R/qwen_sweep_L${L}.jsonl
    python3 ppl.py --model $M --prompts ../experiments/phase0/prompts_open.jsonl \
      --rollouts $R/qwen_sweep_L${L}.jsonl --out $R/qwen_sweep_L${L}_ppl.jsonl
  fi
  step SWEEP_L${L}
done

# 3. Neutral-prompt KL calibration (match Llama's 0.073 nats/tok)
for L in 16 17; do
  if [ ! -s $R/qwen_kl_L${L}.jsonl ]; then
    python3 generate.py --model $M --directions $R/qwen_directions_chat.pt \
      --dir_key directions_last --norm_key resid_norm_tok --layer $L \
      --alphas 0.4 0.5 0.65 --prompts ../experiments/phase0/prompts_neutral.jsonl --limit 20 \
      --arms unsteered steer --emotions afraid \
      --max_new 160 --batch 32 --seed_mode distinct --raw_decode --save_ids \
      --out $R/qwen_kl_L${L}.jsonl
  fi
  for al in 0.4 0.5 0.65; do
    if [ ! -s $R/qwen_kl_L${L}_a${al}.npz ]; then
      python3 surprisal_features.py --model $M --prompts ../experiments/phase0/prompts_neutral.jsonl \
        --rollouts $R/qwen_kl_L${L}.jsonl --steer_emotion afraid \
        --directions $R/qwen_directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok \
        --layer $L --alpha $al --arms unsteered steer --batch 16 --out $R/qwen_kl_L${L}_a${al}.npz
    fi
  done
  step KL_L${L}
done

# 4. Bonus: cross-model surprisal — unsteered Qwen scoring Llama's held-out test rollouts (max 8 samples/prompt)
if [ -s ../runs/phase1/rollouts.jsonl ] && [ ! -s $R/qwen_surp_on_llama_test.npz ]; then
  python3 surprisal_features.py --model $M \
    --prompts ../experiments/phase0/prompts_neutral.jsonl ../experiments/phase1/prompts_neutral_extra.jsonl \
    --rollouts ../runs/phase1/rollouts.jsonl --splits test --max_samples 8 \
    --batch 16 --out $R/qwen_surp_on_llama_test.npz
fi
step CROSS_SURP_DONE
step ALL_DONE_P2_S1
