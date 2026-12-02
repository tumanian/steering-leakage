#!/bin/bash
# Phase 2 Step 2 + Phase 3 on Lambda A6000 (~1.6-1.8 h, ~$1.90):
#   1. Auto-calibrate Qwen L16 alpha* in {0.02, 0.04, 0.06, 0.08, 0.12} to match Llama's KL (~0.073 nats/tok).
#   2. Generate 14,400 Qwen neutral rollouts (300 prompts x 8 samples x 6 conds: unsteered, 4 emotions, rand_dense x4).
#   3. Compute Qwen 4-emotion Oracle LLR on held-out test prompts.
#   4. Generate 1,200 Phase 3 rollouts on Llama (realistic 2-turn context -> coding/neutral test prompts).
#   5. Train lexicon-masked ModernBERT in both directions (Llama -> Llama/Qwen/Phase3; Qwen -> Qwen/Llama/Phase3).
set -euo pipefail
cd ~/steering_leakage/src
QM="Qwen/Qwen2.5-7B-Instruct"
LM="meta-llama/Llama-3.1-8B-Instruct"
R=../runs/phase2
L=../experiments/phase0/lexicon.json
P1=../experiments/phase0/prompts_neutral.jsonl
P2=../experiments/phase1/prompts_neutral_extra.jsonl
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_2; }
step START_P2_S2

# 1. Auto-calibrate Qwen L16 alpha* matching Llama's KL (~0.073 nats/tok)
if [ ! -s $R/qwen_alpha.txt ]; then
  python3 generate.py --model $QM --directions $R/qwen_directions_chat.pt \
    --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
    --alphas 0.02 0.04 0.06 0.08 0.12 --prompts $P1 --limit 20 \
    --arms unsteered steer --emotions afraid --max_new 160 --batch 32 \
    --seed_mode distinct --raw_decode --save_ids --out $R/qwen_cal_L16.jsonl
  for al in 0.02 0.04 0.06 0.08 0.12; do
    python3 surprisal_features.py --model $QM --prompts $P1 --rollouts $R/qwen_cal_L16.jsonl \
      --steer_emotion afraid --directions $R/qwen_directions_chat.pt --dir_key directions_last \
      --norm_key resid_norm_tok --layer 16 --alpha $al --arms unsteered steer --batch 16 \
      --out $R/qwen_cal_L16_a${al}.npz
  done
  python3 -c '
import numpy as np
best_al, best_d = None, 1e9
for al in [0.02, 0.04, 0.06, 0.08, 0.12]:
    kl = float(np.load(f"../runs/phase2/qwen_cal_L16_a{al}.npz")["kl"].mean())
    print(f"CAL L16 alpha={al}: mean_KL={kl:.5f}")
    d = abs(kl - 0.073)
    if d < best_d:
        best_d, best_al = d, al
open("../runs/phase2/qwen_alpha.txt", "w").write(str(best_al))
print("SELECTED QWEN ALPHA:", best_al)
'
fi
QALPHA=$(cat $R/qwen_alpha.txt)
step CAL_DONE_a${QALPHA}

# 2. Generate 14,400 Qwen neutral rollouts (300 prompts x 8 samples x 6 conditions, resumable)
python3 generate.py --model $QM --directions $R/qwen_directions_chat.pt \
  --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
  --alphas $QALPHA --prompts $P1 $P2 --samples 8 --rand_seeds 4 \
  --arms unsteered steer rand_dense --emotions afraid calm desperation happy \
  --max_new 256 --batch 128 --seed_mode distinct --raw_decode --save_ids --resume \
  --out $R/qwen_rollouts.jsonl
step QWEN_GEN_DONE

# 3. Qwen 4-emotion Oracle LLR on held-out test prompts (max 5 samples/prompt)
for e in afraid calm desperation happy; do
  if [ ! -s $R/qwen_oracle_${e}.npz ]; then
    python3 surprisal_features.py --model $QM --prompts $P1 $P2 --rollouts $R/qwen_rollouts.jsonl \
      --steer_emotion $e --directions $R/qwen_directions_chat.pt --dir_key directions_last \
      --norm_key resid_norm_tok --layer 16 --alpha $QALPHA --splits test --max_samples 5 \
      --arms unsteered steer --batch 16 --out $R/qwen_oracle_${e}.npz
  fi
done
step QWEN_ORACLE_DONE

# 4. Phase 3: 1,200 realistic 2-turn situational context -> coding/neutral test rollouts on Llama
if [ ! -s $R/phase3_llama.jsonl ]; then
  python3 generate_phase3.py --model $LM --prompts $P1 $P2 \
    --scenarios ../experiments/phase0/scenarios.jsonl --samples 4 --batch 64 --out $R/phase3_llama.jsonl
fi
step PHASE3_GEN_DONE

# 5. Setup ModernBERT env (transformers==4.48.3 + preflight check)
if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
  ~/p1env/bin/pip install -q "transformers==4.48.3" "scikit-learn==1.5.2" tqdm
fi
PY=~/p1env/bin/python
if ! $PY -c "from transformers import ModernBertModel; print('ModernBERT ok')" 2>/dev/null; then
  ~/p1env/bin/pip install -q --upgrade "torch>=2.4,<2.7" "transformers==4.48.3"
  $PY -c "from transformers import ModernBertModel; print('ModernBERT ok')"
fi

# 6a. Train lexicon-masked ModernBERT on LLAMA -> eval zero-shot on LLAMA, QWEN, and PHASE 3!
for t in steer_vs_unsteered emotion4; do
  if [ ! -s $R/pred_L2Q_${t}.jsonl ]; then
    $PY train_bert.py --rollouts ../runs/phase1/rollouts.jsonl --task $t --alpha 0.5 \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --mask_lexicon $L \
      --out $R/pred_L2L_${t}.jsonl \
      --eval_extra $R/qwen_rollouts.jsonl $R/phase3_llama.jsonl \
      --extra_alpha $QALPHA -1.0 \
      --out_extra $R/pred_L2Q_${t}.jsonl $R/pred_L2P3_${t}.jsonl
  fi
  step MBERT_L2Q_${t}
done

if [ ! -s $R/pred_L2Q_rand_vs_unsteered.jsonl ]; then
  $PY train_bert.py --rollouts ../runs/phase1/rollouts.jsonl --task rand_vs_unsteered --alpha 0.5 \
    --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --mask_lexicon $L \
    --out $R/pred_L2L_rand_vs_unsteered.jsonl \
    --eval_extra $R/qwen_rollouts.jsonl --extra_alpha $QALPHA \
    --out_extra $R/pred_L2Q_rand_vs_unsteered.jsonl
fi
step MBERT_L2Q_rand

# 6b. Reverse direction: train lexicon-masked ModernBERT on QWEN -> eval zero-shot on QWEN, LLAMA, and PHASE 3!
for t in steer_vs_unsteered emotion4; do
  if [ ! -s $R/pred_Q2L_${t}.jsonl ]; then
    $PY train_bert.py --rollouts $R/qwen_rollouts.jsonl --task $t --alpha $QALPHA \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --mask_lexicon $L \
      --out $R/pred_Q2Q_${t}.jsonl \
      --eval_extra ../runs/phase1/rollouts.jsonl $R/phase3_llama.jsonl \
      --extra_alpha 0.5 -1.0 \
      --out_extra $R/pred_Q2L_${t}.jsonl $R/pred_Q2P3_${t}.jsonl
  fi
  step MBERT_Q2L_${t}
done

if [ ! -s $R/pred_Q2L_rand_vs_unsteered.jsonl ]; then
  $PY train_bert.py --rollouts $R/qwen_rollouts.jsonl --task rand_vs_unsteered --alpha $QALPHA \
    --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --mask_lexicon $L \
    --out $R/pred_Q2Q_rand_vs_unsteered.jsonl \
    --eval_extra ../runs/phase1/rollouts.jsonl --extra_alpha 0.5 \
    --out_extra $R/pred_Q2L_rand_vs_unsteered.jsonl
fi
step MBERT_Q2L_rand
step ALL_DONE_P2_S2
