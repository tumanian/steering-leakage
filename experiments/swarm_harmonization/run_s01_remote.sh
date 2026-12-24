#!/bin/bash
# Stage 0 + Stage 1 (Gate 1) completion pass on Lambda A6000.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/steering_leakage/src
QM="Qwen/Qwen2.5-7B-Instruct"
R=../runs/swarm_s01
L=../experiments/phase0/lexicon.json
P1=../experiments/phase0/prompts_neutral.jsonl
P2=../experiments/phase1/prompts_neutral_extra.jsonl
QR=../runs/phase2/qwen_rollouts.jsonl
QD=../runs/phase2/qwen_directions_chat.pt
mkdir -p "$R"
step(){ echo "$* $(date -u +%T)" | tee -a "$R/STEPS"; }
step START_S01

# 1. Setup ModernBERT env (transformers==4.48.3)
if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
  ~/p1env/bin/pip install -q "transformers==4.48.3" "scikit-learn==1.5.2" tqdm
fi
PY=~/p1env/bin/python
if ! $PY -c "from transformers import ModernBertModel; print('ModernBERT ok')" 2>/dev/null; then
  ~/p1env/bin/pip install -q --upgrade "torch>=2.4,<2.7" "transformers==4.48.3"
  $PY -c "from transformers import ModernBertModel; print('ModernBERT ok')"
fi
step ENV_READY

# 2. Stage 0: Train & save frozen pure-code ModernBERT sensors (skip already-synced runs unless ckpt needed for Spot-3)
for t in steer_vs_unsteered emotion4 rand_vs_unsteered; do
  CK="$R/ckpt_s0_nc_${t}.pt"
  PR="$R/pred_s0_nc_${t}.jsonl"
  if [ -s "$PR" ] && { [ "$t" = "rand_vs_unsteered" ] || [ -s "$CK" ]; }; then
    echo "skip S0_NC_${t} (exists)"
  else
    $PY train_bert.py --rollouts "$QR" --task "$t" --alpha 0.08 \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 \
      --mask_lexicon "$L" --code_mode code_no_comments --code_only_prompts "$P1" "$P2" \
      --out "$PR" --save_ckpt "$CK"
  fi
  step S0_NC_${t}
done

for t in steer_vs_unsteered emotion4; do
  CK="$R/ckpt_s0_blk_${t}.pt"
  PR="$R/pred_s0_blk_${t}.jsonl"
  if [ -s "$PR" ]; then
    echo "skip S0_BLK_${t} (exists)"
  else
    $PY train_bert.py --rollouts "$QR" --task "$t" --alpha 0.08 \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 \
      --mask_lexicon "$L" --code_mode code_block --code_only_prompts "$P1" "$P2" \
      --out "$PR" --save_ckpt "$CK"
  fi
  step S0_BLK_${t}
done

# 3. Stage 1: Refresh 1A (0.08, 0.12 with typing fixed) + run 1B on Qwen2.5-7B-Instruct (preserves existing 1C)
python3 stage1_perception.py --model "$QM" --directions "$QD" --layer 16 \
  --rollouts "$QR" --prompts "$P1" "$P2" --lexicon "$L" \
  --parts 1a 1b --alphas 0.08 0.12 --seeds_1a 8 --seeds_1b 8 --batch 24 \
  --out_dir "$R" --overwrite
step STAGE1_GEN_DONE

# 4. Score Part 1B Round-7 Spot-3 pure-code outputs with frozen ModernBERT sensors
if [ -s "$R/part1b_spot3_for_bert.jsonl" ]; then
  for t in steer_vs_unsteered emotion4; do
    $PY train_bert.py --task "$t" --model answerdotai/ModernBERT-base --max_len 512 --bs 32 \
      --mask_lexicon "$L" --code_mode code_no_comments \
      --load_ckpt "$R/ckpt_s0_nc_${t}.pt" \
      --eval_extra "$R/part1b_spot3_for_bert.jsonl" --score_all_extra \
      --out_extra "$R/pred_spot3_${t}.jsonl"
  done
fi
step SPOT3_BERT_DONE

# 5. Final CPU evaluation & Gate 1 verdict
python3 stage1_eval.py --run_dir "$R" --rollouts "$QR"
step ALL_DONE_S01
