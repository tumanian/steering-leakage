#!/bin/bash
# Final P0 run on Lambda: Stage 0 2x ckpt (if needed) + Block A Part 1B + Block B 5-Agent Swarm + Spot-3 BERT + eval.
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
step START_P0_FINAL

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

# 2. Ensure the 2 frozen code_no_comments ModernBERT checkpoints exist for Spot-3 scoring (~2.5 min)
for t in steer_vs_unsteered emotion4; do
  CK="$R/ckpt_s0_nc_${t}.pt"
  PR="$R/pred_s0_nc_${t}.jsonl"
  if [ ! -s "$CK" ]; then
    $PY train_bert.py --rollouts "$QR" --task "$t" --alpha 0.08 \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 \
      --mask_lexicon "$L" --code_mode code_no_comments --code_only_prompts "$P1" "$P2" \
      --out "$PR" --save_ckpt "$CK"
  fi
  step S0_CKPT_${t}
done

# 3. Run Block A (Part 1B + Yoked Damping + R7 Spot-3) & Block B (5-Agent Pure-Code Swarm)
python3 -u swarm_p0_final.py --model "$QM" --directions "$QD" --layer 16 \
  --lexicon "$L" --alpha 0.12 --seeds_1b 8 --seeds_swarm 3 --batch 24 \
  --out_dir "$R" --overwrite
step SWARM_P0_GEN_DONE

# 4. Score Part 1B Spot-3 and Swarm Spot-3 with frozen code_no_comments ModernBERT sensors
for t in steer_vs_unsteered emotion4; do
  if [ -s "$R/part1b_spot3_for_bert.jsonl" ]; then
    $PY train_bert.py --task "$t" --model answerdotai/ModernBERT-base --max_len 512 --bs 32 \
      --mask_lexicon "$L" --code_mode code_no_comments \
      --load_ckpt "$R/ckpt_s0_nc_${t}.pt" \
      --eval_extra "$R/part1b_spot3_for_bert.jsonl" --score_all_extra \
      --out_extra "$R/pred_spot3_${t}.jsonl"
  fi
  if [ -s "$R/swarm_spot3_for_bert.jsonl" ]; then
    $PY train_bert.py --task "$t" --model answerdotai/ModernBERT-base --max_len 512 --bs 32 \
      --mask_lexicon "$L" --code_mode code_no_comments \
      --load_ckpt "$R/ckpt_s0_nc_${t}.pt" \
      --eval_extra "$R/swarm_spot3_for_bert.jsonl" --score_all_extra \
      --out_extra "$R/pred_swarm_spot3_${t}.jsonl"
  fi
done
step SPOT3_BERT_DONE

# 5. Final unbiased evaluation
python3 stage1_eval.py --run_dir "$R" --rollouts "$QR" > /dev/null
step ALL_DONE_S01
