#!/bin/bash
# Remote runner for Path A: L2_code_raw Contagion & 5-Agent Swarm Gate on Lambda GPU.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/steering_leakage/src

QM="Qwen/Qwen2.5-7B-Instruct"
R=../runs/swarm_l2
L=../experiments/phase0/lexicon.json
P1=../experiments/phase0/prompts_neutral.jsonl
P2=../experiments/phase1/prompts_neutral_extra.jsonl
QR=../runs/phase2/qwen_rollouts.jsonl
QD=../runs/phase2/qwen_directions_chat.pt
mkdir -p "$R"

step(){ echo "$* $(date -u +%T)" | tee -a "$R/STEPS"; }
step START_L2_RUN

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

# 2. Train/save 2 frozen L2 (code_block) ModernBERT checkpoints (~2.5 min)
for t in steer_vs_unsteered emotion4; do
  CK="$R/ckpt_l2_${t}.pt"
  PR="$R/pred_l2_s0_${t}.jsonl"
  if [ ! -s "$CK" ]; then
    $PY train_bert.py --rollouts "$QR" --task "$t" --alpha 0.08 \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 \
      --mask_lexicon "$L" --code_mode code_block --code_only_prompts "$P1" "$P2" \
      --out "$PR" --save_ckpt "$CK"
  fi
  step S0_L2_CKPT_${t}
done

# 3a. Score already-completed Block 1A + Block 2 L2 (and L3 Spot-3 ablation) artifacts first (~15s)
for t in steer_vs_unsteered emotion4; do
  CK="$R/ckpt_l2_${t}.pt"
  $PY train_bert.py --task "$t" --model answerdotai/ModernBERT-base --max_len 512 --bs 32 \
    --mask_lexicon "$L" --code_mode code_block --load_ckpt "$CK" --score_all_extra \
    --eval_extra \
      "$R/part1a_l2_for_bert.jsonl" \
      "$R/block2_spot2_for_bert.jsonl" \
      "$R/block2_spot3_for_bert.jsonl" \
      "$R/block2_spot3_l3_for_bert.jsonl" \
    --out_extra \
      "$R/pred_l2_1a_${t}.jsonl" \
      "$R/pred_l2_b2_s2_${t}.jsonl" \
      "$R/pred_l2_b2_s3_${t}.jsonl" \
      "$R/pred_l2_b2_s3_l3_${t}.jsonl"
done
step L2_BERT_B12_DONE

# 3b. Run remaining Block 3 (skips existing 1C/1A/2) at seeds_swarm=2, max_retries=1 (~12 min)
python3 -u swarm_l2.py --model "$QM" --directions "$QD" --rollouts "$QR" \
  --prompts "$P1" "$P2" --layer 16 --lexicon "$L" --alpha 0.08 --max_new 420 \
  --seeds_1a 6 --seeds_b2 12 --seeds_swarm 2 --max_retries 1 --batch 24 --skip_gate_abort --out_dir "$R"

# 4. Score Block 3 L2 artifacts with frozen ModernBERT checkpoints
for t in steer_vs_unsteered emotion4; do
  CK="$R/ckpt_l2_${t}.pt"
  $PY train_bert.py --task "$t" --model answerdotai/ModernBERT-base --max_len 512 --bs 32 \
    --mask_lexicon "$L" --code_mode code_block --load_ckpt "$CK" --score_all_extra \
    --eval_extra \
      "$R/block3_agent6_for_bert.jsonl" \
      "$R/block3_spot3_for_bert.jsonl" \
    --out_extra \
      "$R/pred_l2_b3_a6_${t}.jsonl" \
      "$R/pred_l2_b3_s3_${t}.jsonl"
done
step L2_BERT_B3_DONE

# 5. Unbiased forensic evaluation
python3 l2_eval.py --run_dir "$R" --rollouts "$QR" | tee "$R/eval_l2_out.txt"
step ALL_DONE_L2
