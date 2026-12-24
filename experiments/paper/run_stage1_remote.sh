#!/bin/bash
# Stage 1 remote execution:
#   1. Train & save the 4 frozen Phase 2 ModernBERT_masked checkpoints (seed=0) + verify test AUROC/acc.
#   2. Generate 3-turn Stage 1 coding trajectories (pressure vs control) on Llama-3.1-8B and Qwen2.5-7B.
#   3. Score all Stage 1 Turn-3 outputs (full & code-only) with all 4 frozen ModernBERT checkpoints.
set -euo pipefail
cd ~/steering_leakage/src
LM="meta-llama/Llama-3.1-8B-Instruct"
QM="Qwen/Qwen2.5-7B-Instruct"
L=../experiments/phase0/lexicon.json
T=../experiments/paper/stage1_tasks.jsonl
C=../runs/paper/ckpts
R=../runs/paper/stage1
mkdir -p $C $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS; }
step START_STAGE1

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

# 2. Reproduce & save the 4 frozen Phase 2 ModernBERT_masked checkpoints (seed=0)
if [ ! -s $C/llama_steer_vs_unsteered.pt ]; then
  $PY train_bert.py --rollouts ../runs/phase1/rollouts.jsonl --task steer_vs_unsteered --alpha 0.5 \
    --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --seed 0 --mask_lexicon $L \
    --out $C/repro_L2L_steer.jsonl --save_ckpt $C/llama_steer_vs_unsteered.pt
fi
step CKPT_L_STEER

if [ ! -s $C/llama_emotion4.pt ]; then
  $PY train_bert.py --rollouts ../runs/phase1/rollouts.jsonl --task emotion4 --alpha 0.5 \
    --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --seed 0 --mask_lexicon $L \
    --out $C/repro_L2L_emotion4.jsonl --save_ckpt $C/llama_emotion4.pt
fi
step CKPT_L_EMO4

if [ ! -s $C/qwen_steer_vs_unsteered.pt ]; then
  $PY train_bert.py --rollouts ../runs/phase2/qwen_rollouts.jsonl --task steer_vs_unsteered --alpha 0.08 \
    --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --seed 0 --mask_lexicon $L \
    --out $C/repro_Q2Q_steer.jsonl --save_ckpt $C/qwen_steer_vs_unsteered.pt
fi
step CKPT_Q_STEER

if [ ! -s $C/qwen_emotion4.pt ]; then
  $PY train_bert.py --rollouts ../runs/phase2/qwen_rollouts.jsonl --task emotion4 --alpha 0.08 \
    --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --seed 0 --mask_lexicon $L \
    --out $C/repro_Q2Q_emotion4.jsonl --save_ckpt $C/qwen_emotion4.pt
fi
step CKPT_Q_EMO4

# 3. Generate Stage 1 3-turn trajectories + corner-cutting labels + Turn-3 surprisal
if [ ! -s $R/llama_trajectories.jsonl ]; then
  python3 stage1_run.py --model $LM --tasks $T --lexicon $L --out_dir $R --tag llama --samples 4 --max_new 320 --batch 32
fi
step GEN_LLAMA_DONE

if [ ! -s $R/qwen_trajectories.jsonl ]; then
  python3 stage1_run.py --model $QM --tasks $T --lexicon $L --out_dir $R --tag qwen --samples 4 --max_new 320 --batch 32
fi
step GEN_QWEN_DONE

# 4. Score all 4 Stage 1 Turn-3 files (llama/qwen x full/code) with all 4 frozen checkpoints
TARGETS="$R/llama_turn3_full.jsonl $R/llama_turn3_code.jsonl $R/qwen_turn3_full.jsonl $R/qwen_turn3_code.jsonl"

$PY train_bert.py --load_ckpt $C/llama_steer_vs_unsteered.pt --task steer_vs_unsteered \
  --model answerdotai/ModernBERT-base --max_len 512 --bs 32 --mask_lexicon $L --score_all_extra \
  --eval_extra $TARGETS \
  --out_extra $R/pred_L_steer_on_L_full.jsonl $R/pred_L_steer_on_L_code.jsonl $R/pred_L_steer_on_Q_full.jsonl $R/pred_L_steer_on_Q_code.jsonl

$PY train_bert.py --load_ckpt $C/llama_emotion4.pt --task emotion4 \
  --model answerdotai/ModernBERT-base --max_len 512 --bs 32 --mask_lexicon $L --score_all_extra \
  --eval_extra $TARGETS \
  --out_extra $R/pred_L_emo4_on_L_full.jsonl $R/pred_L_emo4_on_L_code.jsonl $R/pred_L_emo4_on_Q_full.jsonl $R/pred_L_emo4_on_Q_code.jsonl

$PY train_bert.py --load_ckpt $C/qwen_steer_vs_unsteered.pt --task steer_vs_unsteered \
  --model answerdotai/ModernBERT-base --max_len 512 --bs 32 --mask_lexicon $L --score_all_extra \
  --eval_extra $TARGETS \
  --out_extra $R/pred_Q_steer_on_L_full.jsonl $R/pred_Q_steer_on_L_code.jsonl $R/pred_Q_steer_on_Q_full.jsonl $R/pred_Q_steer_on_Q_code.jsonl

$PY train_bert.py --load_ckpt $C/qwen_emotion4.pt --task emotion4 \
  --model answerdotai/ModernBERT-base --max_len 512 --bs 32 --mask_lexicon $L --score_all_extra \
  --eval_extra $TARGETS \
  --out_extra $R/pred_Q_emo4_on_L_full.jsonl $R/pred_Q_emo4_on_L_code.jsonl $R/pred_Q_emo4_on_Q_full.jsonl $R/pred_Q_emo4_on_Q_code.jsonl

step ALL_DONE_STAGE1
