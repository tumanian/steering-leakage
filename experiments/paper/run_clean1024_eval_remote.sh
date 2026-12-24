#!/bin/bash
# Remote runner for Clean max_new=1024 Eval: 4 ModernBERT-base (max_len=1024) + 2 Yes/No Judges (max_len=1280).
set -euo pipefail
cd ~/steering_leakage/src
R=../runs/paper/clean1024
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_eval; }
step START_CLEAN1024_EVAL

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" scikit-learn tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

LEX=../experiments/phase0/lexicon.json
MB=answerdotai/ModernBERT-base

# 1. L0 Llama (alpha=0.5) -> L2L, L2Qm
if [ ! -s $R/pred_mb_L0_L2L.jsonl ] || [ ! -s $R/pred_mb_L0_L2Qm.jsonl ]; then
  $PY train_bert.py --rollouts $R/llama_rollouts_1024.jsonl --alpha 0.5 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L0_L2L.jsonl \
    --eval_extra $R/qwen06_rollouts_1024.jsonl --extra_alpha 0.06 --out_extra $R/pred_mb_L0_L2Qm.jsonl || \
  $PY train_bert.py --rollouts $R/llama_rollouts_1024.jsonl --alpha 0.5 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 8 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L0_L2L.jsonl \
    --eval_extra $R/qwen06_rollouts_1024.jsonl --extra_alpha 0.06 --out_extra $R/pred_mb_L0_L2Qm.jsonl
fi
step DONE_MB_L0_LLAMA

# 2. L0 Qwen (alpha=0.06) -> Qm2Qm, Qm2L
if [ ! -s $R/pred_mb_L0_Qm2Qm.jsonl ] || [ ! -s $R/pred_mb_L0_Qm2L.jsonl ]; then
  $PY train_bert.py --rollouts $R/qwen06_rollouts_1024.jsonl --alpha 0.06 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L0_Qm2Qm.jsonl \
    --eval_extra $R/llama_rollouts_1024.jsonl --extra_alpha 0.5 --out_extra $R/pred_mb_L0_Qm2L.jsonl || \
  $PY train_bert.py --rollouts $R/qwen06_rollouts_1024.jsonl --alpha 0.06 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 8 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L0_Qm2Qm.jsonl \
    --eval_extra $R/llama_rollouts_1024.jsonl --extra_alpha 0.5 --out_extra $R/pred_mb_L0_Qm2L.jsonl
fi
step DONE_MB_L0_QWEN

# 3. L2 Llama (alpha=0.5) -> L2L, L2Qm
if [ ! -s $R/pred_mb_L2_L2L.jsonl ] || [ ! -s $R/pred_mb_L2_L2Qm.jsonl ]; then
  $PY train_bert.py --rollouts $R/llama_L2_1024.jsonl --alpha 0.5 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L2_L2L.jsonl \
    --eval_extra $R/qwen06_L2_1024.jsonl --extra_alpha 0.06 --out_extra $R/pred_mb_L2_L2Qm.jsonl || \
  $PY train_bert.py --rollouts $R/llama_L2_1024.jsonl --alpha 0.5 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 8 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L2_L2L.jsonl \
    --eval_extra $R/qwen06_L2_1024.jsonl --extra_alpha 0.06 --out_extra $R/pred_mb_L2_L2Qm.jsonl
fi
step DONE_MB_L2_LLAMA

# 4. L2 Qwen (alpha=0.06) -> Qm2Qm, Qm2L
if [ ! -s $R/pred_mb_L2_Qm2Qm.jsonl ] || [ ! -s $R/pred_mb_L2_Qm2L.jsonl ]; then
  $PY train_bert.py --rollouts $R/qwen06_L2_1024.jsonl --alpha 0.06 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L2_Qm2Qm.jsonl \
    --eval_extra $R/llama_L2_1024.jsonl --extra_alpha 0.5 --out_extra $R/pred_mb_L2_Qm2L.jsonl || \
  $PY train_bert.py --rollouts $R/qwen06_L2_1024.jsonl --alpha 0.06 \
    --task steer_vs_unsteered --model $MB --max_len 1024 --bs 8 --epochs 3 --seed 0 --mask_lexicon $LEX \
    --out $R/pred_mb_L2_Qm2Qm.jsonl \
    --eval_extra $R/llama_L2_1024.jsonl --extra_alpha 0.5 --out_extra $R/pred_mb_L2_Qm2L.jsonl
fi
step DONE_MB_L2_QWEN

# 5. Zero-shot 4-emotion Yes/No judges
INP=$R/judge_inputs_4emo_1024_mask0.jsonl

if [ ! -s $R/judge_llama8b_4emo_1024.jsonl ]; then
  $PY paper_stage2d_4emo_judge.py --inputs $INP --model meta-llama/Llama-3.1-8B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 8 --out $R/judge_llama8b_4emo_1024.jsonl || \
  $PY paper_stage2d_4emo_judge.py --inputs $INP --model meta-llama/Llama-3.1-8B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 4 --out $R/judge_llama8b_4emo_1024.jsonl
fi
step DONE_JUDGE_LLAMA8B

if [ ! -s $R/judge_qwen7b_4emo_1024.jsonl ]; then
  $PY paper_stage2d_4emo_judge.py --inputs $INP --model Qwen/Qwen2.5-7B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 8 --out $R/judge_qwen7b_4emo_1024.jsonl || \
  $PY paper_stage2d_4emo_judge.py --inputs $INP --model Qwen/Qwen2.5-7B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 4 --out $R/judge_qwen7b_4emo_1024.jsonl
fi
step DONE_JUDGE_QWEN7B

step ALL_DONE_CLEAN1024_EVAL
