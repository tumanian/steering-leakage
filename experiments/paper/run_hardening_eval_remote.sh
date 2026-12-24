#!/bin/bash
# Remote runner for Clean-1024 Hardening Job H2:
#   - ModernBERT-base (max_len=1024, --mask_lexicon) across L0, L2, L3 (Llama, Qwen, Joint L+Qm; 3 seeds on L2 & L3)
#   - rand_vs_unsteered controls (Llama & Qwen on L0, L2, L3)
#   - Mistral-7B-v0.3 zero-shot 4-emotion Yes/No judges (Llama-8B & Qwen-7B, max_len=1280)
set -euo pipefail
cd ~/steering_leakage/src
C1024=../runs/paper/clean1024
H=../runs/paper/clean1024_hardening
mkdir -p $H
step(){ echo "$* $(date -u +%T)" | tee -a $H/STEPS_heval; }
step START_HARDENING_EVAL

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

run_mb(){
  local tag=$1 tr_path=$2 alpha=$3 task=$4 seed=$5 lv=$6 bs=${7:-16}
  local out_val=$H/pred_val_${tag}_s${seed}.jsonl
  local out_l=$H/pred_${tag}_toL_s${seed}.jsonl
  local out_q=$H/pred_${tag}_toQm_s${seed}.jsonl
  local out_m=$H/pred_${tag}_toM_s${seed}.jsonl
  if [ -s "$out_l" ] && [ -s "$out_q" ] && [ -s "$out_m" ]; then
    return 0
  fi
  $PY train_bert.py --rollouts "$tr_path" --alpha "$alpha" --task "$task" \
    --model $MB --max_len 1024 --bs "$bs" --epochs 3 --seed "$seed" --mask_lexicon $LEX \
    --out "$out_val" \
    --eval_extra "$H/eval_llama_${lv}.jsonl" "$H/eval_qwen06_${lv}.jsonl" "$H/eval_mistral_${lv}.jsonl" \
    --out_extra "$out_l" "$out_q" "$out_m" --score_all_extra || \
  $PY train_bert.py --rollouts "$tr_path" --alpha "$alpha" --task "$task" \
    --model $MB --max_len 1024 --bs 8 --epochs 3 --seed "$seed" --mask_lexicon $LEX \
    --out "$out_val" \
    --eval_extra "$H/eval_llama_${lv}.jsonl" "$H/eval_qwen06_${lv}.jsonl" "$H/eval_mistral_${lv}.jsonl" \
    --out_extra "$out_l" "$out_q" "$out_m" --score_all_extra
}

# 1. L0 (seed=0)
run_mb L0_L   $C1024/llama_rollouts_1024.jsonl  0.5  steer_vs_unsteered 0 L0 16
step DONE_MB_L0_L
run_mb L0_Qm  $C1024/qwen06_rollouts_1024.jsonl 0.06 steer_vs_unsteered 0 L0 16
step DONE_MB_L0_Qm
run_mb L0_LQm $H/joint_LQm_L0_1024.jsonl        0    steer_vs_unsteered 0 L0 16
step DONE_MB_L0_LQm

# 2. L2 (L seed=0, Qm seed=0, Joint L+Qm seeds 0/1/2)
run_mb L2_L   $C1024/llama_L2_1024.jsonl  0.5  steer_vs_unsteered 0 L2 16
run_mb L2_Qm  $C1024/qwen06_L2_1024.jsonl 0.06 steer_vs_unsteered 0 L2 16
for S in 0 1 2; do
  run_mb L2_LQm $H/joint_LQm_L2_1024.jsonl 0 steer_vs_unsteered $S L2 16
done
step DONE_MB_L2_ALL

# 3. L3_pure_code (L seed=0, Qm seed=0, Joint L+Qm seeds 0/1/2)
run_mb L3_L   $H/llama_L3_1024.jsonl      0.5  steer_vs_unsteered 0 L3 16
run_mb L3_Qm  $H/qwen06_L3_1024.jsonl     0.06 steer_vs_unsteered 0 L3 16
for S in 0 1 2; do
  run_mb L3_LQm $H/joint_LQm_L3_1024.jsonl 0 steer_vs_unsteered $S L3 16
done
step DONE_MB_L3_ALL

# 4. rand_vs_unsteered controls (L & Qm across L0, L2, L3)
run_mb rand_L0_L  $H/llama_rand_train_L0.jsonl  0.5  rand_vs_unsteered 0 L0 16
run_mb rand_L0_Qm $H/qwen06_rand_train_L0.jsonl 0.06 rand_vs_unsteered 0 L0 16
run_mb rand_L2_L  $H/llama_rand_train_L2.jsonl  0.5  rand_vs_unsteered 0 L2 16
run_mb rand_L2_Qm $H/qwen06_rand_train_L2.jsonl 0.06 rand_vs_unsteered 0 L2 16
run_mb rand_L3_L  $H/llama_rand_train_L3.jsonl  0.5  rand_vs_unsteered 0 L3 16
run_mb rand_L3_Qm $H/qwen06_rand_train_L3.jsonl 0.06 rand_vs_unsteered 0 L3 16
step DONE_MB_RAND_ALL

# 5. Mistral Zero-Shot 4-emotion Yes/No Judges
JINP=$H/mistral_judge_inputs_4emo_1024_mask0.jsonl
if [ ! -s $H/judge_llama8b_mistral_4emo_1024.jsonl ]; then
  $PY paper_stage2d_4emo_judge.py --inputs $JINP --model meta-llama/Llama-3.1-8B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 8 --out $H/judge_llama8b_mistral_4emo_1024.jsonl || \
  $PY paper_stage2d_4emo_judge.py --inputs $JINP --model meta-llama/Llama-3.1-8B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 4 --out $H/judge_llama8b_mistral_4emo_1024.jsonl
fi
step DONE_MISTRAL_JUDGE_LLAMA8B

if [ ! -s $H/judge_qwen7b_mistral_4emo_1024.jsonl ]; then
  $PY paper_stage2d_4emo_judge.py --inputs $JINP --model Qwen/Qwen2.5-7B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 8 --out $H/judge_qwen7b_mistral_4emo_1024.jsonl || \
  $PY paper_stage2d_4emo_judge.py --inputs $JINP --model Qwen/Qwen2.5-7B-Instruct \
    --max_len 1280 --max_resp_chars 6000 --bs 4 --out $H/judge_qwen7b_mistral_4emo_1024.jsonl
fi
step DONE_MISTRAL_JUDGE_QWEN7B

step ALL_DONE_HARDENING_EVAL
