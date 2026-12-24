#!/bin/bash
# Remote runner for Clean-1024 Hardening Job H1:
#   1. Llama rand_dense (2,400 rows @ max_new=1024) + Llama 1024 test KL audit
#   2. Qwen rand_dense (2,400 rows @ max_new=1024) + Qwen 1024 test KL audit
#   3. Gemma-2-9B-IT chat directions + val KL calibration + test 1024 rollouts (2,880 rows) + Gemma KL audit
set -euo pipefail
cd ~/steering_leakage/src
C1024=../runs/paper/clean1024
H=../runs/paper/clean1024_hardening
mkdir -p $H
step(){ echo "$* $(date -u +%T)" | tee -a $H/STEPS_hgen; }
step START_HARDENING_GEN

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

P1=../experiments/phase0/prompts_neutral.jsonl
P2=../experiments/phase1/prompts_neutral_extra.jsonl
SCEN=../experiments/phase0/scenarios.jsonl

# 1. Llama rand_dense + KL audit
LLAMA_RAND=$H/llama_rand_1024.jsonl
N_LR=$( [ -f "$LLAMA_RAND" ] && wc -l < "$LLAMA_RAND" || echo 0 )
if [ "$N_LR" -lt 2400 ]; then
  $PY generate.py --model meta-llama/Llama-3.1-8B-Instruct \
    --directions ../runs/phase0/directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
    --alphas 0.5 --prompts $P1 $P2 --samples 8 --arms rand_dense --rand_seeds 4 \
    --max_new 1024 --batch 300 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$LLAMA_RAND" || \
  $PY generate.py --model meta-llama/Llama-3.1-8B-Instruct \
    --directions ../runs/phase0/directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
    --alphas 0.5 --prompts $P1 $P2 --samples 8 --arms rand_dense --rand_seeds 4 \
    --max_new 1024 --batch 150 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$LLAMA_RAND"
fi
[ "$(wc -l < "$LLAMA_RAND")" -eq 2400 ]
step DONE_LLAMA_RAND

if [ ! -s $H/kl_audit_llama_1024.json ]; then
  $PY hardening_kl_cal.py --mode audit --model meta-llama/Llama-3.1-8B-Instruct \
    --directions ../runs/phase0/directions_chat.pt --layer 19 --prompts $P1 $P2 \
    --rollouts $C1024/llama_rollouts_1024.jsonl --kl_bs 8 --out_json $H/kl_audit_llama_1024.json
fi
step DONE_KL_LLAMA

# 2. Qwen rand_dense + KL audit
QWEN_RAND=$H/qwen06_rand_1024.jsonl
N_QR=$( [ -f "$QWEN_RAND" ] && wc -l < "$QWEN_RAND" || echo 0 )
if [ "$N_QR" -lt 2400 ]; then
  $PY generate.py --model Qwen/Qwen2.5-7B-Instruct \
    --directions ../runs/phase2/qwen_directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
    --alphas 0.06 --prompts $P1 $P2 --samples 8 --arms rand_dense --rand_seeds 4 \
    --max_new 1024 --batch 300 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$QWEN_RAND" || \
  $PY generate.py --model Qwen/Qwen2.5-7B-Instruct \
    --directions ../runs/phase2/qwen_directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
    --alphas 0.06 --prompts $P1 $P2 --samples 8 --arms rand_dense --rand_seeds 4 \
    --max_new 1024 --batch 150 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$QWEN_RAND"
fi
[ "$(wc -l < "$QWEN_RAND")" -eq 2400 ]
step DONE_QWEN_RAND

if [ ! -s $H/kl_audit_qwen06_1024.json ]; then
  $PY hardening_kl_cal.py --mode audit --model Qwen/Qwen2.5-7B-Instruct \
    --directions ../runs/phase2/qwen_directions_chat.pt --layer 16 --prompts $P1 $P2 \
    --rollouts $C1024/qwen06_rollouts_1024.jsonl --kl_bs 8 --out_json $H/kl_audit_qwen06_1024.json
fi
step DONE_KL_QWEN

# 3. Mistral-7B-Instruct-v0.3 (L19/32, pre-registered fallback)
MIST=mistralai/Mistral-7B-Instruct-v0.3
MIST_DIR=$H/mistral_directions_chat.pt
if [ ! -s $MIST_DIR ]; then
  $PY extract.py --model $MIST --scenarios $SCEN --chat --out $MIST_DIR
fi
step DONE_MISTRAL_EXTRACT

if [ ! -s $H/mistral_alpha_matched.txt ]; then
  $PY hardening_kl_cal.py --mode cal --model $MIST --directions $MIST_DIR --layer 19 \
    --prompts $P1 $P2 --gen_bs 60 --kl_bs 8 \
    --out_alpha $H/mistral_alpha_matched.txt --out_json $H/mistral_cal_val.json
fi
MALPHA=$(cat $H/mistral_alpha_matched.txt)
step DONE_MISTRAL_CAL_${MALPHA}

MIST_OUT=$H/mistral_test_1024.jsonl
N_MS=$( [ -f "$MIST_OUT" ] && wc -l < "$MIST_OUT" || echo 0 )
if [ "$N_MS" -lt 2880 ]; then
  $PY generate.py --model $MIST \
    --directions $MIST_DIR --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
    --alphas $MALPHA --prompts $P1 $P2 --split_filter test --samples 8 \
    --arms unsteered steer rand_dense --emotions afraid calm desperation happy --rand_seeds 4 \
    --max_new 1024 --batch 60 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$MIST_OUT" || \
  $PY generate.py --model $MIST \
    --directions $MIST_DIR --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
    --alphas $MALPHA --prompts $P1 $P2 --split_filter test --samples 8 \
    --arms unsteered steer rand_dense --emotions afraid calm desperation happy --rand_seeds 4 \
    --max_new 1024 --batch 30 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$MIST_OUT"
fi
[ "$(wc -l < "$MIST_OUT")" -eq 2880 ]
step DONE_MISTRAL_TEST_2880

if [ ! -s $H/kl_audit_mistral_1024.json ]; then
  $PY hardening_kl_cal.py --mode audit --model $MIST \
    --directions $MIST_DIR --layer 19 --prompts $P1 $P2 \
    --rollouts $MIST_OUT --kl_bs 8 --out_json $H/kl_audit_mistral_1024.json
fi
step DONE_KL_MISTRAL

step ALL_DONE_HARDENING_GEN
