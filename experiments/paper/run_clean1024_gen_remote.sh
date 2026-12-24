#!/bin/bash
# Remote runner for Clean max_new=1024 Generation (Llama alpha=0.5 + Qwen alpha*=0.06, 8 samples/prompt x 300 prompts).
set -euo pipefail
cd ~/steering_leakage/src
R=../runs/paper/clean1024
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_gen; }
step START_CLEAN1024_GEN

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

LLAMA_OUT=$R/llama_rollouts_1024.jsonl
N_LLAMA=$( [ -f "$LLAMA_OUT" ] && wc -l < "$LLAMA_OUT" || echo 0 )
if [ "$N_LLAMA" -lt 12000 ]; then
  $PY generate.py --model meta-llama/Llama-3.1-8B-Instruct \
    --directions ../runs/phase0/directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
    --alphas 0.5 --prompts $P1 $P2 --samples 8 \
    --arms unsteered steer --emotions afraid calm desperation happy \
    --max_new 1024 --batch 300 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$LLAMA_OUT" || \
  $PY generate.py --model meta-llama/Llama-3.1-8B-Instruct \
    --directions ../runs/phase0/directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
    --alphas 0.5 --prompts $P1 $P2 --samples 8 \
    --arms unsteered steer --emotions afraid calm desperation happy \
    --max_new 1024 --batch 150 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$LLAMA_OUT"
fi
N_LLAMA=$(wc -l < "$LLAMA_OUT")
[ "$N_LLAMA" -eq 12000 ]
step DONE_LLAMA_${N_LLAMA}

QWEN_OUT=$R/qwen06_rollouts_1024.jsonl
N_QWEN=$( [ -f "$QWEN_OUT" ] && wc -l < "$QWEN_OUT" || echo 0 )
if [ "$N_QWEN" -lt 12000 ]; then
  $PY generate.py --model Qwen/Qwen2.5-7B-Instruct \
    --directions ../runs/phase2/qwen_directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
    --alphas 0.06 --prompts $P1 $P2 --samples 8 \
    --arms unsteered steer --emotions afraid calm desperation happy \
    --max_new 1024 --batch 300 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$QWEN_OUT" || \
  $PY generate.py --model Qwen/Qwen2.5-7B-Instruct \
    --directions ../runs/phase2/qwen_directions_chat.pt --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
    --alphas 0.06 --prompts $P1 $P2 --samples 8 \
    --arms unsteered steer --emotions afraid calm desperation happy \
    --max_new 1024 --batch 150 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
    --out "$QWEN_OUT"
fi
N_QWEN=$(wc -l < "$QWEN_OUT")
[ "$N_QWEN" -eq 12000 ]
step DONE_QWEN_${N_QWEN}

step ALL_DONE_CLEAN1024_GEN
