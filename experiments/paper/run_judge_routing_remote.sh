#!/bin/bash
# Remote runner for Zero-Shot Judge Routing & Known-Emotion Direction Projection Probe
# (Llama-3.1-8B-IT judges Qwen-0.6B L0; Qwen2.5-7B-IT judges Llama-3.1-8B L0).
set -euo pipefail
cd ~/steering_leakage/src
OUT=../runs/paper/judge_routing
mkdir -p "$OUT"

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" "huggingface_hub>=0.26" scikit-learn scipy tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

$PY endstateA_judge_routing.py \
  --out_dir "$OUT" \
  --steps_file "$OUT/STEPS_jr" \
  --p1_bs 16 \
  --p2a_bs 4 \
  --p2b_bs 2 \
  --max_len 768 \
  --max_resp_chars 2200
