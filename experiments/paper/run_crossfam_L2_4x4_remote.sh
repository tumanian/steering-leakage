#!/bin/bash
# Remote runner for Cross-Family L2 (Coding-Only) 4x4 Behavioral + Mechanistic Probe.
set -euo pipefail
cd ~/steering_leakage/src
OUT=../runs/paper/crossfam_L2_4x4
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

$PY endstateA_crossfam_L2_4x4.py \
  --out_dir "$OUT" \
  --steps_file "$OUT/STEPS_cfl2" \
  --p1_bs 16 \
  --p2a_bs 4 \
  --p2b_bs 2 \
  --bare_bs 8 \
  --judge_grad_bs 1 \
  --max_per_prompt 4 \
  --max_len 1024 \
  --max_resp_chars 6000
