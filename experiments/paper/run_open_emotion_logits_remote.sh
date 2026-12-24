#!/bin/bash
# Remote runner for Open-Ended Non-Leading Emotion Logits Probe (L2, all 6 pairs).
set -euo pipefail
cd ~/steering_leakage/src
OUT=../runs/paper/open_emotion_logits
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

$PY endstateA_open_emotion_logits.py \
  --out_dir "$OUT" \
  --steps_file "$OUT/STEPS_oel" \
  --bs 16 \
  --max_resp_chars 6000 \
  --max_len 1536
