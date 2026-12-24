#!/bin/bash
# Remote runner for post-tokenization shuffled vs. original ModernBERT-base (L2 & L0)
# + hidden dimension analysis.
set -euo pipefail
cd ~/steering_leakage/src
OUT=../runs/paper/bert_tokshuf_dims
mkdir -p "$OUT"
step(){ echo "$* $(date -u +%T)" | tee -a "$OUT/STEPS"; }

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" scikit-learn scipy tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

$PY bert_tokshuf_train_and_dims.py \
  --out_dir "$OUT" \
  --max_len 1024 \
  --bs 16 \
  --eval_bs 32 \
  --epochs 3 \
  --lr 3e-5 \
  --weight_decay 0.01 \
  --seed 0 \
  --resume \
  --steps_file "$OUT/STEPS"
