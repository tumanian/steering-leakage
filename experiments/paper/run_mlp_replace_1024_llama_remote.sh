#!/bin/bash
# Remote runner for Llama-3.1-8B-IT max_new=1024 MLP Replacement + "Who are you?" (512)
# + Same-Family (Llama-8B) & Cross-Family (Qwen-7B) Zero-Shot Yes/No Judge (L0 & closed-fence L2).
set -euo pipefail
cd ~/steering_leakage/src
OUT=../runs/paper/mlp_replace_1024_llama
mkdir -p "$OUT"

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" "huggingface_hub>=0.26" scikit-learn scipy tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

$PY -c 'import torch, transformers; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), "tf:", transformers.__version__)'

$PY endstateA_mlp_replace_1024_llama.py \
  --mode gpu \
  --out_dir "$OUT" \
  --steps_file "$OUT/STEPS_m1024_l" \
  --max_new 1024 \
  --n_samples 3 \
  --batch_size 48 \
  --judge_bs 16 \
  --judge_max_len 1536 \
  --judge_max_resp_chars 6000
