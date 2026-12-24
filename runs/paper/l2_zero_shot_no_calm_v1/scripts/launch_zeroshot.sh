#!/bin/bash
set -euo pipefail
mkdir -p out
echo "Preparing environment"
python3 -m venv --system-site-packages env
env/bin/python -m pip install -q --disable-pip-version-check --ignore-installed 'protobuf==5.29.3' 'sentencepiece==0.2.0' 'jinja2>=3.1.4' 'MarkupSafe>=2.1.5'
env/bin/python -m pip install -q --disable-pip-version-check 'transformers==4.48.3' 'huggingface_hub>=0.26,<1' accelerate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
env/bin/python -u run_l2_zeroshot_readers.py --max_tokens_per_batch 12288 --max_bs 64 --ckpt_every 4000
