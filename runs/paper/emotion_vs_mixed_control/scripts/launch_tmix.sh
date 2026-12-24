#!/bin/bash
set -euo pipefail
mkdir -p out checkpoints
echo "Preparing environment"
python3 -m venv --system-site-packages env
env/bin/python -m pip install -q --disable-pip-version-check --ignore-installed 'protobuf==5.29.3' 'sentencepiece==0.2.0' 'jinja2>=3.1.4' 'MarkupSafe>=2.1.5'
env/bin/python -m pip install -q --disable-pip-version-check 'transformers==4.48.3' 'huggingface_hub>=0.26,<1' scikit-learn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
env/bin/python -u train_modernbert_tmix.py
