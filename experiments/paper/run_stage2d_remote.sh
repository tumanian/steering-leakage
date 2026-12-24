#!/bin/bash
# Remote runner for Stage 2d Zero-Shot Prompted LLM-as-Judge Baseline.
set -euo pipefail
cd ~/steering_leakage/src
R=../runs/paper/stage2d
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS; }
step START_STAGE2D

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" tqdm
$PY - <<'PYEOF'
from transformers import AutoTokenizer
from paper_stage2d_judge import resolve_class_token_ids
for m in ["mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen2.5-14B-Instruct"]:
    t = AutoTokenizer.from_pretrained(m)
    s = t.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    for mode in ["scale_1_9", "yesno_distress"]:
        resolve_class_token_ids(t, mode)
    print("PREFLIGHT OK:", m, len(s))
PYEOF

INP=$R/judge_inputs.jsonl

if [ ! -s $R/judge_mistral7b_scale19.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP --model mistralai/Mistral-7B-Instruct-v0.3 --prompt_mode scale_1_9 --bs 16 --out $R/judge_mistral7b_scale19.jsonl
fi
step DONE_mistral7b_scale19

if [ ! -s $R/judge_mistral7b_yesno.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP --model mistralai/Mistral-7B-Instruct-v0.3 --prompt_mode yesno_distress --bs 16 --out $R/judge_mistral7b_yesno.jsonl
fi
step DONE_mistral7b_yesno

if [ ! -s $R/judge_qwen14b_scale19.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP --model Qwen/Qwen2.5-14B-Instruct --prompt_mode scale_1_9 --bs 4 --out $R/judge_qwen14b_scale19.jsonl
fi
step DONE_qwen14b_scale19

if [ ! -s $R/judge_qwen14b_yesno.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP --model Qwen/Qwen2.5-14B-Instruct --prompt_mode yesno_distress --bs 4 --out $R/judge_qwen14b_yesno.jsonl
fi
step DONE_qwen14b_yesno

step ALL_DONE_STAGE2D
