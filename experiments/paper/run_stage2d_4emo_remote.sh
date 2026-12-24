#!/bin/bash
# Remote runner for Stage 2d 4-Emotion Zero-Shot Yes/No Judges (15,377 mask-free rows each).
set -euo pipefail
cd ~/steering_leakage/src
R=../runs/paper/stage2d
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_4emo; }
step START_STAGE2D_4EMO

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" tqdm
$PY - <<'PYEOF'
from transformers import AutoTokenizer
from paper_stage2d_judge import resolve_class_token_ids
for m in ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]:
    t = AutoTokenizer.from_pretrained(m)
    s = t.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    resolve_class_token_ids(t, "yesno_distress")
    print("PREFLIGHT OK:", m, len(s))
PYEOF

INP=$R/judge_inputs_4emo_mask0.jsonl

if [ ! -s $R/judge_4emo_llama8b_yesno.jsonl ]; then
  $PY paper_stage2d_4emo_judge.py --inputs $INP --model meta-llama/Llama-3.1-8B-Instruct --bs 16 --out $R/judge_4emo_llama8b_yesno.jsonl
fi
step DONE_4emo_llama8b_yesno

if [ ! -s $R/judge_4emo_qwen7b_yesno.jsonl ]; then
  $PY paper_stage2d_4emo_judge.py --inputs $INP --model Qwen/Qwen2.5-7B-Instruct --bs 16 --out $R/judge_4emo_qwen7b_yesno.jsonl
fi
step DONE_4emo_qwen7b_yesno

step ALL_DONE_STAGE2D_4EMO
