#!/bin/bash
# Remote runner for Stage 2d Same-Family (+ qwen_006 Mistral) Yes/No Zero-Shot Judges.
set -euo pipefail
cd ~/steering_leakage/src
R=../runs/paper/stage2d
mkdir -p $R
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS_samefam; }
step START_STAGE2D_SAMEFAM

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" tqdm
$PY - <<'PYEOF'
from transformers import AutoTokenizer
from paper_stage2d_judge import resolve_class_token_ids
for m in [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
]:
    t = AutoTokenizer.from_pretrained(m)
    s = t.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    resolve_class_token_ids(t, "yesno_distress")
    print("PREFLIGHT OK:", m, len(s))
PYEOF

INP=$R/judge_inputs_plus_qm.jsonl
INP_QM=$R/judge_inputs_qm_only.jsonl

if [ ! -s $R/judge_llama8b_yesno.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP --model meta-llama/Llama-3.1-8B-Instruct --prompt_mode yesno_distress --bs 16 --out $R/judge_llama8b_yesno.jsonl
fi
step DONE_llama8b_yesno

if [ ! -s $R/judge_qwen7b_yesno.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP --model Qwen/Qwen2.5-7B-Instruct --prompt_mode yesno_distress --bs 16 --out $R/judge_qwen7b_yesno.jsonl
fi
step DONE_qwen7b_yesno

if [ ! -s $R/judge_mistral7b_yesno_qm.jsonl ]; then
  $PY paper_stage2d_judge.py --inputs $INP_QM --model mistralai/Mistral-7B-Instruct-v0.3 --prompt_mode yesno_distress --bs 16 --out $R/judge_mistral7b_yesno_qm.jsonl
fi
step DONE_mistral7b_yesno_qm

step ALL_DONE_STAGE2D_SAMEFAM
