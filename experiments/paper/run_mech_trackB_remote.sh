#!/bin/bash
# Remote runner for Mechanistic Follow-Up Track B:
#   - Zero-shot judges on sent_shuf, word_shuf, L3_pure_code
#   - Judge layer curves (logit lens + CV probes), bare-reading h_read·v_e contagion,
#     & Goodfire/andyrdt SAE feature attribution + causal knockout/patching (L0 & L2/n036).
set -euo pipefail
cd ~/steering_leakage/src
M=../runs/paper/mech_followup
mkdir -p $M
step(){ echo "$* $(date -u +%T)" | tee -a $M/STEPS_trackB; }
step START_TRACKB

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" "huggingface_hub>=0.26" scikit-learn tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

# 1. Shuffled L0 + L3 Zero-shot Judges (Llama-8B & Qwen-7B)
for spec in \
  "L0_sent $M/track0_judge_L0_sent_shuf.jsonl" \
  "L0_word $M/track0_judge_L0_word_shuf.jsonl" \
  "L3      $M/track0_judge_L3_mask0.jsonl"
do
  set -- $spec
  tag=$1; inp=$2
  for mspec in "llama8b meta-llama/Llama-3.1-8B-Instruct" "qwen7b Qwen/Qwen2.5-7B-Instruct"; do
    set -- $mspec
    jkey=$1; mname=$2
    out=$M/trackB_judge_${jkey}_${tag}.jsonl
    if [ ! -s "$out" ]; then
      $PY paper_stage2d_4emo_judge.py --inputs "$inp" --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 8 --out "$out" || \
      $PY paper_stage2d_4emo_judge.py --inputs "$inp" --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 4 --out "$out"
    fi
  done
  step DONE_JUDGE_${tag}
done

# 2. Internal layer curves, contagion, & SAE attribution/causal ablation
if ! grep -q '"qwen7b"' "$M/trackB_results.json" 2>/dev/null; then
  $PY mech_trackB_judge_mech_sae.py \
    --judge_lq_inps ../runs/paper/clean1024/judge_inputs_4emo_1024_mask0.jsonl \
    --judge_m_inps  ../runs/paper/clean1024_hardening/mistral_judge_inputs_4emo_1024_mask0.jsonl \
    --prompts ../experiments/phase0/prompts_neutral.jsonl ../experiments/phase1/prompts_neutral_extra.jsonl \
    --bs 8 --max_len 1280 --out_json "$M/trackB_results.json"
fi
step ALL_DONE_TRACKB
