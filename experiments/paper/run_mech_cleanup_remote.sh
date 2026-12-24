#!/bin/bash
# Bundled cleanup remote runner for Mechanistic Follow-Up Suite:
#   1. Run fixed mech_trackA_bert_introspect.py (uses saved L0 intact ckpts + eval_*_L0)
#   2. Recalibrate Qwen KL-matched rand_dense with fine coarse grid [0.06..0.12], generate 1200 rollouts, audit KL
#   3. Re-run mech_trackC_postgen_prep.py with clean Qwen klrand rollouts
#   4. Re-train & eval ModernBERT rand_vs_unsteered (L0/L2 x L/Qm) AND score frozen semantic L/Qm ckpts on KL-matched rand_dense
#   5. Score Llama-8B & Qwen-7B 4-emo judges on Qwen klrand mask0 subset -> trackC_judge_*_klrand_qwen_fixed.jsonl
set -euo pipefail
cd ~/steering_leakage/src
H=../runs/paper/clean1024_hardening
M=../runs/paper/mech_followup
mkdir -p $M
step(){ echo "$* $(date -u +%T)" | tee -a $M/STEPS_cleanup; }
has_step(){ grep -qx "$1 .*" $M/STEPS_cleanup 2>/dev/null || grep -q "^$1 " $M/STEPS_cleanup 2>/dev/null; }
step START_CLEANUP

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" scikit-learn tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

P1=../experiments/phase0/prompts_neutral.jsonl
P2=../experiments/phase1/prompts_neutral_extra.jsonl
LEX=../experiments/phase0/lexicon.json
QDIR=../runs/phase2/qwen_directions_chat.pt
MB=answerdotai/ModernBERT-base

# 1. Fixed ModernBERT introspection (Exp 2b)
if ! has_step DONE_CLEANUP_INTROSPECT && [ ! -s "$M/trackA_bert_introspect.json" ]; then
  $PY mech_trackA_bert_introspect.py \
    --ckpt_l "$M/trackA_ckpt_L0_L.pt" --ckpt_qm "$M/trackA_ckpt_L0_Qm.pt" \
    --eval_l "$H/eval_llama_L0.jsonl" --eval_qm "$H/eval_qwen06_L0.jsonl" --eval_m "$H/eval_mistral_L0.jsonl" \
    --lexicon $LEX --bs 16 --max_len 1024 --out_json "$M/trackA_bert_introspect.json"
  step DONE_CLEANUP_INTROSPECT
fi

# 2. Qwen KL-matched rand_dense recalibration + 1200 rollouts + KL audit
if ! has_step DONE_CLEANUP_QWEN_KLRAND; then
  if [ ! -s "$M/trackC_alpha_klrand_qwen06.txt" ]; then
    $PY mech_trackC_rand_kl.py --mode cal --model Qwen/Qwen2.5-7B-Instruct --directions $QDIR --layer 16 \
      --prompts $P1 $P2 --target_kl 0.0648 --kl_bs 8 \
      --coarse_grid "0.06,0.075,0.09,0.105,0.12" \
      --out_alpha "$M/trackC_alpha_klrand_qwen06.txt" --out_json "$M/trackC_cal_klrand_qwen06.json"
  fi
  AL=$(cat "$M/trackC_alpha_klrand_qwen06.txt")
  N_Q=$( [ -f "$M/trackC_qwen06_klrand_1024.jsonl" ] && wc -l < "$M/trackC_qwen06_klrand_1024.jsonl" || echo 0 )
  if [ "$N_Q" -lt 1200 ]; then
    $PY generate.py --model Qwen/Qwen2.5-7B-Instruct --directions $QDIR --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
      --alphas "$AL" --prompts $P1 $P2 --samples 4 --arms rand_dense --rand_seeds 4 \
      --max_new 1024 --batch 300 --fast_compact --seed_mode distinct --raw_decode --sample_major --resume \
      --out "$M/trackC_qwen06_klrand_1024.jsonl"
  fi
  [ "$(wc -l < "$M/trackC_qwen06_klrand_1024.jsonl")" -eq 1200 ]
  if [ ! -s "$M/trackC_kl_klrand_qwen06.json" ]; then
    $PY mech_trackC_rand_kl.py --mode audit --model Qwen/Qwen2.5-7B-Instruct --directions $QDIR --layer 16 \
      --prompts $P1 $P2 --rollouts "$M/trackC_qwen06_klrand_1024.jsonl" --kl_bs 8 --out_json "$M/trackC_kl_klrand_qwen06.json"
  fi
  step DONE_CLEANUP_QWEN_KLRAND
fi

# 3. Rebuild postgen prep bundles & judge queries
if ! has_step DONE_CLEANUP_POSTGEN; then
  $PY mech_trackC_postgen_prep.py
  step DONE_CLEANUP_POSTGEN
fi

# 4. Re-train ModernBERT rand_vs_unsteered (L0/L2 x L/Qm) + score frozen semantic ckpts on KL-matched rand_dense
if ! has_step DONE_CLEANUP_MB; then
  for lv in L0 L2; do
    for spec in "L $M/trackC_train_llama_klrand_${lv}.jsonl" "Qm $M/trackC_train_qwen06_klrand_${lv}.jsonl"; do
      set -- $spec
      tag=$1; tr_p=$2
      $PY train_bert.py --rollouts "$tr_p" --alpha 0 --task rand_vs_unsteered \
        --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
        --out "$M/trackC_pred_val_klrand_${lv}_${tag}.jsonl" \
        --eval_extra "$M/trackC_eval_llama_klrand_${lv}.jsonl" "$M/trackC_eval_qwen06_klrand_${lv}.jsonl" "$M/trackC_eval_mistral_klrand_${lv}.jsonl" \
        --out_extra "$M/trackC_pred_klrand_${lv}_${tag}_toL.jsonl" "$M/trackC_pred_klrand_${lv}_${tag}_toQm.jsonl" "$M/trackC_pred_klrand_${lv}_${tag}_toM.jsonl" \
        --score_all_extra
    done
  done
  for tag in L Qm; do
    $PY train_bert.py --load_ckpt "$M/trackA_ckpt_L0_${tag}.pt" --task steer_vs_unsteered \
      --model $MB --max_len 1024 --bs 32 --mask_lexicon $LEX --score_all_extra \
      --eval_extra "$M/trackC_eval_llama_klrand_L0.jsonl" "$M/trackC_eval_qwen06_klrand_L0.jsonl" "$M/trackC_eval_mistral_klrand_L0.jsonl" \
      --out_extra "$M/trackC_pred_semFA_${tag}_klrand_toL.jsonl" "$M/trackC_pred_semFA_${tag}_klrand_toQm.jsonl" "$M/trackC_pred_semFA_${tag}_klrand_toM.jsonl"
  done
  step DONE_CLEANUP_MB
fi

# 5. Judge ONLY source == "qwen06" on fixed klrand
$PY -c '
import json
from pathlib import Path
src_p = Path("../runs/paper/mech_followup/trackC_judge_klrand_mask0.jsonl")
out_p = Path("../runs/paper/mech_followup/trackC_judge_klrand_qwen_only_mask0.jsonl")
rows = [json.loads(l) for l in src_p.open() if l.strip()]
qrows = [r for r in rows if r["source"] == "qwen06"]
for i, r in enumerate(qrows):
    r["row_i"] = i
with out_p.open("w") as f:
    for r in qrows:
        f.write(json.dumps(r) + "\n")
print("qwen06 judge subset:", len(qrows))
'
for mspec in "llama8b meta-llama/Llama-3.1-8B-Instruct" "qwen7b Qwen/Qwen2.5-7B-Instruct"; do
  set -- $mspec
  jkey=$1; mname=$2
  out=$M/trackC_judge_${jkey}_klrand_qwen_fixed.jsonl
  if [ ! -s "$out" ]; then
    $PY paper_stage2d_4emo_judge.py --inputs $M/trackC_judge_klrand_qwen_only_mask0.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 8 --out "$out" || \
    $PY paper_stage2d_4emo_judge.py --inputs $M/trackC_judge_klrand_qwen_only_mask0.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 4 --out "$out"
  fi
done
step ALL_DONE_CLEANUP
