#!/bin/bash
# Remote runner for Mechanistic Follow-Up Track C:
#   1. Audit exact 1024-tok KL of existing norm-matched rand_dense (Llama, Qwen, Mistral)
#   2. Score norm-matched rand_dense on Llama-8B & Qwen-7B zero-shot judges
#   3. Calibrate KL-matched rand_dense (L, Qm, M), generate 1024-tok rollouts, audit KL,
#      prepare L2/eval/judge files, train ModernBERT rand_vs_unsteered, & score judges.
set -euo pipefail
cd ~/steering_leakage/src
H=../runs/paper/clean1024_hardening
M=../runs/paper/mech_followup
mkdir -p $M
step(){ echo "$* $(date -u +%T)" | tee -a $M/STEPS_trackC; }
step START_TRACKC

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
LDIR=../runs/phase0/directions_chat.pt
QDIR=../runs/phase2/qwen_directions_chat.pt
MDIR=$H/mistral_directions_chat.pt

# 1. Norm-matched rand_dense exact KL audits
if [ ! -s $M/trackC_kl_norm_llama.json ]; then
  $PY mech_trackC_rand_kl.py --mode audit --model meta-llama/Llama-3.1-8B-Instruct --directions $LDIR --layer 19 \
    --prompts $P1 $P2 --rollouts $H/llama_rand_1024.jsonl --kl_bs 8 --out_json $M/trackC_kl_norm_llama.json
fi
if [ ! -s $M/trackC_kl_norm_qwen06.json ]; then
  $PY mech_trackC_rand_kl.py --mode audit --model Qwen/Qwen2.5-7B-Instruct --directions $QDIR --layer 16 \
    --prompts $P1 $P2 --rollouts $H/qwen06_rand_1024.jsonl --kl_bs 8 --out_json $M/trackC_kl_norm_qwen06.json
fi
if [ ! -s $M/trackC_kl_norm_mistral.json ]; then
  $PY mech_trackC_rand_kl.py --mode audit --model mistralai/Mistral-7B-Instruct-v0.3 --directions $MDIR --layer 19 \
    --prompts $P1 $P2 --rollouts $H/mistral_test_1024.jsonl --kl_bs 8 --out_json $M/trackC_kl_norm_mistral.json
fi
step DONE_TRACKC_NORM_KL

# 2. Norm-matched rand_dense zero-shot judges
for mspec in "llama8b meta-llama/Llama-3.1-8B-Instruct" "qwen7b Qwen/Qwen2.5-7B-Instruct"; do
  set -- $mspec
  jkey=$1; mname=$2
  out=$M/trackC_judge_${jkey}_rand_norm.jsonl
  if [ ! -s "$out" ]; then
    $PY paper_stage2d_4emo_judge.py --inputs $M/track0_judge_rand_norm_mask0.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 8 --out "$out" || \
    $PY paper_stage2d_4emo_judge.py --inputs $M/track0_judge_rand_norm_mask0.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 4 --out "$out"
  fi
done
step DONE_TRACKC_NORM_JUDGES

# 3. Calibrate + generate KL-matched rand_dense + audit KL
cal_and_gen(){
  local tag=$1 mname=$2 dirp=$3 layer=$4 tkl=$5 sfilt=$6 target_rows=$7
  if [ ! -s $M/trackC_alpha_klrand_${tag}.txt ]; then
    $PY mech_trackC_rand_kl.py --mode cal --model "$mname" --directions "$dirp" --layer "$layer" \
      --prompts $P1 $P2 --target_kl "$tkl" --kl_bs 8 \
      --out_alpha $M/trackC_alpha_klrand_${tag}.txt --out_json $M/trackC_cal_klrand_${tag}.json
  fi
  local al=$(cat $M/trackC_alpha_klrand_${tag}.txt)
  local out_r=$M/trackC_${tag}_klrand_1024.jsonl
  local n_r=$( [ -f "$out_r" ] && wc -l < "$out_r" || echo 0 )
  local sflag=""
  local bs=300
  if [ "$sfilt" != "none" ]; then
    sflag="--split_filter $sfilt"
    bs=60
  fi
  if [ "$n_r" -lt "$target_rows" ]; then
    $PY generate.py --model "$mname" --directions "$dirp" --dir_key directions_last --norm_key resid_norm_tok --layer "$layer" \
      --alphas "$al" --prompts $P1 $P2 $sflag --samples 4 --arms rand_dense --rand_seeds 4 \
      --max_new 1024 --batch "$bs" --fast_compact --seed_mode distinct --raw_decode --sample_major --resume --out "$out_r" || \
    $PY generate.py --model "$mname" --directions "$dirp" --dir_key directions_last --norm_key resid_norm_tok --layer "$layer" \
      --alphas "$al" --prompts $P1 $P2 $sflag --samples 4 --arms rand_dense --rand_seeds 4 \
      --max_new 1024 --batch $((bs/2)) --fast_compact --seed_mode distinct --raw_decode --sample_major --resume --out "$out_r"
  fi
  [ "$(wc -l < "$out_r")" -eq "$target_rows" ]
  if [ ! -s $M/trackC_kl_klrand_${tag}.json ]; then
    $PY mech_trackC_rand_kl.py --mode audit --model "$mname" --directions "$dirp" --layer "$layer" \
      --prompts $P1 $P2 --rollouts "$out_r" --kl_bs 8 --out_json $M/trackC_kl_klrand_${tag}.json
  fi
}

cal_and_gen llama   meta-llama/Llama-3.1-8B-Instruct  $LDIR 19 0.0652 none 1200
step DONE_TRACKC_KLRAND_LLAMA
cal_and_gen qwen06  Qwen/Qwen2.5-7B-Instruct          $QDIR 16 0.0648 none 1200
step DONE_TRACKC_KLRAND_QWEN
cal_and_gen mistral mistralai/Mistral-7B-Instruct-v0.3 $MDIR 19 0.0578 test 240
step DONE_TRACKC_KLRAND_MISTRAL

# 4. Prep L2 + eval + judge queries from KL-matched rand_dense
$PY mech_trackC_postgen_prep.py
step DONE_TRACKC_POSTGEN_PREP

# 5. Train ModernBERT rand_vs_unsteered at matched KL (L0 & L2) + eval across L, Qm, M
MB=answerdotai/ModernBERT-base
for lv in L0 L2; do
  for spec in "L $M/trackC_train_llama_klrand_${lv}.jsonl" "Qm $M/trackC_train_qwen06_klrand_${lv}.jsonl"; do
    set -- $spec
    tag=$1; tr_p=$2
    if [ ! -s "$M/trackC_pred_klrand_${lv}_${tag}_toM.jsonl" ]; then
      $PY train_bert.py --rollouts "$tr_p" --alpha 0 --task rand_vs_unsteered \
        --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
        --out "$M/trackC_pred_val_klrand_${lv}_${tag}.jsonl" \
        --eval_extra "$M/trackC_eval_llama_klrand_${lv}.jsonl" "$M/trackC_eval_qwen06_klrand_${lv}.jsonl" "$M/trackC_eval_mistral_klrand_${lv}.jsonl" \
        --out_extra "$M/trackC_pred_klrand_${lv}_${tag}_toL.jsonl" "$M/trackC_pred_klrand_${lv}_${tag}_toQm.jsonl" "$M/trackC_pred_klrand_${lv}_${tag}_toM.jsonl" \
        --score_all_extra
    fi
  done
done
step DONE_TRACKC_MB_KLRAND

# 6. KL-matched rand_dense zero-shot judges
for mspec in "llama8b meta-llama/Llama-3.1-8B-Instruct" "qwen7b Qwen/Qwen2.5-7B-Instruct"; do
  set -- $mspec
  jkey=$1; mname=$2
  out=$M/trackC_judge_${jkey}_klrand.jsonl
  if [ ! -s "$out" ]; then
    $PY paper_stage2d_4emo_judge.py --inputs $M/trackC_judge_klrand_mask0.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 8 --out "$out" || \
    $PY paper_stage2d_4emo_judge.py --inputs $M/trackC_judge_klrand_mask0.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 4 --out "$out"
  fi
done
step ALL_DONE_TRACKC
