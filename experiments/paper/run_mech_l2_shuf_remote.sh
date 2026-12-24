#!/bin/bash
# Remote runner for L2 coding word-shuffle parity:
#   1. Train intact L2 ModernBERT-base (L & Qm, saving ckpts + intact preds)
#   2. Score frozen intact L2 ModernBERT-base on word-shuffled L2 evals (shuffled from base)
#   3. Train L2 word-shuffled ModernBERT-base (L & Qm) -> score on word-shuffled L2 evals (shuffled train/test)
#   4. Score Llama-8B & Qwen-7B 4-emo Yes/No judges on word-shuffled L2 mask0 inputs (5,004 rows)
set -euo pipefail
cd ~/steering_leakage/src
C1024=../runs/paper/clean1024
H=../runs/paper/clean1024_hardening
M=../runs/paper/mech_followup
mkdir -p $M
step(){ echo "$* $(date -u +%T)" | tee -a $M/STEPS_l2_shuf; }
step START_L2_SHUF

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" scikit-learn tqdm
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY -c 'import torch; print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1))'

LEX=../experiments/phase0/lexicon.json
MB=answerdotai/ModernBERT-base

# 1. Train intact L2 (base) + 2. Score frozen base on word-shuffled L2 (shuffled from base)
for spec in "L $C1024/llama_L2_1024.jsonl 0.5" "Qm $C1024/qwen06_L2_1024.jsonl 0.06"; do
  set -- $spec
  tag=$1; tr_p=$2; al=$3
  ckpt=$M/trackA_ckpt_L2_${tag}.pt
  if [ ! -s "$ckpt" ] || [ ! -s "$M/trackA_pred_L2_${tag}_intact_toM.jsonl" ]; then
    $PY train_bert.py --rollouts "$tr_p" --alpha "$al" --task steer_vs_unsteered \
      --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
      --save_ckpt "$ckpt" --out "$M/trackA_pred_val_L2_${tag}_intact.jsonl" \
      --eval_extra "$H/eval_llama_L2.jsonl" "$H/eval_qwen06_L2.jsonl" "$H/eval_mistral_L2.jsonl" \
      --out_extra "$M/trackA_pred_L2_${tag}_intact_toL.jsonl" "$M/trackA_pred_L2_${tag}_intact_toQm.jsonl" "$M/trackA_pred_L2_${tag}_intact_toM.jsonl" \
      --score_all_extra
  fi
  if [ ! -s "$M/trackA_pred_L2_${tag}_word_toM.jsonl" ]; then
    $PY train_bert.py --load_ckpt "$ckpt" --task steer_vs_unsteered \
      --model $MB --max_len 1024 --bs 32 --mask_lexicon $LEX --score_all_extra \
      --eval_extra "$M/track0_eval_llama_L2_word_shuf.jsonl" "$M/track0_eval_qwen06_L2_word_shuf.jsonl" "$M/track0_eval_mistral_L2_word_shuf.jsonl" \
      --out_extra "$M/trackA_pred_L2_${tag}_word_toL.jsonl" "$M/trackA_pred_L2_${tag}_word_toQm.jsonl" "$M/trackA_pred_L2_${tag}_word_toM.jsonl"
  fi
done
step DONE_L2_BASE_AND_SHUF_FROM_BASE

# 3. Train on word-shuffled L2 -> eval on word-shuffled L2 (shuffled train/test)
for spec in "L $M/track0_train_llama_L2_word_shuf.jsonl 0.5" "Qm $M/track0_train_qwen06_L2_word_shuf.jsonl 0.06"; do
  set -- $spec
  tag=$1; tr_p=$2; al=$3
  if [ ! -s "$M/trackA_pred_L2_${tag}_trainwshuf_toM.jsonl" ]; then
    $PY train_bert.py --rollouts "$tr_p" --alpha "$al" --task steer_vs_unsteered \
      --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
      --out "$M/trackA_pred_val_L2_${tag}_trainwshuf.jsonl" \
      --eval_extra "$M/track0_eval_llama_L2_word_shuf.jsonl" "$M/track0_eval_qwen06_L2_word_shuf.jsonl" "$M/track0_eval_mistral_L2_word_shuf.jsonl" \
      --out_extra "$M/trackA_pred_L2_${tag}_trainwshuf_toL.jsonl" "$M/trackA_pred_L2_${tag}_trainwshuf_toQm.jsonl" "$M/trackA_pred_L2_${tag}_trainwshuf_toM.jsonl" \
      --score_all_extra
  fi
done
step DONE_L2_TRAIN_WSHUF

# 4. Zero-shot judges on word-shuffled L2 coding
for mspec in "llama8b meta-llama/Llama-3.1-8B-Instruct" "qwen7b Qwen/Qwen2.5-7B-Instruct"; do
  set -- $mspec
  jkey=$1; mname=$2
  out=$M/trackB_judge_${jkey}_L2_word.jsonl
  if [ ! -s "$out" ]; then
    $PY paper_stage2d_4emo_judge.py --inputs $M/track0_judge_L2_word_shuf.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 8 --out "$out" || \
    $PY paper_stage2d_4emo_judge.py --inputs $M/track0_judge_L2_word_shuf.jsonl --model "$mname" --max_len 1280 --max_resp_chars 6000 --bs 4 --out "$out"
  fi
done
step ALL_DONE_L2_SHUF
