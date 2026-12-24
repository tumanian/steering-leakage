#!/bin/bash
# Remote runner for Mechanistic Follow-Up Track A:
#   - Intact ModernBERT L0 (L & Qm, saving ckpts) + 4-regime test evaluation (intact, sent_shuf, chunk4_shuf, word_shuf)
#   - Train-on-word_shuffle ModernBERT (L & Qm) -> eval on word_shuf
#   - Deep ModernBERT Introspection (c_t decomp, causal erasure, 22-layer probes, local/global attn ablation)
set -euo pipefail
cd ~/steering_leakage/src
C1024=../runs/paper/clean1024
H=../runs/paper/clean1024_hardening
M=../runs/paper/mech_followup
mkdir -p $M
step(){ echo "$* $(date -u +%T)" | tee -a $M/STEPS_trackA; }
step START_TRACKA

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

# 1. Train intact L & Qm and score across intact + sent_shuf + chunk4_shuf + word_shuf
eval_all_regimes(){
  local tag=$1 tr_path=$2 alpha=$3
  local ckpt=$M/trackA_ckpt_L0_${tag}.pt
  if [ ! -s "$ckpt" ] || [ ! -s "$M/trackA_pred_${tag}_intact_toM.jsonl" ]; then
    $PY train_bert.py --rollouts "$tr_path" --alpha "$alpha" --task steer_vs_unsteered \
      --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
      --save_ckpt "$ckpt" --out "$M/trackA_pred_val_${tag}_intact.jsonl" \
      --eval_extra "$H/eval_llama_L0.jsonl" "$H/eval_qwen06_L0.jsonl" "$H/eval_mistral_L0.jsonl" \
      --out_extra "$M/trackA_pred_${tag}_intact_toL.jsonl" "$M/trackA_pred_${tag}_intact_toQm.jsonl" "$M/trackA_pred_${tag}_intact_toM.jsonl" \
      --score_all_extra
  fi
  for reg in sent chunk4 word; do
    if [ ! -s "$M/trackA_pred_${tag}_${reg}_toM.jsonl" ]; then
      $PY train_bert.py --load_ckpt "$ckpt" --task steer_vs_unsteered \
        --model $MB --max_len 1024 --bs 32 --mask_lexicon $LEX --score_all_extra \
        --eval_extra "$M/track0_eval_llama_L0_${reg}_shuf.jsonl" "$M/track0_eval_qwen06_L0_${reg}_shuf.jsonl" "$M/track0_eval_mistral_L0_${reg}_shuf.jsonl" \
        --out_extra "$M/trackA_pred_${tag}_${reg}_toL.jsonl" "$M/trackA_pred_${tag}_${reg}_toQm.jsonl" "$M/trackA_pred_${tag}_${reg}_toM.jsonl"
    fi
  done
}

eval_all_regimes L  $C1024/llama_rollouts_1024.jsonl  0.5
step DONE_TRACKA_INTACT_L
eval_all_regimes Qm $C1024/qwen06_rollouts_1024.jsonl 0.06
step DONE_TRACKA_INTACT_Qm

# 2. Train-on-word_shuffle ModernBERT (L & Qm) -> eval on word_shuffle
for spec in "L $M/track0_train_llama_L0_word_shuf.jsonl 0.5" "Qm $M/track0_train_qwen06_L0_word_shuf.jsonl 0.06"; do
  set -- $spec
  tag=$1; tr_p=$2; al=$3
  if [ ! -s "$M/trackA_pred_${tag}_trainwshuf_toM.jsonl" ]; then
    $PY train_bert.py --rollouts "$tr_p" --alpha "$al" --task steer_vs_unsteered \
      --model $MB --max_len 1024 --bs 16 --epochs 3 --seed 0 --mask_lexicon $LEX \
      --out "$M/trackA_pred_val_${tag}_trainwshuf.jsonl" \
      --eval_extra "$M/track0_eval_llama_L0_word_shuf.jsonl" "$M/track0_eval_qwen06_L0_word_shuf.jsonl" "$M/track0_eval_mistral_L0_word_shuf.jsonl" \
      --out_extra "$M/trackA_pred_${tag}_trainwshuf_toL.jsonl" "$M/trackA_pred_${tag}_trainwshuf_toQm.jsonl" "$M/trackA_pred_${tag}_trainwshuf_toM.jsonl" \
      --score_all_extra
  fi
done
step DONE_TRACKA_TRAIN_WSHUF

# 3. Deep ModernBERT introspection
if [ ! -s "$M/trackA_bert_introspect.json" ]; then
  $PY mech_trackA_bert_introspect.py \
    --ckpt_l "$M/trackA_ckpt_L0_L.pt" --ckpt_qm "$M/trackA_ckpt_L0_Qm.pt" \
    --eval_l "$H/eval_llama_L0.jsonl" --eval_qm "$H/eval_qwen06_L0.jsonl" --eval_m "$H/eval_mistral_L0.jsonl" \
    --lexicon $LEX --bs 16 --max_len 1024 --out_json "$M/trackA_bert_introspect.json"
fi
step ALL_DONE_TRACKA
