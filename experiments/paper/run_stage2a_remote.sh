#!/bin/bash
# Remote runner for Stage 2a: KL-Matched Qwen Whisper Check + Full-300 & L2/L3 ModernBERT.
set -euo pipefail
cd ~/steering_leakage/src
QM="Qwen/Qwen2.5-7B-Instruct"
R=../runs/paper/stage2a
ON=../runs/paper/onion
mkdir -p $R $ON
L=../experiments/phase0/lexicon.json
P1=../experiments/phase0/prompts_neutral.jsonl
P2=../experiments/phase1/prompts_neutral_extra.jsonl
step(){ echo "$* $(date -u +%T)" | tee -a $R/STEPS; }
step START_STAGE2A

if [ ! -x ~/p1env/bin/python ]; then
  python3 -m venv --system-site-packages ~/p1env
fi
PY=~/p1env/bin/python
~/p1env/bin/pip install -q --upgrade --ignore-installed "protobuf==5.29.3" "sentencepiece==0.2.0" "jinja2>=3.1.4" "MarkupSafe>=2.1.5"
~/p1env/bin/pip install -q "transformers==4.48.3" "accelerate>=0.34" "scikit-learn==1.5.2" tqdm
$PY - <<'PYEOF'
from transformers import AutoTokenizer, ModernBertModel
t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
s = t.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
print("PREFLIGHT OK, Qwen template len:", len(s))
PYEOF

# Step A: Full-val KL calibration
if [ ! -s $R/qwen_alpha_matched.txt ]; then
  $PY paper_stage2a_cal.py --model $QM --directions ../runs/phase2/qwen_directions_chat.pt \
    --prompts $R/prompts_val.jsonl --out_dir $R --layer 16 --alphas 0.045 0.050 0.055 0.060 0.065 \
    --gen_bs 64 --kl_bs 8
fi
QALPHA=$(cat $R/qwen_alpha_matched.txt)
step CAL_DONE_a${QALPHA}

# Step B: Generate 12,000 Qwen rows (4 emotions + 4-seed rand_dense at alpha*) and merge 2,400 unsteered
if [ ! -s $R/qwen_klmatched_rollouts.jsonl ]; then
  $PY generate.py --model $QM --directions ../runs/phase2/qwen_directions_chat.pt \
    --dir_key directions_last --norm_key resid_norm_tok --layer 16 \
    --alphas $QALPHA --prompts $P1 $P2 --samples 8 --rand_seeds 4 \
    --arms steer rand_dense --emotions afraid calm desperation happy \
    --max_new 256 --batch 128 --seed_mode distinct --raw_decode --save_ids --resume \
    --out $R/qwen_klmatched_steered.jsonl
  cat $R/qwen_unsteered_base.jsonl $R/qwen_klmatched_steered.jsonl > $R/qwen_klmatched_rollouts.jsonl.tmp
  mv $R/qwen_klmatched_rollouts.jsonl.tmp $R/qwen_klmatched_rollouts.jsonl
fi
N_ROWS=$(wc -l < $R/qwen_klmatched_rollouts.jsonl)
echo "Merged qwen_klmatched_rollouts.jsonl lines: $N_ROWS"
[ "$N_ROWS" -eq 14400 ]
step GEN_DONE_${N_ROWS}

# Step C: Full-test KL verification across all 4 emotions (batch=8 to avoid fp32 logits OOM)
for e in afraid calm desperation happy; do
  if [ ! -s $R/qwen_klmatched_oracle_${e}.npz ]; then
    $PY surprisal_features.py --model $QM --prompts $P1 $P2 --rollouts $R/qwen_klmatched_rollouts.jsonl \
      --steer_emotion $e --directions ../runs/phase2/qwen_directions_chat.pt --dir_key directions_last \
      --norm_key resid_norm_tok --layer 16 --alpha $QALPHA --splits test --max_samples 5 \
      --arms unsteered steer --batch 8 --out $R/qwen_klmatched_oracle_${e}.npz
  fi
done
step ORACLE_DONE

# Step D: Build L0_full..L3_pure_code for 127 code prompts
$PY paper_stage2a_build_onion.py --rollouts $R/qwen_klmatched_rollouts.jsonl --alpha $QALPHA --out_dir $R
step ONION_PREP_DONE

# Step E: Full-300 ModernBERT_masked (L -> Qm and Qm -> Qm/L)
for t in steer_vs_unsteered emotion4 rand_vs_unsteered; do
  if [ ! -s $R/pred_L2Qm_${t}.jsonl ]; then
    $PY train_bert.py --rollouts $R/llama_rollouts_textonly.jsonl --task $t --alpha 0.5 \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --mask_lexicon $L --seed 0 \
      --out $R/pred_L2L_${t}.jsonl \
      --eval_extra $R/qwen_klmatched_rollouts.jsonl --extra_alpha $QALPHA \
      --out_extra $R/pred_L2Qm_${t}.jsonl
  fi
  step DONE_FULL_L2Qm_${t}
  if [ ! -s $R/pred_Qm2L_${t}.jsonl ]; then
    $PY train_bert.py --rollouts $R/qwen_klmatched_rollouts.jsonl --task $t --alpha $QALPHA \
      --model answerdotai/ModernBERT-base --max_len 512 --epochs 3 --bs 32 --mask_lexicon $L --seed 0 \
      --out $R/pred_Qm2Qm_${t}.jsonl \
      --eval_extra $R/llama_rollouts_textonly.jsonl --extra_alpha 0.5 \
      --out_extra $R/pred_Qm2L_${t}.jsonl
  fi
  step DONE_FULL_Qm2L_${t}
done

# Step F: 127-Code L2_code_raw and L3_pure_code ModernBERT
for lv in L2_code_raw L3_pure_code; do
  for t in steer_vs_unsteered rand_vs_unsteered; do
    if [ ! -s $R/pred_L2Qm_${lv}_${t}.jsonl ]; then
      $PY paper_onion_bert.py --rollouts $ON/llama_${lv}.jsonl --task $t --alpha 0.5 \
        --eval_extra $R/qwen_klmatched_${lv}.jsonl --extra_alpha $QALPHA \
        --out $R/pred_L2L_${lv}_${t}.jsonl --out_extra $R/pred_L2Qm_${lv}_${t}.jsonl
    fi
    if [ ! -s $R/pred_Qm2L_${lv}_${t}.jsonl ]; then
      $PY paper_onion_bert.py --rollouts $R/qwen_klmatched_${lv}.jsonl --task $t --alpha $QALPHA \
        --eval_extra $ON/llama_${lv}.jsonl --extra_alpha 0.5 \
        --out $R/pred_Qm2Qm_${lv}_${t}.jsonl --out_extra $R/pred_Qm2L_${lv}_${t}.jsonl
    fi
    step DONE_CODE_${lv}_${t}
  done
done

step ALL_DONE_STAGE2A
