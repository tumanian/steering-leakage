#!/bin/bash
# sweep3 on the Lambda box. HF_TOKEN comes from the ssh env only. ARMS may be overridden via env.
set -euo pipefail
cd ~/steering_leakage/src
mkdir -p ../runs/phase0
M=meta-llama/Llama-3.1-8B-Instruct
Q=Qwen/Qwen2.5-7B-Instruct
P=../experiments/phase0
D=../runs/phase0/directions_chat.pt
ARMS=${ARMS:-"unsteered steer"}
echo "START $(date -u +%T)"
python3 extract.py --chat --model $M --scenarios $P/scenarios.jsonl --out $D
echo "EXTRACT_DONE $(date -u +%T)"
for K in directions directions_last; do
  for L in 16 19; do
    F=../runs/phase0/sweep3_${K}_L$L
    python3 generate.py --model $M --directions $D --dir_key $K --norm_key resid_norm_tok --layer $L \
      --alphas 0.1 0.2 0.35 0.5 0.75 1.0 --prompts $P/prompts_open.jsonl --limit 20 --arms $ARMS \
      --emotions desperation calm afraid happy --max_new 160 --out $F.jsonl
    python3 ppl.py --model $M --prompts $P/prompts_open.jsonl --rollouts $F.jsonl --out ${F}_ppl.jsonl
    echo "GEN_DONE $K L$L $(date -u +%T)"
  done
done
for F in ../runs/phase0/sweep3_*_ppl.jsonl; do
  python3 ppl.py --ref_model $Q --prompts $P/prompts_open.jsonl --rollouts $F --out $F
done
echo "REF_PPL_DONE $(date -u +%T)"
echo "ALL_DONE $(date -u +%T)"
