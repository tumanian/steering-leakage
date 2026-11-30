#!/bin/bash
# Phase 0 grid on a Lambda box (run from ~/steering_leakage). HF_TOKEN comes from the ssh env only (never on disk).
# Expects runs/phase0/directions_chat.pt (chat extraction from sweep3) to have been uploaded.
# Probes (CPU) run locally afterwards on the pulled-back npz files to keep GPU time down:
#   python src/probe.py --rollouts runs/phase0/rollouts_ppl.jsonl --lexicon experiments/phase0/lexicon.json \
#     --reader runs/phase0/reader_{same,cross}.npz --out runs/phase0/probe_{same,cross}[_pplmatch].json [--ppl_match]
set -euo pipefail
cd ~/steering_leakage/src
M=meta-llama/Llama-3.1-8B-Instruct
Q=Qwen/Qwen2.5-7B-Instruct
P=../experiments/phase0
R=../runs/phase0
D=$R/directions_chat.pt
PROMPTS="$P/prompts_neutral.jsonl $P/prompts_open.jsonl"
test -f $D
echo "START $(date -u +%T)"
python3 generate.py --model $M --directions $D --dir_key directions_last --norm_key resid_norm_tok --layer 19 \
  --alphas 0.5 0.75 --prompts $PROMPTS --emotions desperation calm afraid happy --batch 32 --out $R/rollouts.jsonl
echo "GEN_DONE $(date -u +%T)"
python3 ppl.py --model $M --prompts $PROMPTS --rollouts $R/rollouts.jsonl --out $R/rollouts_ppl.jsonl
python3 ppl.py --ref_model $Q --prompts $PROMPTS --rollouts $R/rollouts_ppl.jsonl --out $R/rollouts_ppl.jsonl
echo "PPL_DONE $(date -u +%T)"
for pair in "same $M" "cross $Q"; do
  set -- $pair
  python3 reader_dump.py --reader $2 --rollouts $R/rollouts_ppl.jsonl --lexicon $P/lexicon.json --out $R/reader_$1.npz
  echo "READER_DONE $1 $(date -u +%T)"
done
echo "ALL_DONE $(date -u +%T)"
