#!/bin/bash
# Phase 0 probes (CPU only) on a Lambda box, from ~/steering_leakage. Needs runs/phase0/rollouts_ppl.jsonl and
# runs/phase0/reader_{same,cross}[_ablated].npz uploaded. 12 single-threaded jobs, split by reader x matching x alpha.
set -uo pipefail
cd ~/steering_leakage/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=../runs/phase0
L=../experiments/phase0/lexicon.json
echo "START $(date -u +%T)"
for n in same cross; do
  for al in 0.5 0.75; do
    python3 probe.py --alphas $al --reader_variants pca_lrcv pca_lda pca_lrcv_cov --rollouts $R/rollouts_ppl.jsonl \
      --lexicon $L --reader $R/reader_$n.npz --out $R/lam_probe2_${n}_a$al.json > $R/lam_probe2_${n}_a$al.log 2>&1 &
    python3 probe.py --alphas $al --ppl_match --reader_variants pca_lrcv pca_lda pca_lrcv_cov --rollouts $R/rollouts_ppl.jsonl \
      --lexicon $L --reader $R/reader_$n.npz --out $R/lam_probe2_${n}_pplmatch_a$al.json > $R/lam_probe2_${n}_pplmatch_a$al.log 2>&1 &
    python3 probe.py --alphas $al --ppl_match --reader_variants lr --rollouts $R/rollouts_ppl.jsonl \
      --lexicon $L --reader $R/reader_$n.npz --out $R/lam_probe_${n}_pplmatch_a$al.json > $R/lam_probe_${n}_pplmatch_a$al.log 2>&1 &
  done
done
wait
echo "ALL_DONE $(date -u +%T)"
ls $R/lam_*.json | wc -l
