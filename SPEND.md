# Spend log

Budget: $50 total (gurgen, 2026-11-30).

| Date | What | Provider | Cost |
|---|---|---|---|
| 2026-11-30 | Phase 0 dose sweep, attempt 1 (crashed on jinja2; idle until 60-min cap) | Lambda gpu_1x_a6000 | 54 min × $1.09/h ≈ $0.97 (est.) |
| 2026-11-30 | Phase 0 dose sweep, attempt 2 (completed) | Lambda gpu_1x_a6000 | 24 min × $1.09/h ≈ $0.43 (est.) |
| 2026-11-30 | Phase 0 dose sweep 2 (α 0.25–1.5, completed) | Lambda gpu_1x_a6000 | 24 min × $1.09/h ≈ $0.43 (est.) |
| 2026-11-30 | Phase 0 sweep3 (chat extraction, 2 poolings × L16/19, prompt arms, Qwen ref PPL) | Lambda gpu_1x_a6000 | 48 min × $1.09/h ≈ $0.86 (est.) |
| 2026-11-30 | Phase 0 grid (L19, α .5/.75, 21 arms × 150 prompts, Llama+Qwen PPL and readers) | Lambda gpu_1x_a6000 | 21:36→22:36Z, 60 min × $1.09/h ≈ $1.09 |
| 2026-12-01 | Phase 0 probes on CPU (12 jobs; 5 finished before the cap; Mac network drop delayed terminate ~2 min) | Lambda gpu_1x_rtx6000 | 04:06→05:05Z, 59 min × $0.69/h ≈ $0.68 |
| 2026-12-01 | Phase 1 Stage A (generation ran 06:53→~09:18Z; Mac session died mid-pull; remote self-terminate ~10:26Z; **results lost**) | Lambda gpu_1x_a6000 | ~3.55 h × $1.09/h ≈ $3.87 (est.) |
| 2026-12-01 | Phase 1 Stage A rerun (33.6k rollouts, 4 oracles, 4 surprisal shards; completed & synced; instance confirmed terminated) | Lambda gpu_1x_a6000 | 18:50→22:42Z, ~3.87 h × $1.09/h ≈ $4.22 (est.) |
| 2026-12-02 | Phase 1 Stage B attempt 1 (hit .npz loop bug, hot-patched; `pred_surp_steer_vs_unsteered.jsonl` synced; crashed on ModernBertModel import; cleanly terminated) | Lambda gpu_1x_a6000 | 23:55→00:32Z, ~0.62 h × $1.09/h ≈ $0.68 (est.) |
| 2026-12-02 | Phase 1 Stage B attempt 2 (all 4 Surprisal + 4 ModernBERT raw + 2 ModernBERT lexicon-masked completed & synced; ByT5 OOM'd at max_len=1536 bs=16; cleanly terminated) | Lambda gpu_1x_a6000 | 00:34→01:22Z, ~0.80 h × $1.09/h ≈ $0.87 (est.) |
| 2026-12-02 | Phase 2 Step 1 (Qwen chat directions, L16/L17 dose+KL sweep, Qwen cross-model surprisal on Llama test; completed & synced) | Lambda gpu_1x_a6000 | 02:33→03:07Z, ~0.57 h × $1.09/h ≈ $0.62 (est.) |
| 2026-12-02 | Phase 2 Step 2 + Phase 3 (Qwen auto-cal α=0.08, 14.4k Qwen rollouts + 4 oracles, 1.2k Phase 3 Llama rollouts, 6 bidirectional ModernBERT_masked runs; completed, synced & terminated) | Lambda gpu_1x_a6000 | 03:07→05:22Z, ~2.25 h × $1.09/h ≈ $2.45 (est.) |
| 2026-12-01 | Phase 1 Stage A rerun (33,600 rollouts, oracle ×4, surprisal; all synced to Mac; terminate requested on JOB_DONE) | Lambda gpu_1x_a6000 | 18:50:09→22:21:39Z, 3.53 h × $1.09/h ≈ $3.84 |
