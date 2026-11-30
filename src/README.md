# Phase 0 harness

Pipeline (one generator, e.g. Llama-3.1-8B-Instruct; single 24GB+ GPU, HF transformers):

1. `extract.py`: mean-diff emotion directions per layer from `experiments/phase0/scenarios.jsonl`.
2. Manipulation check + dose sweep: `generate.py` on `prompts_open.jsonl` at several layers/alphas, then `ppl.py`; keep (layer, alpha) with dPPL <= 10% vs unsteered and a judge shift >= +20 pts.
3. `generate.py` on neutral + open prompts at the chosen layer and 2 alphas, all arms.
4. `ppl.py`: fluency and PPL/length covariates.
5. `reader_dump.py` with the same model and with a cross-family reader (Qwen2.5-7B-Instruct).
6. Probes (TODO): text-only, lexicon-ablated text, reader-activation; held-out prompts; report steer-vs-prompt AUROC and emotion-ID accuracy.

Nothing here has been run yet.
