# Replication Instructions — `t4_calibration_v1`

All scripts, manifests, raw logits, tables, logs, and checksums live in `runs/paper/t4_calibration_v1/`.

## 1. Local CPU Prep, Draw Manifests & Deterministic TF-IDF
```bash
python3 -u runs/paper/t4_calibration_v1/scripts/prep_and_tfidf.py
```
Outputs: `manifests/manifest_protocol.json`, `manifests/t4_masked_inputs.json.gz`, `manifests/draw_manifest_{Llama,Qwen}_seed42.json`, `raw_logits/tfidf_{Llama,Qwen}.json`, `logs/env_local.txt`.

## 2. ModernBERT-base Training (Lambda A100, minimal masked-only upload)
```bash
bash runs/paper/t4_calibration_v1/scripts/orchestrate_t4.sh
```
Uploads only `scripts/train_modernbert_t4.py`, `scripts/launch_t4.sh`, and `manifests/t4_masked_inputs.json.gz` (no credentials, no repo). Hard 30-minute cap, auto-terminates only its own instance.
Outputs: `raw_logits/modernbert_{Llama,Qwen}_seed{0,1,2}.json`, `manifests/model_revision.json`, `logs/gpu_run.log`, `logs/env_gpu.txt`, `logs/gpu_billing_summary.json`.

## 3. Calibration, Evaluation, Paired Prompt Bootstrap & Pairwise Diagnostics
```bash
python3 -u runs/paper/t4_calibration_v1/scripts/calibrate_and_evaluate.py
```
Outputs: `manifests/calibration_params.json`, `manifests/seed_logs.json`, `summary.json`, `tables/*.csv`.

## 4. Verify Integrity
```bash
cd runs/paper/t4_calibration_v1 && shasum -a 256 -c checksums.sha256
```
