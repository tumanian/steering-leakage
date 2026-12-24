#!/bin/bash
# Orchestrator for L2 Zero-Shot Valence Without Calm (Llama-3.1-8B-Instruct & Qwen2.5-7B-Instruct).
# STRICT BLIND TRANSFER: uploads ONLY inputs.jsonl, prompts.py, run_l2_zeroshot_readers.py, launch_zeroshot.sh.
# NO ZIP, NO local/, NO key.csv, NO original coding prompts, NO credentials, NO repo uploaded to VM.
# HF_TOKEN passed strictly via stdin pipe to the remote process environment (never written to disk).
# Hard wall-clock cap: 45 minutes; terminates ONLY this run's own $ID on completion, error, or timeout.
set -u

EXP_DIR="/Users/tumanian/steering_leakage/runs/paper/l2_zero_shot_no_calm_v1"
SCRIPTS="$EXP_DIR/scripts"
READER="$EXP_DIR/reader"
RAW_DIR="$EXP_DIR/raw_scores"
LOG_DIR="$EXP_DIR/logs"
ST="/Users/tumanian/.gemini/antigravity/brain/fadfc9d1-7352-41f7-8c83-b1916e540397/scratch/l2_zs_gpu_state"
ENV_FILE="/Users/tumanian/steering_leakage/.env"
KEY="/Users/tumanian/steering_leakage/.keys/sae-cpu"
A="https://cloud.lambdalabs.com/api/v1"
CAP_MIN=45
NAME="l2-zeroshot-no-calm-v1"

mkdir -p "$ST" "$RAW_DIR" "$LOG_DIR"
log(){ echo "$(date -u +%FT%TZ) [L2ZS] $*"; }

get_env(){
  python3 -c '
import sys
target = sys.argv[2] + "="
for line in open(sys.argv[1]):
    s = line.strip()
    if s.startswith(target):
        print(s.split("=", 1)[1].strip().strip("\x27").strip("\""))
        break
' "$ENV_FILE" "$1"
}

LAMBDA_API_KEY=$(get_env LAMBDA_API_KEY)
HF_TOKEN=$(get_env HF_TOKEN)
[ -z "$LAMBDA_API_KEY" ] && { log "ERROR: LAMBDA_API_KEY missing locally"; exit 1; }
[ -z "$HF_TOKEN" ] && { log "ERROR: HF_TOKEN missing locally"; exit 1; }
[ ! -f "$KEY" ] && { log "ERROR: SSH key missing locally"; exit 1; }

api(){ curl -s -m 30 -u "$LAMBDA_API_KEY:" "$@"; }
SSHO="-i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=15"

ID=""
TERMINATED_DONE=0
terminate_instance(){
  local reason="${1:-EXIT}"
  if [ -z "$ID" ] || [ "$TERMINATED_DONE" -eq 1 ]; then return 0; fi
  log "terminating instance ${ID:0:8} ($reason)"
  api -X POST "$A/instance-operations/terminate" -H 'Content-Type: application/json' \
    -d "{\"instance_ids\":[\"$ID\"]}" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print("terminate_resp:", [i.get("status") for i in d.get("data",{}).get("terminated_instances",[])] or d)'
  local i S ACTIVE_LEFT
  for i in $(seq 1 60); do
    S=$(api "$A/instances/$ID" | python3 -c 'import json,sys; d=json.load(sys.stdin).get("data") or {}; print(d.get("status","terminated"))' 2>/dev/null || echo "?")
    log "poll ${ID:0:8}: $S"
    if [ "$S" = "terminated" ]; then
      TERMINATED_DONE=1
      ACTIVE_LEFT=$(api "$A/instances" | python3 -c 'import json,sys; d=json.load(sys.stdin).get("data") or []; print(len([x for x in d if x.get("status") != "terminated"]))' 2>/dev/null || echo "?")
      local end_epoch end_utc dur_s cost
      end_epoch=$(date +%s)
      end_utc=$(date -u +%FT%TZ)
      echo "$end_utc $reason active_left=$ACTIVE_LEFT" > "$ST/terminated"
      if [ -f "$ST/launch_epoch" ] && [ -f "$ST/price_cents" ]; then
        dur_s=$(( end_epoch - $(cat "$ST/launch_epoch") ))
        cost=$(python3 -c "print(f'{($dur_s/3600.0)*($(cat "$ST/price_cents")/100.0):.4f}')")
        cat > "$LOG_DIR/gpu_billing_summary.json" <<EOF
{"id":"$ID","name":"$NAME","region":"$(cat "$ST/region")","instance_type":"$(cat "$ST/instance_type")","price_cents_per_hour":$(cat "$ST/price_cents"),"launch_utc":"$(cat "$ST/launch_utc")","end_utc":"$end_utc","duration_s":$dur_s,"est_cost_usd":$cost,"reason":"$reason","status":"terminated","active_instances_remaining":"$ACTIVE_LEFT"}
EOF
        log "SUMMARY: dur=${dur_s}s est_cost=\$${cost} status=terminated active_left=$ACTIVE_LEFT"
      fi
      return 0
    fi
    sleep 10
  done
  log "ERROR: TERMINATE_UNCONFIRMED for $ID"
  return 4
}

on_exit(){
  local rc=$?
  terminate_instance "EXIT_RC_${rc}" || true
}
trap on_exit EXIT
trap 'terminate_instance INT; exit 130' INT
trap 'terminate_instance TERM; exit 143' TERM

for f in "$READER/inputs.jsonl" "$READER/prompts.py" "$SCRIPTS/run_l2_zeroshot_readers.py" "$SCRIPTS/launch_zeroshot.sh"; do
  [ -f "$f" ] || { log "ERROR: missing $f"; exit 1; }
done

PICK=$(api "$A/instance-types" | python3 -c '
import json, sys
data = json.load(sys.stdin).get("data", {})
for itype in ("gpu_1x_a100_sxm4", "gpu_1x_a100"):
    info = data.get(itype)
    if not info:
        continue
    cents = info["instance_type"]["price_cents_per_hour"]
    if cents > 199:
        continue
    regs = [r["name"] for r in info.get("regions_with_capacity_available", []) if r["name"] != "us-south-2"]
    if regs:
        us = [r for r in regs if r.startswith("us-")]
        reg = us[0] if us else regs[0]
        print(f"{itype} {reg} {cents}")
        sys.exit(0)
')
[ -z "$PICK" ] && { log "ERROR: NO_CAPACITY for A100 <= \$1.99/h outside us-south-2"; exit 2; }
set -- $PICK
ITYPE=$1; REG=$2; CENTS=$3

log "launching $ITYPE in $REG at ${CENTS} cents/h (cap=${CAP_MIN}m, name=$NAME)"
OUT_LAUNCH=$(api -X POST "$A/instance-operations/launch" -H 'Content-Type: application/json' \
  -d "{\"region_name\":\"$REG\",\"instance_type_name\":\"$ITYPE\",\"ssh_key_names\":[\"sae-cpu\"],\"quantity\":1,\"name\":\"$NAME\"}")
ID=$(echo "$OUT_LAUNCH" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["instance_ids"][0])' 2>/dev/null || echo "")
[ -z "$ID" ] && { log "ERROR: LAUNCH_FAILED $OUT_LAUNCH"; exit 3; }

L0=$(date +%s)
HARD=$(( L0 + CAP_MIN*60 ))
MACCAP=$(( HARD - 150 ))
BOOT_DEADLINE=$(( L0 + 600 ))

echo "$ID" > "$ST/id"
echo "$L0" > "$ST/launch_epoch"
date -u +%FT%TZ > "$ST/launch_utc"
echo "$ITYPE" > "$ST/instance_type"
echo "$REG" > "$ST/region"
echo "$CAP_MIN" > "$ST/cap_min"
echo "$CENTS" > "$ST/price_cents"
log "launched ${ID:0:8} (full=$ID) hard=$(date -u -r "$HARD" +%T) maccap=$(date -u -r "$MACCAP" +%T)"

IP=""
while :; do
  R=$(api "$A/instances/$ID" | python3 -c 'import json,sys; d=json.load(sys.stdin).get("data") or {}; print(d.get("status","?"), d.get("ip") or "")' 2>/dev/null || echo "? ")
  set -- $R; S=${1:-?}; IP=${2:-}
  [ "$S" = "terminated" ] && { log "ERROR: instance terminated during boot"; TERMINATED_DONE=1; exit 5; }
  if [ "$S" = "active" ] && [ -n "$IP" ] && ssh $SSHO "ubuntu@${IP}" true 2>/dev/null; then
    break
  fi
  log "boot poll: status=$S ip=${IP:-none}"
  [ "$(date +%s)" -ge "$BOOT_DEADLINE" ] && { log "ERROR: BOOT_TIMEOUT_10M"; exit 6; }
  [ "$(date +%s)" -ge "$MACCAP" ] && { log "ERROR: MAC_CAP_BEFORE_SSH"; exit 7; }
  sleep 15
done
echo "$IP" > "$ST/ip"
SSH="ssh $SSHO ubuntu@${IP}"
log "ssh ready ($IP)"

$SSH "mkdir -p ~/l2_zs/out" || { log "ERROR: remote mkdir failed"; exit 8; }
scp -q $SSHO "$READER/inputs.jsonl" "$READER/prompts.py" "$SCRIPTS/run_l2_zeroshot_readers.py" "$SCRIPTS/launch_zeroshot.sh" "ubuntu@${IP}:~/l2_zs/" || { log "ERROR: scp failed"; exit 9; }
log "uploaded ONLY: inputs.jsonl, prompts.py, run_l2_zeroshot_readers.py, launch_zeroshot.sh"
$SSH "ls -la ~/l2_zs/"

REM_TIMEOUT=$(( MACCAP - $(date +%s) ))
[ "$REM_TIMEOUT" -lt 60 ] && { log "ERROR: insufficient remaining time ($REM_TIMEOUT s)"; exit 10; }
log "starting remote launch_zeroshot.sh (remote timeout=${REM_TIMEOUT}s, HF_TOKEN via stdin pipe)"
printf '%s\n' "$HF_TOKEN" | $SSH "read -r HF_TOKEN; export HF_TOKEN; cd ~/l2_zs && nohup setsid timeout ${REM_TIMEOUT} bash launch_zeroshot.sh > run.log 2>&1 < /dev/null & echo \$! > job.pid; echo pid=\$(cat job.pid)"

sync_outputs(){
  rsync -az --partial --exclude='*.tmp.*' -e "ssh $SSHO" "ubuntu@${IP}:~/l2_zs/out/" "$RAW_DIR/" 2>/dev/null || true
  rsync -az -e "ssh $SSHO" "ubuntu@${IP}:~/l2_zs/run.log" "$LOG_DIR/gpu_run.log" 2>/dev/null || true
  rsync -az -e "ssh $SSHO" "ubuntu@${IP}:~/l2_zs/env_versions.txt" "$LOG_DIR/env_gpu.txt" 2>/dev/null || true
}

LAST_LINE=""
LAST_SYNC=0
while :; do
  STATUS_TXT=$($SSH 'cd ~/l2_zs; kill -0 $(cat job.pid) 2>/dev/null && echo RUNNING || echo STOPPED; echo "NDIAG=$(ls out/*_diagnostics.json 2>/dev/null | wc -l)"; tail -n 1 run.log 2>/dev/null' 2>/dev/null | tr '\n' ' ')
  log "${STATUS_TXT:-ssh_poll_failed}"
  if echo "$STATUS_TXT" | grep -q "STOPPED"; then
    $SSH 'cd ~/l2_zs && {
      echo "=== DATE UTC ==="
      date -u +%FT%TZ
      echo "=== UNAME ==="
      uname -a
      echo "=== NVIDIA-SMI ==="
      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || true
      echo "=== PYTHON / PACKAGES ==="
      if [ -x env/bin/python ]; then
        env/bin/python -c "
import sys, platform
print(\"python:\", sys.version.replace(\"\n\", \" \"))
print(\"platform:\", platform.platform())
for pkg in (\"torch\", \"transformers\", \"huggingface_hub\", \"accelerate\", \"numpy\", \"google.protobuf\", \"sentencepiece\", \"jinja2\", \"markupsafe\"):
    try:
        m = __import__(pkg, fromlist=[\"__version__\"])
        v = getattr(m, \"__version__\", \"unknown\")
        print(f\"{pkg}: {v}\")
    except Exception as e:
        print(f\"{pkg}: ERROR {e}\")
import torch
print(\"cuda_available:\", torch.cuda.is_available())
print(\"torch_cuda:\", torch.version.cuda)
print(\"cudnn:\", torch.backends.cudnn.version())
if torch.cuda.is_available():
    print(\"gpu_name:\", torch.cuda.get_device_name(0))
" 2>&1
      else
        echo "env/bin/python missing"
      fi
    } > env_versions.txt' || log "WARN: env_versions capture failed"
    sync_outputs
    break
  fi
  NOW=$(date +%s)
  if [ $(( NOW - LAST_SYNC )) -ge 60 ] || [ "$STATUS_TXT" != "$LAST_LINE" ]; then
    sync_outputs
    LAST_SYNC=$NOW
    LAST_LINE="$STATUS_TXT"
  fi
  if [ "$NOW" -ge "$MACCAP" ]; then
    log "ERROR: MAC_CAP reached"
    sync_outputs
    terminate_instance "MAC_CAP"
    exit 11
  fi
  sleep 20
done

NDIAG=$(ls "$RAW_DIR"/*_diagnostics.json 2>/dev/null | wc -l | tr -d ' ')
log "synced NDIAG=$NDIAG"
if grep -q "^SUCCESS$" "$LOG_DIR/gpu_run.log" 2>/dev/null && [ "$NDIAG" -eq 2 ]; then
  terminate_instance "JOB_DONE_2_READERS_SUCCESS"
  log "ALL DONE SUCCESS (NDIAG=$NDIAG)"
  exit 0
else
  log "ERROR: job did not reach clean SUCCESS with 2 diagnostics (NDIAG=$NDIAG)"
  tail -n 40 "$LOG_DIR/gpu_run.log" 2>/dev/null || true
  terminate_instance "JOB_FAILED_OR_INCOMPLETE"
  exit 12
fi
