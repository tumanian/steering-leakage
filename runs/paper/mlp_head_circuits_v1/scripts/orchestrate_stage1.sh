#!/bin/bash
# Orchestrator for Stage 1 Llama-3.1-8B-Instruct MLP & Attention-Head Circuit Screen on Lambda A100.
# Minimal transfer: ONLY stage1_gpu_screen.py, launch_stage1.sh, stage1_inputs.json.gz, directions_chat.pt.
# confirm_40 is NOT uploaded in Stage 1 (strict blinding). HF_TOKEN passed via stdin pipe ONLY.
# Hard cap: 40 minutes wall-clock; terminates ONLY this run's own $ID.
set -u

EXP_DIR="/Users/tumanian/steering_leakage/runs/paper/mlp_head_circuits_v1"
SCRIPTS="$EXP_DIR/scripts"
MAN_DIR="$EXP_DIR/manifests"
OUT_S1="$EXP_DIR/stage1_screen"
LOG_DIR="$EXP_DIR/logs"
DIR_PT="/Users/tumanian/steering_leakage/runs/phase0/directions_chat.pt"
ST="/Users/tumanian/.gemini/antigravity/brain/fadfc9d1-7352-41f7-8c83-b1916e540397/scratch/mlp_s1_gpu_state"
ENV_FILE="/Users/tumanian/steering_leakage/.env"
KEY="/Users/tumanian/steering_leakage/.keys/sae-cpu"
A="https://cloud.lambdalabs.com/api/v1"
CAP_MIN=40
NAME="mlp-circuits-s1-llama"

mkdir -p "$ST" "$OUT_S1" "$LOG_DIR"
log(){ echo "$(date -u +%FT%TZ) [MLPS1] $*"; }

get_env(){
  python3 -c '
import sys
t = sys.argv[2] + "="
for line in open(sys.argv[1]):
    s = line.strip()
    if s.startswith(t):
        print(s.split("=", 1)[1].strip().strip("\x27").strip("\""))
        break
' "$ENV_FILE" "$1"
}

LAMBDA_API_KEY=$(get_env LAMBDA_API_KEY)
HF_TOKEN=$(get_env HF_TOKEN)
[ -z "$LAMBDA_API_KEY" ] && { log "ERROR: LAMBDA_API_KEY missing"; exit 1; }
[ -z "$HF_TOKEN" ] && { log "ERROR: HF_TOKEN missing"; exit 1; }

api(){ curl -s -m 30 -u "$LAMBDA_API_KEY:" "$@"; }
SSHO="-i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15"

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
      end_epoch=$(date +%s); end_utc=$(date -u +%FT%TZ)
      echo "$end_utc $reason active_left=$ACTIVE_LEFT" > "$ST/terminated"
      if [ -f "$ST/launch_epoch" ] && [ -f "$ST/price_cents" ]; then
        dur_s=$(( end_epoch - $(cat "$ST/launch_epoch") ))
        cost=$(python3 -c "print(f'{($dur_s/3600.0)*($(cat "$ST/price_cents")/100.0):.4f}')")
        cat > "$LOG_DIR/s1_billing_summary.json" <<EOF
{"id":"$ID","name":"$NAME","region":"$(cat "$ST/region")","instance_type":"$(cat "$ST/instance_type")","price_cents_per_hour":$(cat "$ST/price_cents"),"launch_utc":"$(cat "$ST/launch_utc")","end_utc":"$end_utc","duration_s":$dur_s,"est_cost_usd":$cost,"reason":"$reason","status":"terminated","active_instances_remaining":"$ACTIVE_LEFT"}
EOF
        log "SUMMARY: dur=${dur_s}s est_cost=\$${cost} status=terminated active_left=$ACTIVE_LEFT"
      fi
      return 0
    fi
    sleep 10
  done
  log "ERROR: TERMINATE_UNCONFIRMED"; return 4
}

trap 'rc=$?; terminate_instance "EXIT_RC_${rc}" || true' EXIT
trap 'terminate_instance INT; exit 130' INT
trap 'terminate_instance TERM; exit 143' TERM

PICK=$(api "$A/instance-types" | python3 -c '
import json, sys
data = json.load(sys.stdin).get("data", {})
for itype in ("gpu_1x_a100_sxm4", "gpu_1x_a100"):
    info = data.get(itype)
    if not info: continue
    cents = info["instance_type"]["price_cents_per_hour"]
    if cents > 199: continue
    regs = [r["name"] for r in info.get("regions_with_capacity_available", []) if r["name"] != "us-south-2"]
    if regs:
        us = [r for r in regs if r.startswith("us-")]
        print(f"{itype} {us[0] if us else regs[0]} {cents}"); sys.exit(0)
')
[ -z "$PICK" ] && { log "ERROR: NO_CAPACITY"; exit 2; }
set -- $PICK; ITYPE=$1; REG=$2; CENTS=$3

log "launching $ITYPE in $REG at ${CENTS}c/h (cap=${CAP_MIN}m)"
OUT_LAUNCH=$(api -X POST "$A/instance-operations/launch" -H 'Content-Type: application/json' \
  -d "{\"region_name\":\"$REG\",\"instance_type_name\":\"$ITYPE\",\"ssh_key_names\":[\"sae-cpu\"],\"quantity\":1,\"name\":\"$NAME\"}")
ID=$(echo "$OUT_LAUNCH" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"]["instance_ids"][0])' 2>/dev/null || echo "")
[ -z "$ID" ] && { log "ERROR: LAUNCH_FAILED $OUT_LAUNCH"; exit 3; }

L0=$(date +%s); HARD=$(( L0 + CAP_MIN*60 )); MACCAP=$(( HARD - 150 )); BOOT_DEADLINE=$(( L0 + 600 ))
echo "$ID" > "$ST/id"; echo "$L0" > "$ST/launch_epoch"; date -u +%FT%TZ > "$ST/launch_utc"
echo "$ITYPE" > "$ST/instance_type"; echo "$REG" > "$ST/region"; echo "$CAP_MIN" > "$ST/cap_min"; echo "$CENTS" > "$ST/price_cents"
log "launched ${ID:0:8} hard=$(date -u -r "$HARD" +%T) maccap=$(date -u -r "$MACCAP" +%T)"

IP=""
while :; do
  R=$(api "$A/instances/$ID" | python3 -c 'import json,sys; d=json.load(sys.stdin).get("data") or {}; print(d.get("status","?"), d.get("ip") or "")' 2>/dev/null || echo "? ")
  set -- $R; S=${1:-?}; IP=${2:-}
  [ "$S" = "terminated" ] && { TERMINATED_DONE=1; exit 5; }
  if [ "$S" = "active" ] && [ -n "$IP" ] && ssh $SSHO "ubuntu@${IP}" true 2>/dev/null; then break; fi
  log "boot poll: status=$S ip=${IP:-none}"
  [ "$(date +%s)" -ge "$BOOT_DEADLINE" ] && { log "ERROR: BOOT_TIMEOUT"; exit 6; }
  [ "$(date +%s)" -ge "$MACCAP" ] && { log "ERROR: MACCAP_BOOT"; exit 7; }
  sleep 15
done
SSH="ssh $SSHO ubuntu@${IP}"
log "ssh ready ($IP)"

$SSH "mkdir -p ~/mlp_s1/out" || exit 8
scp -q $SSHO "$SCRIPTS/stage1_gpu_screen.py" "$SCRIPTS/launch_stage1.sh" "$MAN_DIR/stage1_inputs.json.gz" "$DIR_PT" "ubuntu@${IP}:~/mlp_s1/" || exit 9
# Resume any already-completed disc_20 JSON caches (kl_cal_cal8, whole_module_disc20, head_scan_disc20)
for cj in kl_cal_cal8.json whole_module_disc20.json head_scan_disc20.json; do
  if [ -f "$OUT_S1/$cj" ]; then
    scp -q $SSHO "$OUT_S1/$cj" "ubuntu@${IP}:~/mlp_s1/out/$cj" || exit 9
    log "seeded cached out/$cj"
  fi
done
log "uploaded ONLY: stage1_gpu_screen.py, launch_stage1.sh, stage1_inputs.json.gz, directions_chat.pt (+ cached disc20 JSONs)"

REM_TIMEOUT=$(( MACCAP - $(date +%s) ))
[ "$REM_TIMEOUT" -lt 60 ] && exit 10
log "starting remote launch_stage1.sh (timeout=${REM_TIMEOUT}s)"
# Close stdin/stdout/stderr cleanly for the backgrounded child so ssh returns immediately!
printf '%s\n' "$HF_TOKEN" | $SSH "read -r HF_TOKEN; export HF_TOKEN; cd ~/mlp_s1 && setsid bash -c 'timeout ${REM_TIMEOUT} bash launch_stage1.sh > run.log 2>&1 < /dev/null' > /dev/null 2>&1 < /dev/null & echo \$! > job.pid; cat job.pid"

sync_out(){
  rsync -az --partial --exclude='*.tmp*' -e "ssh $SSHO" "ubuntu@${IP}:~/mlp_s1/out/" "$OUT_S1/" 2>/dev/null || true
  rsync -az -e "ssh $SSHO" "ubuntu@${IP}:~/mlp_s1/run.log" "$LOG_DIR/s1_gpu_run.log" 2>/dev/null || true
  rsync -az -e "ssh $SSHO" "ubuntu@${IP}:~/mlp_s1/env_versions.txt" "$LOG_DIR/s1_env_gpu.txt" 2>/dev/null || true
}

LAST_SYNC=0
while :; do
  STATUS_TXT=$($SSH 'cd ~/mlp_s1; kill -0 $(cat job.pid) 2>/dev/null && echo RUNNING || echo STOPPED; echo "NJSON=$(ls out/*.json 2>/dev/null | wc -l)"; tail -n 1 run.log 2>/dev/null' 2>/dev/null | tr '\n' ' ')
  log "${STATUS_TXT:-ssh_poll_failed}"
  if echo "$STATUS_TXT" | grep -q "STOPPED"; then
    $SSH 'cd ~/mlp_s1 && {
      date -u +%FT%TZ
      nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 || true
      env/bin/python -c "import sys,torch,transformers,huggingface_hub,numpy; print(\"py\",sys.version.split()[0],\"torch\",torch.__version__,\"tf\",transformers.__version__,\"hf\",huggingface_hub.__version__,\"np\",numpy.__version__,\"cuda\",torch.version.cuda)" 2>&1 || true
    } > env_versions.txt' || true
    sync_out
    break
  fi
  NOW=$(date +%s)
  if [ $(( NOW - LAST_SYNC )) -ge 60 ]; then sync_out; LAST_SYNC=$NOW; fi
  if [ "$NOW" -ge "$MACCAP" ]; then
    sync_out; terminate_instance "MAC_CAP"; exit 11
  fi
  sleep 20
done

if grep -q "^SUCCESS$" "$LOG_DIR/s1_gpu_run.log" 2>/dev/null && [ -f "$OUT_S1/locked_shortlist.json" ]; then
  terminate_instance "JOB_DONE_S1_SUCCESS"; log "STAGE 1 ALL DONE SUCCESS"; exit 0
else
  log "ERROR: Stage 1 incomplete/failed"; tail -n 40 "$LOG_DIR/s1_gpu_run.log" 2>/dev/null || true
  terminate_instance "JOB_FAILED_OR_INCOMPLETE"; exit 12
fi
