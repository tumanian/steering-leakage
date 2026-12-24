#!/bin/bash
# Mac-side sleep-safe launcher & watcher for Path A: L2_code_raw Swarm Gate.
# Strict <= $5.00 hard cap enforced remotely even if laptop sleeps/turns off:
#   gpu_1x_a6000     ($1.09/h): CAP_MIN=120 (~$2.18 max)
#   gpu_1x_a100_sxm4 ($1.99/h): CAP_MIN=90  (~$2.99 max)
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a

A="https://cloud.lambdalabs.com/api/v1"
KEY=.keys/sae-cpu
CAP_MIN=${CAP_MIN:-120}
REMOTE_SCRIPT=${REMOTE_SCRIPT:-experiments/swarm_l2/run_l2_remote.sh}
ST=runs/swarm_l2_state
RUN=runs/swarm_l2
mkdir -p "$ST" "$RUN"
log(){ echo "$(date -u +%T) $*"; }
api(){ curl -s -m 30 -u "$LAMBDA_API_KEY:" "$@"; }
SSHO="-i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15"

if [ -f "$ST/terminated" ]; then
  rm -f "$ST/id" "$ST/terminated" "$ST/ip" "$ST/launch_epoch" "$ST/gpu_type"
fi

if [ ! -s "$ST/id" ]; then
  PICK=$(api "$A/instance-types" | python3 -c '
import json, sys
d = json.load(sys.stdin)["data"]
for t in ("gpu_1x_a6000", "gpu_1x_a100_sxm4", "gpu_1x_a100"):
    regs = [r["name"] for r in d.get(t, {}).get("regions_with_capacity_available", []) if r["name"] != "us-south-2"]
    if regs:
        us = [r for r in regs if r.startswith("us-")]
        reg = us[0] if us else regs[0]
        price = d[t]["instance_type"]["price_cents_per_hour"] / 100.0
        print(f"{t} {reg} {price:.2f}")
        break
')
  [ -z "$PICK" ] && { log "NO_CAPACITY gpu_1x_a6000/a100_sxm4/a100"; exit 2; }
  set -- $PICK; GTYPE=$1; REG=$2; PRICE=$3
  OUT=$(api -X POST "$A/instance-operations/launch" -H 'Content-Type: application/json' \
    -d "{\"region_name\":\"$REG\",\"instance_type_name\":\"$GTYPE\",\"ssh_key_names\":[\"sae-cpu\"],\"quantity\":1,\"name\":\"swarm-l2-gate\"}")
  ID=$(echo "$OUT" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"]["instance_ids"][0])' 2>/dev/null)
  [ -z "$ID" ] && { log "LAUNCH_FAILED $OUT"; exit 3; }
  echo "$ID" > "$ST/id"; date +%s > "$ST/launch_epoch"
  echo "$GTYPE $REG \$$PRICE/h" > "$ST/gpu_type"
  log "launched ${ID:0:8} ($GTYPE @ \$$PRICE/h in $REG)"
fi

if [ -s "$ST/gpu_type" ] && grep -q "gpu_1x_a100" "$ST/gpu_type" && [ "$CAP_MIN" -gt 28 ]; then
  CAP_MIN=28
  log "clamped CAP_MIN=28 for A100 (<= \$0.93)"
fi

ID=$(cat "$ST/id"); L0=$(cat "$ST/launch_epoch")
HARD=$(( L0 + CAP_MIN*60 )); MACCAP=$(( HARD - 180 )); BOOTCAP=$(( L0 + 600 ))
log "attach ${ID:0:8} launch=$(date -u -r "$L0" +%T) mac_cap=$(date -u -r "$MACCAP" +%T) remote_hard=$(date -u -r "$HARD" +%T)"

terminate(){
  log "terminating ($1)"
  for _ in $(seq 1 60); do
    api -X POST "$A/instance-operations/terminate" -H 'Content-Type: application/json' -d "{\"instance_ids\":[\"$ID\"]}" \
      | python3 -c 'import json,sys;d=json.load(sys.stdin);print("terminate:",[i["status"] for i in d.get("data",{}).get("terminated_instances",[])] or d)' 2>/dev/null || true
    S=$(api "$A/instances/$ID" | python3 -c 'import json,sys;d=json.load(sys.stdin).get("data") or {};print(d.get("status","terminated"))' 2>/dev/null || echo "retry")
    log "instance ${ID:0:8}: $S"
    [ "$S" = "terminated" ] && { echo "$(date -u +%FT%TZ) $1" > "$ST/terminated"; exit 0; }
    sleep 20
  done
  log "TERMINATE_UNCONFIRMED"; exit 4
}

while :; do
  R=$(api "$A/instances/$ID" | python3 -c 'import json,sys;d=json.load(sys.stdin).get("data") or {};print(d.get("status","?"),d.get("ip") or "")' 2>/dev/null)
  set -- $R; S=${1:-?}; IP=${2:-}
  [ "$S" = terminated ] && { log "instance already terminated"; exit 0; }
  if [ "$S" = active ] && [ -n "$IP" ] && ssh $SSHO "ubuntu@${IP}" true 2>/dev/null; then break; fi
  log "status $S"
  [ "$(date +%s)" -ge "$BOOTCAP" ] && terminate BOOT_TIMEOUT
  [ "$(date +%s)" -ge "$MACCAP" ] && terminate MAC_CAP_BEFORE_SSH
  sleep 15
done

echo "$IP" > "$ST/ip"
SSH="ssh $SSHO ubuntu@${IP}"
log "ssh ok ($IP)"

# Arm remote laptop-off guard FIRST and verify before touching code or Python
if ! $SSH 'pgrep -f "[g]uard_remote.sh" >/dev/null && grep -q "armed id=" ~/guard.log 2>/dev/null'; then
  $SSH "mkdir -p ~/steering_leakage/$RUN" || terminate MKDIR_FAILED
  rsync -az -e "ssh $SSHO" experiments/swarm_harmonization/guard_remote.sh "ubuntu@${IP}:guard_remote.sh" || terminate GUARD_RSYNC_FAILED
  printf '%s\n' "$LAMBDA_API_KEY" | $SSH "read -r LK; export LK; nohup setsid bash guard_remote.sh $ID $HARD $RUN > /dev/null 2>&1 < /dev/null & sleep 2"
  if ! $SSH 'pgrep -f "[g]uard_remote.sh" >/dev/null && grep -q "armed id=" ~/guard.log'; then
    log "GUARD_VERIFY_FAILED"
    $SSH 'cat ~/guard.log 2>/dev/null || true'
    terminate GUARD_VERIFY_FAILED
  fi
  log "remote guard armed: $($SSH 'tail -1 ~/guard.log')"
fi

if ! $SSH 'test -f steering_leakage/sweep.pid'; then
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .env --exclude .keys --exclude runs --exclude __pycache__ ./ "ubuntu@${IP}:steering_leakage/" || terminate DEPLOY_FAILED
  $SSH "mkdir -p steering_leakage/runs/phase2 steering_leakage/$RUN" && \
    rsync -az -e "ssh $SSHO" runs/phase2/qwen_directions_chat.pt runs/phase2/qwen_rollouts.jsonl "ubuntu@${IP}:steering_leakage/runs/phase2/" && \
    rsync -az -e "ssh $SSHO" --include 'part1c_l2.jsonl' --include 'part1a_l2_*.jsonl' --include 'block2_*.jsonl' --include 'pred_l2_s0_*.jsonl' --exclude '*' "$RUN/" "ubuntu@${IP}:steering_leakage/$RUN/" || terminate DEPLOY_FAILED
  $SSH 'pip install -q "transformers==4.46.3" "accelerate==1.1.1" "jinja2>=3.1" scikit-learn tqdm 2>&1 | grep -iv warning | tail -3'
  printf '%s\n' "$HF_TOKEN" | $SSH "read -r HF_TOKEN; export HF_TOKEN; cd steering_leakage; nohup setsid bash $REMOTE_SCRIPT > $RUN/l2.log 2>&1 < /dev/null & echo \$! > sweep.pid; echo pid \$(cat sweep.pid)"
  log "job launched ($REMOTE_SCRIPT)"
fi

sync_now(){
  local T0; T0=$($SSH 'date +%s') || return 1
  if rsync -az --partial -e "ssh $SSHO" \
      --exclude 'ckpt_*.pt' \
      "ubuntu@${IP}:steering_leakage/$RUN/" "$RUN/"; then
    $SSH "touch -d @$T0 ~/SYNCED" && { log "synced ($1): $(ls "$RUN"/*.json "$RUN"/*.jsonl 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"; LAST_SYNC=$(date +%s); return 0; }
  fi
  log "sync FAILED ($1)"; return 1
}

LAST_SYNC=0; LAST_STEPS=""
while :; do
  O=$($SSH "cd steering_leakage; kill -0 \$(cat sweep.pid) 2>/dev/null && echo RUNNING || echo STOPPED; tail -1 $RUN/STEPS 2>/dev/null" 2>/dev/null | tr '\n' ' ')
  log "${O:-ssh-failed}"
  STEPS=$(echo "$O" | sed 's/^[^ ]* *//')
  case "$O" in
    *STOPPED*)
      sync_now final && { grep -q ALL_DONE_L2 "$RUN/STEPS" 2>/dev/null && R=JOB_DONE || R=JOB_STOPPED_INCOMPLETE; terminate "$R"; } ;;
    *RUNNING*)
      if [ "$STEPS" != "$LAST_STEPS" ] || [ $(( $(date +%s) - LAST_SYNC )) -ge 300 ]; then sync_now periodic && LAST_STEPS=$STEPS; fi ;;
  esac
  [ "$(date +%s)" -ge "$MACCAP" ] && { log MAC_CAP; sync_now cap; terminate MAC_CAP; }
  sleep 45
done
