#!/bin/bash
# Mac-side orchestrator for Stage 2d Same-Family Yes/No Judges (cap 35m A100 / 45m A6000, ~$0.60).
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
A="https://cloud.lambdalabs.com/api/v1"
KEY=.keys/sae-cpu
ST=runs/paper/stage2d_samefam_state; mkdir -p $ST runs/paper/stage2d
log(){ echo "$(date -u +%T) $*"; }
api(){ curl -s -m 30 -u "$LAMBDA_API_KEY:" "$@"; }
SSHO="-i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=15"

if [ ! -s $ST/id ]; then
  PICK=$(api $A/instance-types | python3 -c '
import json, sys
d = json.load(sys.stdin)["data"]
for t, cap in [("gpu_1x_a100_sxm4", 35), ("gpu_1x_a6000", 45), ("gpu_1x_a100", 35)]:
    info = d.get(t, {})
    regs = [r["name"] for r in info.get("regions_with_capacity_available", [])]
    if regs:
        us = [r for r in regs if r.startswith("us-")]
        reg = us[0] if us else regs[0]
        cents = info["instance_type"]["price_cents_per_hour"]
        print(f"{t} {reg} {cap} {cents}")
        sys.exit(0)
')
  [ -z "$PICK" ] && { log "NO_CAPACITY a6000/a100"; exit 2; }
  set -- $PICK
  ITYPE=$1; REG=$2; CAP_MIN=$3; CENTS=$4
  OUT=$(api -X POST $A/instance-operations/launch -H 'Content-Type: application/json' \
    -d "{\"region_name\":\"$REG\",\"instance_type_name\":\"$ITYPE\",\"ssh_key_names\":[\"sae-cpu\"],\"quantity\":1,\"name\":\"steering-leakage-stage2d-samefam\"}")
  ID=$(echo "$OUT" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"]["instance_ids"][0])' 2>/dev/null)
  [ -z "$ID" ] && { log "LAUNCH_FAILED $OUT"; exit 3; }
  echo "$ID" > $ST/id; date +%s > $ST/launch_epoch
  echo "$ITYPE" > $ST/instance_type; echo "$CAP_MIN" > $ST/cap_min; echo "$CENTS" > $ST/price_cents
  log "launched ${ID:0:8} ($ITYPE @ \$$(python3 -c "print(f'{$CENTS/100:.2f}')")/h in $REG, cap=${CAP_MIN}m)"
fi

ID=$(cat $ST/id); L0=$(cat $ST/launch_epoch); CAP_MIN=$(cat $ST/cap_min)
HARD=$(( L0 + CAP_MIN*60 )); MACCAP=$(( HARD - 180 ))
log "attach ${ID:0:8} launch=$(date -u -r $L0 +%T) hard=$(date -u -r $HARD +%T)"

terminate(){
  log "terminating ($1)"
  api -X POST $A/instance-operations/terminate -H 'Content-Type: application/json' -d "{\"instance_ids\":[\"$ID\"]}" \
    | python3 -c 'import json,sys;d=json.load(sys.stdin);print("terminate:",[i["status"] for i in d.get("data",{}).get("terminated_instances",[])] or d)'
  for i in $(seq 1 60); do
    S=$(api $A/instances/$ID | python3 -c 'import json,sys;d=json.load(sys.stdin).get("data") or {};print(d.get("status","terminated"))' 2>/dev/null)
    log "instance ${ID:0:8}: $S"; [ "$S" = "terminated" ] && { echo "$(date -u +%FT%TZ) $1" > $ST/terminated; exit 0; }
    sleep 15
  done
  log "TERMINATE_UNCONFIRMED"; exit 4
}

BOOT_DEADLINE=$(( L0 + 600 ))
while :; do
  R=$(api $A/instances/$ID | python3 -c 'import json,sys;d=json.load(sys.stdin).get("data") or {};print(d.get("status","?"),d.get("ip") or "")' 2>/dev/null)
  set -- $R; S=${1:-?}; IP=${2:-}
  [ "$S" = terminated ] && { log "instance already terminated"; exit 0; }
  if [ "$S" != "terminated" ] && [ "$S" != "terminating" ] && [ -n "$IP" ] && ssh $SSHO "ubuntu@${IP}" true 2>/dev/null; then break; fi
  log "status $S"
  [ $(date +%s) -ge $MACCAP ] && terminate MAC_CAP_BEFORE_SSH
  [ $(date +%s) -ge $BOOT_DEADLINE ] && terminate BOOT_TIMEOUT_10M
  sleep 15
done
echo "$IP" > $ST/ip
SSH="ssh $SSHO ubuntu@${IP}"
log "ssh ok ($IP)"

if ! $SSH 'pgrep -f "[g]uard_remote.sh" >/dev/null'; then
  rsync -az -e "ssh $SSHO" experiments/paper/guard_remote.sh "ubuntu@${IP}:guard_remote.sh"
  printf '%s\n' "$LAMBDA_API_KEY" | $SSH "read -r LK; export LK; nohup setsid bash guard_remote.sh $ID $HARD > /dev/null 2>&1 < /dev/null & sleep 1; tail -1 guard.log"
fi

if ! $SSH 'test -f steering_leakage/stage2d_sf.pid'; then
  $SSH "mkdir -p steering_leakage/src steering_leakage/experiments/paper steering_leakage/runs/paper/stage2d" && \
    rsync -az -e "ssh $SSHO" src/paper_stage2d_judge.py "ubuntu@${IP}:steering_leakage/src/" && \
    rsync -az -e "ssh $SSHO" experiments/paper/run_stage2d_samefam_remote.sh "ubuntu@${IP}:steering_leakage/experiments/paper/" && \
    rsync -az -e "ssh $SSHO" runs/paper/stage2d/judge_inputs_plus_qm.jsonl runs/paper/stage2d/judge_inputs_qm_only.jsonl "ubuntu@${IP}:steering_leakage/runs/paper/stage2d/" || terminate DEPLOY_FAILED
  printf '%s\n' "$HF_TOKEN" | $SSH 'read -r HF_TOKEN; export HF_TOKEN; cd steering_leakage; nohup setsid bash experiments/paper/run_stage2d_samefam_remote.sh > runs/paper/stage2d/stage2d_samefam.log 2>&1 < /dev/null & echo $! > stage2d_sf.pid; echo pid $(cat stage2d_sf.pid)'
  log "stage2d_samefam job launched"
fi

sync_now(){
  local T0; T0=$($SSH 'date +%s') || return 1
  if rsync -az --partial -e "ssh $SSHO" \
      --include 'judge_llama8b_yesno.jsonl' --include 'judge_qwen7b_yesno.jsonl' --include 'judge_mistral7b_yesno_qm.jsonl' --include 'STEPS_samefam' --include 'stage2d_samefam.log' --exclude '*' \
      "ubuntu@${IP}:steering_leakage/runs/paper/stage2d/" runs/paper/stage2d/; then
    $SSH "touch -d @$T0 ~/SYNCED" && { log "synced ($1)"; LAST_SYNC=$(date +%s); return 0; }
  fi
  log "sync FAILED ($1)"; return 1
}

LAST_SYNC=0; LAST_STEPS=""
while :; do
  O=$($SSH 'cd steering_leakage; kill -0 $(cat stage2d_sf.pid) 2>/dev/null && echo RUNNING || echo STOPPED; tail -1 runs/paper/stage2d/STEPS_samefam 2>/dev/null' 2>/dev/null | tr '\n' ' ')
  log "${O:-ssh-failed}"
  STEPS=$(echo "$O" | sed 's/^[^ ]* *//')
  case "$O" in
    *STOPPED*)
      sync_now final && { grep -q ALL_DONE_STAGE2D_SAMEFAM runs/paper/stage2d/STEPS_samefam 2>/dev/null && R=JOB_DONE || R=JOB_STOPPED_INCOMPLETE; terminate $R; } ;;
    *RUNNING*)
      if [ "$STEPS" != "$LAST_STEPS" ] || [ $(( $(date +%s) - LAST_SYNC )) -ge 120 ]; then sync_now periodic && LAST_SYNC=$(date +%s) && LAST_STEPS=$STEPS; fi ;;
  esac
  if [ $(date +%s) -ge $MACCAP ]; then log MAC_CAP; sync_now cap; terminate MAC_CAP; fi
  sleep 20
done
