#!/bin/bash
# Mac-side orchestrator for Phase 2 Step 2 + Phase 3 (Qwen 14.4k rollouts + Phase 3 + bidirectional ModernBERT).
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
A="https://cloud.lambdalabs.com/api/v1"
KEY=.keys/sae-cpu
CAP_MIN=${CAP_MIN:-150}
ST=runs/phase2_step2_state; mkdir -p $ST runs/phase2
log(){ echo "$(date -u +%T) $*"; }
api(){ curl -s -m 30 -u "$LAMBDA_API_KEY:" "$@"; }
SSHO="-i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=15"

if [ ! -s $ST/id ]; then
  REG=$(api $A/instance-types | python3 -c 'import json,sys;r=json.load(sys.stdin)["data"]["gpu_1x_a6000"]["regions_with_capacity_available"];print(r[0]["name"] if r else "")')
  [ -z "$REG" ] && { log "NO_CAPACITY gpu_1x_a6000"; exit 2; }
  OUT=$(api -X POST $A/instance-operations/launch -H 'Content-Type: application/json' \
    -d "{\"region_name\":\"$REG\",\"instance_type_name\":\"gpu_1x_a6000\",\"ssh_key_names\":[\"sae-cpu\"],\"quantity\":1,\"name\":\"steering-leakage-p2s2\"}")
  ID=$(echo "$OUT" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"]["instance_ids"][0])' 2>/dev/null)
  [ -z "$ID" ] && { log "LAUNCH_FAILED $OUT"; exit 3; }
  echo "$ID" > $ST/id; date +%s > $ST/launch_epoch
  log "launched ${ID:0:8} in $REG"
fi
ID=$(cat $ST/id); L0=$(cat $ST/launch_epoch)
HARD=$(( L0 + CAP_MIN*60 )); MACCAP=$(( HARD - 300 ))
log "attach ${ID:0:8} launch=$(date -u -r $L0 +%T) hard=$(date -u -r $HARD +%T)"

terminate(){
  log "terminating ($1)"
  api -X POST $A/instance-operations/terminate -H 'Content-Type: application/json' -d "{\"instance_ids\":[\"$ID\"]}" \
    | python3 -c 'import json,sys;d=json.load(sys.stdin);print("terminate:",[i["status"] for i in d.get("data",{}).get("terminated_instances",[])] or d)'
  for i in $(seq 1 60); do
    S=$(api $A/instances | python3 -c 'import json,sys;print([i["status"] for i in json.load(sys.stdin)["data"]])')
    log "instances: $S"; [ "$S" = "[]" ] && { echo "$(date -u +%FT%TZ) $1" > $ST/terminated; exit 0; }
    sleep 20
  done
  log "TERMINATE_UNCONFIRMED"; exit 4
}

while :; do
  R=$(api $A/instances/$ID | python3 -c 'import json,sys;d=json.load(sys.stdin).get("data") or {};print(d.get("status","?"),d.get("ip") or "")' 2>/dev/null)
  set -- $R; S=${1:-?}; IP=${2:-}
  [ "$S" = terminated ] && { log "instance already terminated"; exit 0; }
  if [ "$S" = active ] && [ -n "$IP" ] && ssh $SSHO "ubuntu@${IP}" true 2>/dev/null; then break; fi
  log "status $S"
  [ $(date +%s) -ge $MACCAP ] && terminate MAC_CAP_BEFORE_SSH
  sleep 15
done
echo "$IP" > $ST/ip
SSH="ssh $SSHO ubuntu@${IP}"
log "ssh ok"

if ! $SSH 'pgrep -f "[g]uard_remote.sh" >/dev/null'; then
  rsync -az -e "ssh $SSHO" experiments/phase1/guard_remote.sh "ubuntu@${IP}:guard_remote.sh"
  printf '%s\n' "$LAMBDA_API_KEY" | $SSH "read -r LK; export LK; nohup setsid bash guard_remote.sh $ID $HARD > /dev/null 2>&1 < /dev/null & sleep 1; tail -1 guard.log"
fi

if ! $SSH 'test -f steering_leakage/sweep.pid'; then
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .env --exclude .keys --exclude runs --exclude __pycache__ ./ "ubuntu@${IP}:steering_leakage/" || terminate DEPLOY_FAILED
  $SSH "mkdir -p steering_leakage/runs/phase1 steering_leakage/runs/phase2" && \
    rsync -az -e "ssh $SSHO" runs/phase1/rollouts.jsonl "ubuntu@${IP}:steering_leakage/runs/phase1/" && \
    rsync -az -e "ssh $SSHO" runs/phase2/qwen_directions_chat.pt "ubuntu@${IP}:steering_leakage/runs/phase2/" || terminate DEPLOY_FAILED
  $SSH 'pip install -q "transformers==4.46.3" "accelerate==1.1.1" "jinja2>=3.1" scikit-learn tqdm 2>&1 | grep -iv warning | tail -3'
  printf '%s\n' "$HF_TOKEN" | $SSH 'read -r HF_TOKEN; export HF_TOKEN; cd steering_leakage; nohup setsid bash experiments/phase2/run_step2_remote.sh > runs/phase2/step2.log 2>&1 < /dev/null & echo $! > sweep.pid; echo pid $(cat sweep.pid)'
  log "step2+phase3 job launched"
fi

sync_now(){
  local T0; T0=$($SSH 'date +%s') || return 1
  if rsync -az --partial -e "ssh $SSHO" \
      --include 'qwen_alpha.txt' --include 'qwen_rollouts.jsonl' --include 'qwen_oracle_*.npz' \
      --include 'phase3_llama.jsonl' --include 'pred_*.jsonl' --include 'STEPS_2' --include 'step2.log' --exclude '*' \
      "ubuntu@${IP}:steering_leakage/runs/phase2/" runs/phase2/; then
    $SSH "touch -d @$T0 ~/SYNCED" && { log "synced ($1): $(ls runs/phase2/pred_*.jsonl runs/phase2/qwen_rollouts.jsonl runs/phase2/phase3_llama.jsonl 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"; LAST_SYNC=$(date +%s); return 0; }
  fi
  log "sync FAILED ($1)"; return 1
}
LAST_SYNC=0; LAST_STEPS=""
while :; do
  O=$($SSH 'cd steering_leakage; kill -0 $(cat sweep.pid) 2>/dev/null && echo RUNNING || echo STOPPED; tail -1 runs/phase2/STEPS_2 2>/dev/null' 2>/dev/null | tr '\n' ' ')
  log "${O:-ssh-failed}"
  STEPS=$(echo "$O" | sed 's/^[^ ]* *//')
  case "$O" in
    *STOPPED*)
      sync_now final && { grep -q ALL_DONE_P2_S2 runs/phase2/STEPS_2 2>/dev/null && R=JOB_DONE || R=JOB_STOPPED_INCOMPLETE; terminate $R; } ;;
    *RUNNING*)
      if [ "$STEPS" != "$LAST_STEPS" ] || [ $(( $(date +%s) - LAST_SYNC )) -ge 600 ]; then sync_now periodic && LAST_STEPS=$STEPS; fi ;;
  esac
  if [ $(date +%s) -ge $MACCAP ]; then log MAC_CAP; sync_now cap; terminate MAC_CAP; fi
  sleep 60
done
