#!/bin/bash
# Mac-side orchestrator for Phase 1 stage A. Restartable: state lives in runs/phase1_state/, so if this process
# dies, re-running it re-attaches to the same instance/job instead of launching a new one.
#  1. launch gpu_1x_a6000 (once), wait for ssh
#  2. arm the remote guard (guard_remote.sh): hard cap = launch + CAP_MIN; early stop only after a confirmed sync
#  3. sync code, install deps, start run_stageA_remote.sh (once)
#  4. every 60 s poll; rsync runs/phase1 -> Mac every 10 min and whenever a step finishes; after each successful
#     rsync, stamp ~/SYNCED on the box with the remote time at which that rsync STARTED
#  5. when the job has stopped and a full sync has completed: terminate, confirm GET /instances is empty
# Mac hard cap = launch + CAP_MIN - 5 min (final sync, then terminate). Secrets: read from .env, passed via stdin.
# Run detached:  nohup python3 -c 'import os,sys;os.setsid();os.execvp("caffeinate",["caffeinate","-i","bash",sys.argv[1]])' \
#                  experiments/phase1/orchestrate_stageA.sh >> runs/phase1_state/watch.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/../.."
set -a; . ./.env; set +a
A="https://cloud.lambdalabs.com/api/v1"
KEY=.keys/sae-cpu
CAP_MIN=${CAP_MIN:-240}
ST=runs/phase1_state; mkdir -p $ST runs/phase1
log(){ echo "$(date -u +%T) $*"; }
api(){ curl -s -m 30 -u "$LAMBDA_API_KEY:" "$@"; }
SSHO="-i $KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o ServerAliveInterval=15"

# 1. launch once
if [ ! -s $ST/id ]; then
  REG=$(api $A/instance-types | python3 -c 'import json,sys;r=json.load(sys.stdin)["data"]["gpu_1x_a6000"]["regions_with_capacity_available"];print(r[0]["name"] if r else "")')
  [ -z "$REG" ] && { log "NO_CAPACITY gpu_1x_a6000"; exit 2; }
  OUT=$(api -X POST $A/instance-operations/launch -H 'Content-Type: application/json' \
    -d "{\"region_name\":\"$REG\",\"instance_type_name\":\"gpu_1x_a6000\",\"ssh_key_names\":[\"sae-cpu\"],\"quantity\":1,\"name\":\"steering-leakage-p1A\"}")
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

# 2. wait for active + ssh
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

# 3. guard (once; re-armed if not running)
if ! $SSH 'pgrep -f "[g]uard_remote.sh" >/dev/null'; then
  rsync -az -e "ssh $SSHO" experiments/phase1/guard_remote.sh "ubuntu@${IP}:guard_remote.sh"
  printf '%s\n' "$LAMBDA_API_KEY" | $SSH "read -r LK; export LK; nohup setsid bash guard_remote.sh $ID $HARD > /dev/null 2>&1 < /dev/null & sleep 1; tail -1 guard.log"
fi

# 4. deploy + launch job (once)
if ! $SSH 'test -f steering_leakage/sweep.pid'; then
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .env --exclude .keys --exclude runs --exclude __pycache__ ./ "ubuntu@${IP}:steering_leakage/" || terminate DEPLOY_FAILED
  $SSH "mkdir -p steering_leakage/runs/phase0 steering_leakage/runs/phase1" && \
    rsync -az -e "ssh $SSHO" runs/phase0/directions_chat.pt "ubuntu@${IP}:steering_leakage/runs/phase0/" || terminate DEPLOY_FAILED
  $SSH 'pip install -q "transformers==4.46.3" "accelerate==1.1.1" "jinja2>=3.1" scikit-learn tqdm 2>&1 | grep -iv warning | tail -3; python3 -c "import transformers,jinja2;print(\"deps\",transformers.__version__,jinja2.__version__)"'
  printf '%s\n' "$HF_TOKEN" | $SSH 'read -r HF_TOKEN; export HF_TOKEN; cd steering_leakage; nohup setsid bash experiments/phase1/run_stageA_remote.sh > runs/phase1/stageA.log 2>&1 < /dev/null & echo $! > sweep.pid; echo pid $(cat sweep.pid)'
  log "job launched"
fi

# 5. poll + incremental sync
sync_now(){  # $1 = reason; returns 0 on success
  local T0; T0=$($SSH 'date +%s') || return 1
  if rsync -az --partial -e "ssh $SSHO" "ubuntu@${IP}:steering_leakage/runs/phase1/" runs/phase1/; then
    $SSH "touch -d @$T0 ~/SYNCED" && { log "synced ($1): $(ls runs/phase1 | tr '\n' ' ')"; LAST_SYNC=$(date +%s); return 0; }
  fi
  log "sync FAILED ($1)"; return 1
}
LAST_SYNC=0; LAST_STEPS=""
while :; do
  O=$($SSH 'cd steering_leakage; kill -0 $(cat sweep.pid) 2>/dev/null && echo RUNNING || echo STOPPED; echo "rows=$(wc -l < runs/phase1/rollouts.jsonl 2>/dev/null)"; tail -1 runs/phase1/STEPS 2>/dev/null' 2>/dev/null | tr '\n' ' ')
  log "${O:-ssh-failed}"
  STEPS=$(echo "$O" | sed 's/.*rows=[0-9]* *//')
  case "$O" in
    *STOPPED*)
      sync_now final && { grep -q ALL_DONE runs/phase1/STEPS 2>/dev/null && R=JOB_DONE || R=JOB_STOPPED_INCOMPLETE; terminate $R; } ;;
    *RUNNING*)
      if [ "$STEPS" != "$LAST_STEPS" ] || [ $(( $(date +%s) - LAST_SYNC )) -ge 600 ]; then sync_now periodic && LAST_STEPS=$STEPS; fi ;;
  esac
  if [ $(date +%s) -ge $MACCAP ]; then log MAC_CAP; sync_now cap; terminate MAC_CAP; fi
  sleep 60
done
