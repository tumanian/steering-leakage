#!/bin/bash
# Remote self-terminate guard (runs detached on the GPU box; works even with laptop off).
# Lambda key stays strictly in env var LK (never written to disk).
# Usage: LK=... nohup setsid bash guard_remote.sh INSTANCE_ID HARD_EPOCH [RUN_DIR] &
ID=$1
HARD=$2
RUN_DIR=${3:-runs/swarm_s01}

mkdir -p ~/steering_leakage "$RUN_DIR"
cd ~/steering_leakage || exit 1

log(){ echo "$(date -u +%T) $*" >> ~/guard.log; }
term(){
  log "terminate: $1"
  local out
  out=$(curl -sS -m 20 -w " HTTP=%{http_code}" -u "$LK:" -X POST \
    https://cloud.lambdalabs.com/api/v1/instance-operations/terminate \
    -H "Content-Type: application/json" -d "{\"instance_ids\":[\"$ID\"]}" 2>&1)
  log "resp: $out"
}

# Independent fallback kill timer in case this guard loop ever exits unexpectedly
WAIT_FALLBACK=$(( HARD - $(date +%s) + 90 ))
[ "$WAIT_FALLBACK" -lt 10 ] && WAIT_FALLBACK=10
nohup setsid bash -c "sleep $WAIT_FALLBACK; while :; do curl -sS -m 20 -u \"\$LK:\" -X POST https://cloud.lambdalabs.com/api/v1/instance-operations/terminate -H 'Content-Type: application/json' -d '{\"instance_ids\":[\"$ID\"]}' >> ~/guard_fallback.log 2>&1; echo >> ~/guard_fallback.log; sleep 30; done" >/dev/null 2>&1 </dev/null &

log "armed id=${ID:0:8} hard=$(date -u -d @$HARD +%T 2>/dev/null || echo $HARD) run_dir=$RUN_DIR"
while :; do
  sleep 30
  now=$(date +%s)
  if [ "$now" -ge "$HARD" ]; then
    term HARD_CAP
    sleep 20
    continue
  fi
  [ -f sweep.pid ] || continue
  kill -0 "$(cat sweep.pid)" 2>/dev/null && continue
  [ -f ~/SYNCED ] || continue
  [ -z "$(find "$RUN_DIR" -newer ~/SYNCED -print -quit 2>/dev/null)" ] || continue
  if [ $(( now - $(stat -c %Y ~/SYNCED 2>/dev/null || echo "$now") )) -ge 300 ]; then
    term SYNCED_AND_DONE
    sleep 20
  fi
done
