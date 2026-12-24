#!/bin/bash
# Remote self-terminate guard for paper stages (checks runs/paper instead of runs/phase1).
ID=$1; HARD=$2
cd ~/steering_leakage
log(){ echo "$(date -u +%T) $*" >> ~/guard.log; }
term(){ log "terminate: $1"; curl -s -u "$LK:" -X POST https://cloud.lambdalabs.com/api/v1/instance-operations/terminate \
  -H "Content-Type: application/json" -d "{\"instance_ids\":[\"$ID\"]}" >> ~/guard.log 2>&1; echo >> ~/guard.log; }
log "armed id=${ID:0:8} hard=$(date -u -d @$HARD +%T)"
while :; do
  sleep 60
  now=$(date +%s)
  if [ "$now" -ge "$HARD" ]; then term HARD_CAP; sleep 300; continue; fi
  [ -f sweep.pid ] || continue
  kill -0 "$(cat sweep.pid)" 2>/dev/null && continue
  [ -f ~/SYNCED ] || continue
  [ -z "$(find runs/paper -newer ~/SYNCED -print -quit 2>/dev/null)" ] || continue
  [ $(( now - $(stat -c %Y ~/SYNCED) )) -ge 600 ] && { term SYNCED_AND_DONE; sleep 300; }
done
