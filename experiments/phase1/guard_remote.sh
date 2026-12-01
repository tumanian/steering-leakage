#!/bin/bash
# Remote self-terminate guard (runs detached on the GPU box). Lambda key only in env var LK (never on disk).
# Terminates the instance when EITHER
#   (a) the hard cap epoch HARD is reached, OR
#   (b) the job is no longer running AND the Mac has confirmed a sync (~/SYNCED, mtime = remote time when that
#       sync STARTED) that is newer than every file in runs/phase1, AND that confirmation is >= 10 min old
#       (giving the Mac watcher time to terminate first).
# Usage: LK=... nohup setsid bash guard_remote.sh INSTANCE_ID HARD_EPOCH &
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
  [ -z "$(find runs/phase1 -newer ~/SYNCED -print -quit)" ] || continue
  [ $(( now - $(stat -c %Y ~/SYNCED) )) -ge 600 ] && { term SYNCED_AND_DONE; sleep 300; }
done
