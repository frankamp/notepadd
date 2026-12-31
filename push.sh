#!/usr/bin/env bash
# Push main to GitHub over a flaky connection: one commit at a time, oldest first, so a drop only costs
# the current one. Keeps trying for about ten minutes. Stops at once if retrying cannot help.
cd "$(dirname "$0")" || exit 1
export GIT_TERMINAL_PROMPT=0
end=$((SECONDS + ${1:-600})) wait=3
while [ $SECONDS -lt $end ]; do
  there=$(git -c http.lowSpeedLimit=1 -c http.lowSpeedTime=20 ls-remote origin refs/heads/main 2>&1)
  if [ $? -eq 0 ]; then
    there=${there%%[[:space:]]*}
    [ "$there" = "$(git rev-parse main)" ] && { git fetch -q origin 2>/dev/null; echo "Pushed: GitHub is at $(git log -1 --format='%h %s' main)"; exit 0; }
    if [ -n "$there" ] && ! git merge-base --is-ancestor "$there" main 2>/dev/null; then
      echo "GitHub has commits that are not here. Pull first."; exit 1
    fi
    next=$(git rev-list --reverse ${there:+"$there"..}main | head -1)
    echo "$(date +%T)  sending $(git log -1 --format='%h %s' "$next")"
    # give up on a stalled upload after 30 seconds of silence, not on a slow one
    said=$(git -c http.version=HTTP/1.1 -c http.postBuffer=52428800 -c http.lowSpeedLimit=100 -c http.lowSpeedTime=30 push origin "$next:refs/heads/main" 2>&1) && { wait=3; continue; }
  else
    said=$there
  fi
  echo "$said" | grep -vE '^(To |$)' | tail -3 | sed 's/^/          /'
  if echo "$said" | grep -qiE 'authentication failed|could not read username|permission|403|protected branch|exceeds|non-fast-forward'; then
    echo "Retrying will not fix that."; exit 1
  fi
  echo "          trying again in ${wait}s"
  sleep $wait
  wait=$((wait < 30 ? wait * 2 : 30))
done
echo "Still not pushed. Run ./push.sh again when the network is back."; exit 1
