#!/usr/bin/env bash
# Mac side: after data_and_launch*.sh uploaded the samples to the 0.5B host, send the same
# samples and code to the 1.5B host and start run_all_15b.sh there.
# Env: GPU15_HOST, GPU15_PORT (the 1.5B host). Run detached, log to runs/logs/launch_15b.log.
set -euo pipefail
cd "$(dirname "$0")/../.."
H=${GPU15_HOST:?set GPU15_HOST}; P=${GPU15_PORT:?set GPU15_PORT}
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=15"
echo "=== wait for the samples upload $(date '+%F %T')"
until grep -q "^PASS: upload" runs/logs/data_and_launch.log 2>/dev/null; do
  grep -q "^FAIL" runs/logs/data_and_launch.log 2>/dev/null && { echo "FAIL: launcher failed"; exit 1; }
  sleep 30
done
echo "=== upload to the 1.5B host $(date '+%F %T')"
git bundle create runs/littlebit-fim.bundle training-pipeline
scp -q $O -P $P runs/samples-web.tgz runs/littlebit-fim.bundle scripts/remote/run_all_15b.sh root@$H:/root/run/
echo "PASS: upload"
echo "=== start run_all_15b.sh $(date '+%F %T')"
ssh $O -p $P root@$H 'set -e
cd /root/run/littlebit-fim && git pull -q /root/run/littlebit-fim.bundle training-pipeline && git log --oneline -1
tar -xzf /root/run/samples-web.tgz -C /root/run/littlebit-fim && ls data/samples
tmux kill-session -t lbfim15 2>/dev/null || true
tmux new-session -d -s lbfim15 "E2E_TOKENS=10000000 TPB=2000000 bash /root/run/run_all_15b.sh; echo ended; sleep infinity"
tmux ls'
echo "=== DONE $(date '+%F %T')"
