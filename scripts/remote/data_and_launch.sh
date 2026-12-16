#!/usr/bin/env bash
# Mac side: finish the C + web data, then start the full pipeline on the GPU host.
# Steps: wait for the HTML parquet download, build the html store, make the samples,
# upload them, move the old-language outputs away on the GPU, and start run_all.sh.
# Run it detached: nohup bash scripts/remote/data_and_launch.sh > runs/logs/data_and_launch.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
SSH="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=15 -p ${GPU_PORT:?set GPU_PORT} root@${GPU_HOST:?set GPU_HOST}"
SCP="scp -q -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -P ${GPU_PORT:?set GPU_PORT}"
step() { echo; echo "=== $1 $(date '+%F %T')"; }

step "wait for the HTML download"
until grep -q "^EXIT" runs/logs/hf-html.log 2>/dev/null; do sleep 30; done
grep -q "^EXIT 0" runs/logs/hf-html.log || { echo "FAIL: hf download did not exit 0"; exit 1; }
n=$(ls data/hf-html/data/html/*.parquet | wc -l | tr -d ' ')
[ "$n" = "308" ] || { echo "FAIL: $n of 308 html parquet files"; exit 1; }
echo "PASS: 308 html parquet files"

step "html store"
uv run --no-sync python -m lbfim.data.stack --lang html --fraction 0.03 --local data/hf-html
echo "PASS: html store"

step "samples"
mkdir -p data/old-lang
[ -d data/samples/train ] && mv data/samples data/old-lang/samples-$(date +%s)
uv run --no-sync python -m lbfim.data.samples --split heldout --n 2000 --seed 1
uv run --no-sync python -m lbfim.data.samples --split heldout16k --n 500 --profile eval16k --seed 2
uv run --no-sync python -m lbfim.data.samples --split train --n 100000000 --seed 0
{ cat data/samples/STATS.md 2>/dev/null | tail -20; } || true
echo "PASS: samples"

step "upload"
COPYFILE_DISABLE=1 tar -czf runs/samples-web.tgz data/samples/train data/samples/heldout data/samples/heldout16k
ls -la runs/samples-web.tgz
git bundle create runs/littlebit-fim.bundle training-pipeline
$SCP runs/samples-web.tgz root@${GPU_HOST}:/root/xfer/samples-web.tgz
$SCP runs/littlebit-fim.bundle scripts/remote/run_all.sh root@${GPU_HOST}:/root/run/
echo "PASS: upload"

step "start the pipeline on the GPU"
$SSH 'set -e
tmux kill-session -t lbfim 2>/dev/null || true
tmux kill-session -t probe 2>/dev/null || true
tmux kill-session -t batch 2>/dev/null || true
cd /root/run/littlebit-fim
git pull -q /root/run/littlebit-fim.bundle training-pipeline
old=/root/old-lang/$(date +%s); mkdir -p $old
for d in data/samples data/teacher runs/teacher-ft runs/teacher-ft-train runs/sweep-teacher runs/cudatest runs/e2etest; do [ -e $d ] && mv $d $old/ || true; done
tar -xzf /root/xfer/samples-web.tgz -C /root/run/littlebit-fim
ls data/samples
mv /root/run/pipeline.log $old/ 2>/dev/null || true
tmux new-session -d -s lbfim "E2E_TOKENS=10000000 TPB=2000000 bash /root/run/run_all.sh; echo ended; sleep infinity"
tmux ls'
echo "PASS: pipeline started"
echo "=== DONE $(date '+%F %T')"
