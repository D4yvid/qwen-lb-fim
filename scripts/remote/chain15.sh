#!/usr/bin/env bash
# Start the 1.5B pipeline only after the NEW 0.5B pipeline prints "=== DONE". Stop on "=== STOPPED".
# The 0.5B launcher moves the old pipeline.log away, so wait for a new file (new inode) first.
L=/root/run/pipeline.log
old=$(stat -c %i $L 2>/dev/null || echo none)
echo "waiting for a new 0.5B log (old inode $old) $(date -u)"
until [ -f $L ] && [ "$(stat -c %i $L)" != "$old" ]; do sleep 30; done
echo "new log found, waiting for the 0.5B run to finish $(date -u)"
until grep -qE "^=== (DONE|STOPPED)" $L; do sleep 60; done
if grep -q "^=== STOPPED" $L; then echo "0.5B run STOPPED: the 1.5B does not start $(date -u)"; exit 1; fi
echo "0.5B done, starting the 1.5B $(date -u)"
bash /root/run/run_all_15b.sh
