"""Run a stage command again after a Metal command-buffer error.

The macOS GPU watchdog can stop a long Metal command buffer ("Impacting
Interactivity"). The process then exits with an error, but the same command
works when it runs again. The training stages resume from their latest
checkpoint, so a new run loses at most one checkpoint interval.

Usage:
    uv run python -m lbfim.retry python -m lbfim.train.e2e --from runs/<name> ...
"""

import re
import subprocess
import sys
from collections import deque

# The error text of a failed Metal command buffer, as MLX prints it.
METAL_ERROR = re.compile(
    r"Impacting Interactivity|\[METAL\] Command buffer execution failed|kIOGPUCommandBufferCallbackError"
)
MAX_RETRIES = 5
# The search for the error uses the last lines of the output only. The error
# and its traceback are at the end.
TAIL_LINES = 200


def _run_once(cmd, out):
    """Run cmd and copy its output (stdout and stderr) to out. Return (exit code, last output lines)."""
    tail = deque(maxlen=TAIL_LINES)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace") as p:
        for line in p.stdout:
            out.write(line)
            out.flush()
            tail.append(line)
    return p.returncode, "".join(tail)


def run_with_retry(cmd, retries=MAX_RETRIES, out=None):
    """Run cmd. Return its exit code.

    When cmd fails and its output has a Metal command-buffer error, run cmd
    again, at most retries more times. Other failures return at once.
    """
    out = out if out is not None else sys.stdout
    for attempt in range(retries + 1):
        code, tail = _run_once(cmd, out)
        if code == 0 or not METAL_ERROR.search(tail):
            return code
        if attempt < retries:
            out.write(f"retry: Metal error (exit {code}), run {attempt + 2} of at most {retries + 1}\n")
            out.flush()
    out.write(f"retry: Metal error after {retries + 1} runs, stop\n")
    out.flush()
    return code


def main(argv=None):
    cmd = list(sys.argv[1:] if argv is None else argv)
    if not cmd:
        sys.exit("usage: python -m lbfim.retry COMMAND [ARG...]")
    sys.exit(run_with_retry(cmd))


if __name__ == "__main__":
    main()
