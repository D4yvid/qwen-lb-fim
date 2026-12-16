import io
import subprocess
import sys

import pytest

from lbfim import sweep
from lbfim.retry import MAX_RETRIES, run_with_retry

METAL = (
    "RuntimeError: [METAL] Command buffer execution failed: Impacting Interactivity "
    "(0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)."
)


def fake_stage(tmp_path, fail_times, message=METAL, code=1):
    """A command that fails fail_times times with message and exit code, then exits 0. It counts its runs in a file."""
    counter = tmp_path / "runs.txt"
    script = (
        "import pathlib, sys\n"
        f"p = pathlib.Path({str(counter)!r})\n"
        "n = int(p.read_text()) if p.exists() else 0\n"
        "p.write_text(str(n + 1))\n"
        "print('run', n + 1, flush=True)\n"
        f"if n < {fail_times}:\n"
        f"    print({message!r}, file=sys.stderr)\n"
        f"    sys.exit({code})\n"
    )
    return [sys.executable, "-c", script], lambda: int(counter.read_text())


def test_retries_after_metal_error_until_success(tmp_path):
    cmd, runs = fake_stage(tmp_path, fail_times=2)
    out = io.StringIO()
    assert run_with_retry(cmd, out=out) == 0
    assert runs() == 3
    text = out.getvalue()
    assert "run 1" in text and "run 3" in text and "Impacting Interactivity" in text
    assert text.count("retry: Metal error") == 2


@pytest.mark.parametrize("message", [
    "Impacting Interactivity",
    "[METAL] Command buffer execution failed: Discarded (victim of GPU error/recovery)",
])
def test_each_metal_message_causes_a_retry(tmp_path, message):
    cmd, runs = fake_stage(tmp_path, fail_times=1, message=message)
    assert run_with_retry(cmd, out=io.StringIO()) == 0
    assert runs() == 2


def test_other_errors_are_not_retried(tmp_path):
    cmd, runs = fake_stage(tmp_path, fail_times=1, message="ValueError: bad input", code=3)
    assert run_with_retry(cmd, out=io.StringIO()) == 3
    assert runs() == 1


def test_stops_after_max_retries(tmp_path):
    cmd, runs = fake_stage(tmp_path, fail_times=100)
    out = io.StringIO()
    assert run_with_retry(cmd, out=out) == 1
    assert runs() == MAX_RETRIES + 1
    assert "stop" in out.getvalue()


def test_cli_returns_exit_code(tmp_path):
    cmd, runs = fake_stage(tmp_path, fail_times=1)
    done = subprocess.run([sys.executable, "-m", "lbfim.retry", *cmd], capture_output=True, text=True)
    assert done.returncode == 0 and runs() == 2
    assert "retry: Metal error" in done.stdout


def test_sweep_stage_runner_retries(tmp_path, capsys):
    (tmp_path / "metal").mkdir()
    cmd, runs = fake_stage(tmp_path / "metal", fail_times=1)
    sweep.run_cmd(cmd)
    assert runs() == 2
    assert "retry: Metal error" in capsys.readouterr().out

    (tmp_path / "other").mkdir()
    cmd, runs = fake_stage(tmp_path / "other", fail_times=1, message="ValueError: bad input")
    with pytest.raises(subprocess.CalledProcessError):
        sweep.run_cmd(cmd)
    assert runs() == 1
