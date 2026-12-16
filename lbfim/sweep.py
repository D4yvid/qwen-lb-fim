"""Bit-target sweep: block-wise training, end-to-end training and eval for each target.

Usage:
    uv run python -m lbfim.sweep --teacher <path> --tokens 100000000

The sweep tries the targets in the order of --order (default 2.0, 1.0, 0.55, 0.3, 0.1).
It stops at the first target that fails. The selected model is the smallest
target that passes. When the first target fails, the sweep stops and reports. The owner
decides the next step. Each stage is skipped
when its output exists, so a restart continues where the sweep stopped.
Each stage runs as a subprocess of the stage CLI. A stage that fails with a
Metal command-buffer error runs again (lbfim.retry) and resumes from its
latest checkpoint.

Files for a target B, with run folder runs/<prefix>-bB (--name-prefix, default sweep):
    blockwise.done   the block-wise stage finished
    final/           the end-to-end stage finished (lbfim.train.e2e.write_final)
    eval.json        the merged eval of the student (see merge_evals)

The teacher eval goes to runs/<prefix>-teacher, unless --teacher-eval gives a file.
The end-to-end stage reads the teacher shards from --teacher-dir (default <data-dir>/teacher).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from lbfim.retry import run_with_retry

ORDER = [2.0, 1.0, 0.55, 0.3, 0.1]
NAME_PREFIX = "sweep"
EM_RATIO = 0.9
CROSSFILE_MIN_CASES = 20
CROSSFILE_MIN_RATE = 0.8


def crossfile_count(ev: dict) -> int:
    if "crossfile_n" in ev:
        return ev["crossfile_n"]
    return sum(1 for r in ev.get("results", []) if r["crossfile"])


def passes(eval: dict, teacher_eval: dict) -> bool:
    """True when the eval meets the quality bar.

    Total EM must be at least 0.9 times the teacher total EM. The cross-file
    set must have at least 20 cases, and its pass rate must be at least 0.8.
    """
    rate = eval.get("crossfile_pass_rate")
    if rate is None or crossfile_count(eval) < CROSSFILE_MIN_CASES:
        return False
    em_ok = eval["total"]["em"] >= EM_RATIO * teacher_eval["total"]["em"] - 1e-12
    return em_ok and rate >= CROSSFILE_MIN_RATE - 1e-12


def next_target(history: list[tuple[float, bool]], order: list[float] = ORDER) -> float | None:
    """The next bit target to try, or None when the sweep is over.

    The default order is 2.0, 1.0, 0.55, 0.3, 0.1. The sweep stops at the first failure.
    When the first target fails, there is no other target.
    """
    if not history:
        return order[0]
    if not history[-1][1] or len(history) >= len(order):
        return None
    return order[len(history)]


def merge_evals(heldout: dict | None, crossfile: dict) -> dict:
    """One eval dict from the held-out run and the cross-file run.

    Total and per-language scores come from the held-out run. Without a
    held-out run, they come from the cross-file run.
    """
    base = heldout if heldout is not None else crossfile
    return {
        "by_lang": base["by_lang"],
        "total": base["total"],
        "crossfile_pass_rate": crossfile["crossfile_pass_rate"],
        "crossfile_n": crossfile["total"]["n"],
    }


def run_cmd(cmd: list[str]) -> None:
    """Run one stage. Run it again after a Metal command-buffer error (see lbfim.retry)."""
    print("+", " ".join(cmd), flush=True)
    code = run_with_retry(cmd)
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def py(module: str, *args) -> list[str]:
    return [sys.executable, "-m", module, *map(str, args)]


def read_json(path: Path) -> dict | None:
    """The JSON in path, or None when the file is missing or unreadable (a partial write)."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def check_inputs(heldout: str | None, crossfile: str) -> None:
    """Raise ValueError when an eval set is missing or empty. Run it before any training."""
    for flag, path in (("--heldout", heldout), ("--crossfile", crossfile)):
        if path is None:
            continue
        p = Path(path)
        if not p.exists():
            raise ValueError(f"{flag} {path} does not exist")
        if (p.is_dir() and not any(p.iterdir())) or (p.is_file() and p.stat().st_size == 0):
            raise ValueError(f"{flag} {path} is empty")


def eval_model(model: str, out_dir: Path, heldout: str | None, crossfile: str, run=run_cmd) -> dict:
    """Run run_eval on the held-out set and the cross-file set. Skip each run whose JSON exists."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {}
    for name, path in (("heldout", heldout), ("crossfile", crossfile)):
        if path is None:
            continue
        out = out_dir / f"{name}.json"
        report = read_json(out)
        if report is None:
            run(py("lbfim.eval.run_eval", "--model", model, "--set", path, "--out", out))
            report = json.loads(out.read_text())
        parts[name] = report
    merged = merge_evals(parts.get("heldout"), parts["crossfile"])
    write_json_atomic(out_dir / "eval.json", merged)
    return merged


def run_target(target: float, args, run=run_cmd) -> dict:
    """Train and eval one target. Skip every stage whose output exists. Return the merged eval."""
    run_dir = Path(args.runs) / f"{_prefix(args)}-b{target}"
    done = run_dir / "blockwise.done"
    if not done.exists():
        run(py("lbfim.train.blockwise", "--teacher", args.teacher, "--eff-bit", target,
               "--run", run_dir, "--tokens-per-block", args.tokens_per_block,
               "--data-dir", args.data_dir))
        run_dir.mkdir(parents=True, exist_ok=True)
        done.write_text("done\n")
    if not (run_dir / "final" / "config.json").exists():
        cmd = py("lbfim.train.e2e", "--from", run_dir, "--eff-bit", target, "--tokens", args.tokens,
                 "--teacher", args.teacher, "--data-dir", args.data_dir, "--seed", args.seed)
        if getattr(args, "teacher_dir", None) is not None:
            cmd += ["--teacher-dir", str(args.teacher_dir)]
        if args.l2l:
            cmd.append("--l2l")
        run(cmd)
    return eval_model(str(run_dir / "final"), run_dir, args.heldout, args.crossfile, run)


def _prefix(args) -> str:
    return getattr(args, "name_prefix", NAME_PREFIX)


def get_teacher_eval(args, run=run_cmd) -> dict:
    if args.teacher_eval:
        return json.loads(Path(args.teacher_eval).read_text())
    out_dir = Path(args.runs) / f"{_prefix(args)}-teacher"
    return eval_model(args.teacher, out_dir, args.heldout, args.crossfile, run)


def sweep(args, run=run_cmd) -> list[tuple[float, bool]]:
    teacher_eval = get_teacher_eval(args, run)
    history: list[tuple[float, bool]] = []
    order = getattr(args, "order", ORDER)
    while (target := next_target(history, order)) is not None:
        ev = run_target(target, args, run)
        history.append((target, passes(ev, teacher_eval)))
        print(f"target {target}: {'pass' if history[-1][1] else 'fail'}", flush=True)
    return history


def parse_order(text: str) -> list[float]:
    """A comma list of floats, for example "1.0,0.55,0.3"."""
    try:
        order = [float(x) for x in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--order {text!r} is not a comma list of numbers") from None
    if not order:
        raise argparse.ArgumentTypeError("--order is empty")
    return order


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--teacher", required=True, help="path or Hugging Face id of the dense model")
    p.add_argument("--tokens", type=int, required=True, help="end-to-end training tokens per target")
    p.add_argument("--tokens-per-block", type=int, default=2_000_000)
    p.add_argument("--runs", default="runs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--l2l", action="store_true",
                   help="add the hidden-state MSE to the end-to-end stage (uses more memory). Default: off")
    p.add_argument("--heldout", default="data/samples/heldout",
                   help="held-out sample shards, or 'none' to skip the held-out set")
    p.add_argument("--crossfile", default="evalsets/crossfile", help="directory of cross-file cases")
    p.add_argument("--teacher-eval", default=None,
                   help="merged eval JSON of the teacher. Default: eval the teacher into runs/<prefix>-teacher")
    p.add_argument("--order", type=parse_order, default=list(ORDER),
                   help="bit targets in sweep order, a comma list. Default: 2.0,1.0,0.55,0.3,0.1")
    p.add_argument("--name-prefix", default=NAME_PREFIX,
                   help="run folders are runs/<prefix>-b<target> and runs/<prefix>-teacher. Default: sweep")
    p.add_argument("--teacher-dir", default=None,
                   help="folder of the stored teacher shards. Default: <data-dir>/teacher (data/teacher)")
    return p


def main(argv=None):
    from lbfim.memlimits import apply_memory_limits

    apply_memory_limits()

    p = build_parser()
    args = p.parse_args(argv)
    if args.heldout.lower() == "none":
        args.heldout = None
    try:
        check_inputs(args.heldout, args.crossfile)
    except ValueError as e:
        p.error(str(e))

    history = sweep(args)
    selected = [t for t, ok in history if ok]
    print("history:", history)
    print("selected:", min(selected) if selected else "none: stop and ask the owner")


if __name__ == "__main__":
    main()
