import json
from types import SimpleNamespace

import pytest

from lbfim.sweep import check_inputs, eval_model, merge_evals, next_target, passes, sweep


@pytest.mark.parametrize("history,expected", [
    ([], 2.0),
    ([(2.0, True)], 1.0),
    ([(2.0, False)], None),
    ([(2.0, True), (1.0, True)], 0.55),
    ([(2.0, True), (1.0, True), (0.55, False)], None),
    ([(2.0, True), (1.0, True), (0.55, True), (0.3, True)], 0.1),
    ([(2.0, True), (1.0, True), (0.55, True), (0.3, True), (0.1, True)], None),
])
def test_next_target(history, expected):
    assert next_target(history) == expected


def ev(em, rate, n=20):
    return {"total": {"em": em}, "crossfile_pass_rate": rate, "crossfile_n": n}


TEACHER = ev(0.5, 1.0)


def test_passes_at_exact_limits():
    assert passes(ev(0.45, 0.8, 20), TEACHER)


@pytest.mark.parametrize("student", [
    ev(0.449, 0.8),   # EM just under 90 percent of the teacher
    ev(0.45, 0.79),   # cross-file rate just under 0.8
    ev(0.45, 0.8, 19),  # too few cross-file cases
    ev(0.45, None, 0),  # no cross-file set
])
def test_fails_just_outside_limits(student):
    assert not passes(student, TEACHER)


def test_passes_counts_crossfile_rows_without_crossfile_n():
    rows = [{"crossfile": True}] * 20 + [{"crossfile": False}] * 5
    student = {"total": {"em": 0.5}, "crossfile_pass_rate": 0.9, "results": rows}
    assert passes(student, TEACHER)


def test_merge_evals_takes_total_from_heldout():
    held = {"by_lang": {"c": {}}, "total": {"n": 5, "em": 0.7}, "crossfile_pass_rate": None}
    cross = {"by_lang": {}, "total": {"n": 21, "em": 0.1}, "crossfile_pass_rate": 0.6}
    assert merge_evals(held, cross) == {
        "by_lang": {"c": {}}, "total": {"n": 5, "em": 0.7},
        "crossfile_pass_rate": 0.6, "crossfile_n": 21}


def fake_runner(calls, scores):
    """A stage runner that writes the files of each stage. scores maps a model folder name to the cross-file rate."""
    def run(cmd):
        calls.append(cmd)
        mod = cmd[2]
        arg = lambda flag: cmd[cmd.index(flag) + 1]
        if mod == "lbfim.train.e2e":
            final = __import__("pathlib").Path(arg("--from")) / "final"
            final.mkdir(parents=True)
            (final / "config.json").write_text("{}")
        elif mod == "lbfim.eval.run_eval":
            model = arg("--model")
            name = model.split("/")[-2] if model.endswith("final") else "teacher"
            rate = scores.get(name, 1.0)
            is_cross = arg("--set").endswith("crossfile")
            out = {"by_lang": {}, "total": {"n": 21 if is_cross else 10, "em": rate},
                   "crossfile_pass_rate": rate if is_cross else None}
            __import__("pathlib").Path(arg("--out")).write_text(json.dumps(out))
    return run


def args_for(tmp_path):
    return SimpleNamespace(
        teacher="teacher", tokens=10, tokens_per_block=5, runs=str(tmp_path / "runs"),
        data_dir="data", seed=0, l2l=False, heldout="held", crossfile="x/crossfile", teacher_eval=None)


def test_sweep_stops_at_first_failure_and_resumes(tmp_path):
    calls = []
    scores = {"sweep-b0.3": 0.5}
    history = sweep(args_for(tmp_path), fake_runner(calls, scores))
    assert history == [(2.0, True), (1.0, True), (0.55, True), (0.3, False)]
    mods = [c[2] for c in calls]
    assert mods.count("lbfim.train.blockwise") == 4
    assert mods.count("lbfim.train.e2e") == 4

    # A restart runs no stage again: every output exists.
    calls2 = []
    assert sweep(args_for(tmp_path), fake_runner(calls2, scores)) == history
    assert calls2 == []


def test_sweep_stops_when_2_0_fails(tmp_path):
    history = sweep(args_for(tmp_path), fake_runner([], {"sweep-b2.0": 0.0}))
    assert history == [(2.0, False)]


def test_l2l_reaches_e2e_command(tmp_path):
    for flag in (False, True):
        calls = []
        args = args_for(tmp_path / str(flag))
        args.l2l = flag
        sweep(args, fake_runner(calls, {"sweep-b2.0": 0.0}))
        e2e = [c for c in calls if c[2] == "lbfim.train.e2e"]
        assert e2e and all(("--l2l" in c) is flag for c in e2e)


def test_check_inputs(tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    (full / "a.json").write_text("{}")
    empty = tmp_path / "empty"
    empty.mkdir()
    check_inputs(str(full), str(full))
    check_inputs(None, str(full))
    with pytest.raises(ValueError, match="--heldout .* does not exist"):
        check_inputs(str(tmp_path / "none"), str(full))
    with pytest.raises(ValueError, match="--crossfile .* is empty"):
        check_inputs(None, str(empty))


def test_partial_eval_json_is_rerun(tmp_path):
    (tmp_path / "crossfile.json").write_text('{"by_lang": {')  # a killed write
    calls = []
    merged = eval_model("teacher", tmp_path, None, "x/crossfile", fake_runner(calls, {}))
    assert len([c for c in calls if c[2] == "lbfim.eval.run_eval"]) == 1
    assert merged["crossfile_n"] == 21


# Task 19: sweep order, run-folder prefix and teacher-logit folder.


@pytest.mark.parametrize("history,expected", [
    ([], 1.0),
    ([(1.0, True)], 0.55),
    ([(1.0, False)], None),
    ([(1.0, True), (0.55, True)], 0.3),
    ([(1.0, True), (0.55, True), (0.3, True)], None),
])
def test_next_target_with_custom_order(history, expected):
    assert next_target(history, [1.0, 0.55, 0.3]) == expected


def test_parser_defaults_keep_the_05b_behavior():
    from lbfim.sweep import ORDER, build_parser

    args = build_parser().parse_args(["--teacher", "t", "--tokens", "5"])
    assert args.order == ORDER == [2.0, 1.0, 0.55, 0.3, 0.1]
    assert args.name_prefix == "sweep"
    assert args.teacher_dir is None


def test_parser_reads_order_prefix_and_teacher_dir():
    from lbfim.sweep import build_parser

    args = build_parser().parse_args([
        "--teacher", "t", "--tokens", "5", "--order", "1.0,0.55,0.3",
        "--name-prefix", "sweep15", "--teacher-dir", "data/teacher-1.5b"])
    assert args.order == [1.0, 0.55, 0.3]
    assert args.name_prefix == "sweep15"
    assert args.teacher_dir == "data/teacher-1.5b"


def test_default_sweep_folders_and_commands_are_unchanged(tmp_path):
    calls = []
    sweep(args_for(tmp_path), fake_runner(calls, {"sweep-b2.0": 0.0}))
    runs = tmp_path / "runs"
    assert (runs / "sweep-teacher" / "eval.json").exists()
    assert (runs / "sweep-b2.0" / "eval.json").exists()
    assert not any("--teacher-dir" in c for c in calls)


def test_sweep_uses_order_prefix_and_teacher_dir(tmp_path):
    calls = []
    args = args_for(tmp_path)
    args.order = [1.0, 0.55, 0.3]
    args.name_prefix = "sweep15"
    args.teacher_dir = "data/teacher-1.5b"
    history = sweep(args, fake_runner(calls, {"sweep15-b0.55": 0.5}))
    assert history == [(1.0, True), (0.55, False)]
    runs = tmp_path / "runs"
    assert (runs / "sweep15-teacher" / "eval.json").exists()
    assert (runs / "sweep15-b1.0" / "final" / "config.json").exists()
    assert (runs / "sweep15-b0.55" / "eval.json").exists()
    assert not (runs / "sweep-teacher").exists()
    assert not list(runs.glob("sweep-b*"))
    e2e = [c for c in calls if c[2] == "lbfim.train.e2e"]
    assert len(e2e) == 2
    assert all(c[c.index("--teacher-dir") + 1] == "data/teacher-1.5b" for c in e2e)
    blockwise = [c for c in calls if c[2] == "lbfim.train.blockwise"]
    assert [c[c.index("--run") + 1] for c in blockwise] == [
        str(runs / "sweep15-b1.0"), str(runs / "sweep15-b0.55")]


def test_sweep_stops_when_the_first_custom_target_fails(tmp_path):
    args = args_for(tmp_path)
    args.order = [1.0, 0.55, 0.3]
    args.name_prefix = "sweep15"
    history = sweep(args, fake_runner([], {"sweep15-b1.0": 0.0}))
    assert history == [(1.0, False)]
