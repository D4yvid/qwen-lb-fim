"""Every script must compile. No other test imports most of them."""

import py_compile
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PY = sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "scripts" / "remote").glob("*.py"))
SH = sorted((ROOT / "scripts").glob("*.sh")) + sorted((ROOT / "scripts" / "remote").glob("*.sh"))


@pytest.mark.parametrize("path", PY, ids=lambda p: str(p.relative_to(ROOT)))
def test_python_script_compiles(path, tmp_path):
    py_compile.compile(str(path), cfile=str(tmp_path / "out.pyc"), doraise=True)


@pytest.mark.parametrize("path", SH, ids=lambda p: str(p.relative_to(ROOT)))
def test_shell_script_parses(path):
    r = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_script_list_is_not_empty():
    assert any(p.name == "e2e_memory.py" for p in PY)
