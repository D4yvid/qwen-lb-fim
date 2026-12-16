import mlx.core as mx
import pytest

from lbfim import memlimits
from lbfim.memlimits import CACHE_ENV, MEMORY_ENV, apply_memory_limits


@pytest.fixture
def calls(monkeypatch):
    seen = {}
    monkeypatch.setattr(mx, "set_memory_limit", lambda n: seen.__setitem__("memory", n))
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: seen.__setitem__("cache", n))
    monkeypatch.delenv(MEMORY_ENV, raising=False)
    monkeypatch.delenv(CACHE_ENV, raising=False)
    return seen


def test_default_is_8_and_1_gib(calls):
    assert apply_memory_limits() == (8 * 2**30, 1 * 2**30)
    assert calls == {"memory": 8 * 2**30, "cache": 1 * 2**30}


def test_environment_overrides_the_limits(calls, monkeypatch):
    monkeypatch.setenv(MEMORY_ENV, "28")
    monkeypatch.setenv(CACHE_ENV, "0.5")
    apply_memory_limits()
    assert calls == {"memory": 28 * 2**30, "cache": 2**29}


@pytest.mark.parametrize("value", ["none", "NONE", " None "])
def test_none_keeps_the_mlx_default(calls, monkeypatch, value):
    monkeypatch.setenv(MEMORY_ENV, value)
    assert apply_memory_limits() == (None, 1 * 2**30)
    assert calls == {"cache": 1 * 2**30}
    monkeypatch.setenv(CACHE_ENV, value)
    calls.clear()
    assert apply_memory_limits() == (None, None)
    assert calls == {}


@pytest.mark.parametrize("env", [MEMORY_ENV, CACHE_ENV])
@pytest.mark.parametrize("value", ["abc", "0", "-2", "nan", "inf", "8GB"])
def test_bad_value_raises_a_clear_error(calls, monkeypatch, env, value):
    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError, match=env):
        apply_memory_limits()
    assert calls == {}


def test_module_defaults():
    assert memlimits.DEFAULT_MEMORY_GB == 8 and memlimits.DEFAULT_CACHE_GB == 1
