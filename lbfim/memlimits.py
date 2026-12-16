"""MLX memory limits from environment variables.

LBFIM_MEMORY_LIMIT_GB sets the MLX memory limit in GiB (default 8).
LBFIM_CACHE_LIMIT_GB sets the MLX cache limit in GiB (default 1).
The value `none` keeps the MLX default, so MLX can use all device memory.
"""

import os

import mlx.core as mx

MEMORY_ENV = "LBFIM_MEMORY_LIMIT_GB"
CACHE_ENV = "LBFIM_CACHE_LIMIT_GB"
DEFAULT_MEMORY_GB = 8
DEFAULT_CACHE_GB = 1


def _limit_bytes(name, default_gb):
    """Return the limit in bytes from environment variable name, or None for `none`."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return int(default_gb * 2**30)
    value = raw.strip()
    if value.lower() == "none":
        return None
    try:
        gb = float(value)
    except ValueError:
        gb = float("nan")
    if not gb > 0 or gb == float("inf"):
        raise ValueError(f"{name}={raw!r} is not valid. Use a positive number of GiB or 'none'.")
    return int(gb * 2**30)


def apply_memory_limits():
    """Set the MLX memory and cache limits from the environment. Return (memory_bytes, cache_bytes).

    A None value in the result means that the limit was not set.
    """
    memory = _limit_bytes(MEMORY_ENV, DEFAULT_MEMORY_GB)
    cache = _limit_bytes(CACHE_ENV, DEFAULT_CACHE_GB)
    if memory is not None:
        mx.set_memory_limit(memory)
    if cache is not None:
        mx.set_cache_limit(cache)
    return memory, cache
