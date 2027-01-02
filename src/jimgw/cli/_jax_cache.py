"""Keep the programs that JAX compiles on disk, for later runs."""

import hashlib
import logging
import os
import platform
from pathlib import Path

import jax

from jimgw.core.single_event.native_cache import private_directory

logger = logging.getLogger(__name__)


def _processor() -> str:
    """Return a name for the instruction set of this processor.

    Programs compiled for one processor may fail on another one with the same home directory.
    """
    found = [platform.machine(), platform.processor()]
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        lines = []
    for field in ("model name", "flags", "Features"):
        found += [line for line in lines if line.startswith(field)][:1]
    return hashlib.sha256("\n".join(found).encode()).hexdigest()[:16]


def start_jax_cache() -> None:
    """Let JAX store its compiled programs, unless the user has chosen a directory for JAX.

    ``JIM_JAX_CACHE_DIR`` names another directory, or is ``off`` for no cache.
    """
    chosen = os.environ.get("JIM_JAX_CACHE_DIR")
    if os.name != "posix" or chosen == "off" or jax.config.jax_compilation_cache_dir:
        return
    try:
        directory = private_directory("JIM_JAX_CACHE_DIR", "jax") / _processor()
        directory.mkdir(mode=0o700, exist_ok=True)
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("JAX cache unavailable (%s). Compiling everything.", exc)
        return
    jax.config.update("jax_compilation_cache_dir", str(directory))
    logger.info("JAX keeps its compiled programs in %s", directory)
