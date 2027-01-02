"""Tests for the directory of the programs that JAX compiles."""

import jax
import pytest

from jimgw.cli import _jax_cache


@pytest.fixture
def environment(monkeypatch, tmp_path):
    """Start without a directory, and restore the setting of JAX afterwards."""
    before = jax.config.jax_compilation_cache_dir
    jax.config.update("jax_compilation_cache_dir", None)
    monkeypatch.delenv("JIM_JAX_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    yield monkeypatch
    jax.config.update("jax_compilation_cache_dir", before)


def test_cache_is_private_and_separate_for_each_processor(environment, tmp_path):
    _jax_cache.start_jax_cache()
    first = jax.config.jax_compilation_cache_dir
    root = tmp_path / "jimgw" / "jax"
    assert first == str(root / _jax_cache._processor())
    assert root.stat().st_mode & 0o077 == 0
    jax.config.update("jax_compilation_cache_dir", None)
    environment.setattr(_jax_cache.platform, "processor", lambda: "another one")
    _jax_cache.start_jax_cache()
    assert jax.config.jax_compilation_cache_dir not in (None, first)


def test_cache_can_be_moved_or_switched_off(environment, tmp_path):
    environment.setenv("JIM_JAX_CACHE_DIR", "off")
    _jax_cache.start_jax_cache()
    assert jax.config.jax_compilation_cache_dir is None
    environment.setenv("JIM_JAX_CACHE_DIR", str(tmp_path / "other"))
    _jax_cache.start_jax_cache()
    assert jax.config.jax_compilation_cache_dir.startswith(str(tmp_path / "other"))


def test_a_directory_chosen_for_jax_is_kept(environment, tmp_path):
    jax.config.update("jax_compilation_cache_dir", str(tmp_path / "mine"))
    _jax_cache.start_jax_cache()
    assert jax.config.jax_compilation_cache_dir == str(tmp_path / "mine")


@pytest.mark.parametrize("kind", ["relative", "open to others"])
def test_an_unsafe_directory_is_not_used(environment, tmp_path, kind):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    location = "cache" if kind == "relative" else str(shared)
    environment.setenv("JIM_JAX_CACHE_DIR", location)
    _jax_cache.start_jax_cache()
    assert jax.config.jax_compilation_cache_dir is None
