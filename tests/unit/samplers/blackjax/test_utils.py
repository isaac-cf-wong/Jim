"""Tests for shared BlackJAX checkpoint and compilation-cache helpers."""

import warnings

import jax
import jax.numpy as jnp
import pytest

from jimgw.samplers.blackjax.utils import remove_checkpoint_and_jax_cache
from jimgw.samplers.config import BlackJAXSMCConfig


@pytest.fixture(autouse=True)
def allow_cache(monkeypatch):
    """The other tests run without a cache."""
    monkeypatch.delenv("JIM_JAX_CACHE_DIR")
    yield
    jax.config.update("jax_compilation_cache_dir", None)


@pytest.mark.parametrize("choice", ["off", "chosen", "run/jax_cache"])
def test_a_checkpoint_keeps_the_choice_of_the_user(tmp_path, monkeypatch, choice):
    chosen = None if choice == "off" else str(tmp_path / choice)
    if chosen is None:
        monkeypatch.setenv("JIM_JAX_CACHE_DIR", "off")
    jax.config.update("jax_compilation_cache_dir", chosen)
    config = BlackJAXSMCConfig(checkpoint_dir=tmp_path / "run")
    config.configure_jax_cache()
    assert jax.config.jax_compilation_cache_dir == chosen
    assert not (tmp_path / "run" / "jax_cache").exists()
    if chosen is not None:
        (tmp_path / choice).mkdir(parents=True)
    remove_checkpoint_and_jax_cache(config, None)
    assert jax.config.jax_compilation_cache_dir == chosen
    assert chosen is None or (tmp_path / choice).is_dir()


def test_the_cache_of_a_checkpoint_is_private(tmp_path):
    config = BlackJAXSMCConfig(checkpoint_dir=tmp_path / "run")
    config.configure_jax_cache()
    assert (tmp_path / "run" / "jax_cache").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("fault", ["open", "link"])
def test_a_checkpoint_refuses_a_cache_that_others_can_change(tmp_path, fault):
    config = BlackJAXSMCConfig(checkpoint_dir=tmp_path)
    if fault == "open":
        (tmp_path / "jax_cache").mkdir()
        (tmp_path / "jax_cache").chmod(0o755)
    else:
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        (tmp_path / "jax_cache").symlink_to(tmp_path / "elsewhere")
    config.configure_jax_cache()
    assert jax.config.jax_compilation_cache_dir is None


def test_sequential_runs_use_their_own_compilation_caches(tmp_path):
    first = BlackJAXSMCConfig(checkpoint_dir=tmp_path / "first")
    second = BlackJAXSMCConfig(checkpoint_dir=tmp_path / "second")
    compiled = jax.jit(lambda x: jnp.sin(x) + 1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        first.configure_jax_cache()
        compiled(jnp.arange(7.0)).block_until_ready()
        first_cache = first.checkpoint_dir / "jax_cache"
        assert any(first_cache.iterdir())

        remove_checkpoint_and_jax_cache(first, None)
        assert not first_cache.exists()
        assert jax.config.jax_compilation_cache_dir is None
        # A program compiled now must not try to write into the removed directory.
        compiled(jnp.arange(9.0)).block_until_ready()

        second.configure_jax_cache()
        compiled(jnp.arange(11.0)).block_until_ready()
        second_cache = second.checkpoint_dir / "jax_cache"
        assert any(second_cache.iterdir())


def test_cleaning_up_one_run_preserves_another_runs_cache(tmp_path):
    first = BlackJAXSMCConfig(checkpoint_dir=tmp_path / "first")
    second = BlackJAXSMCConfig(checkpoint_dir=tmp_path / "second")
    compiled = jax.jit(lambda x: jnp.cos(x) + 1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        first.configure_jax_cache()
        compiled(jnp.arange(13.0)).block_until_ready()
        second.configure_jax_cache()
        compiled(jnp.arange(17.0)).block_until_ready()
        second_cache = second.checkpoint_dir / "jax_cache"
        assert any(second_cache.iterdir())

        remove_checkpoint_and_jax_cache(first, None)
        assert jax.config.jax_compilation_cache_dir == str(second_cache)
        compiled(jnp.arange(19.0)).block_until_ready()
        assert second_cache.exists()
