"""Compiled CPU and CUDA kernels of the mode-by-mode binned likelihood of IMRPhenomXPHM."""

import ctypes
import itertools
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float
from ripplegw.waveforms.cbc.IMRPhenomX import gpu_source, lane_source, slow_angles

from jimgw.core.single_event.native_cache import NativeCache, generated_code
from jimgw.typing import FloatScalar

# The registered functions need their libraries for the rest of the process.
_LIBRARIES: dict[str, ctypes.CDLL] = {}
_NUMBERS = itertools.count()
# Panels of the precession angles on a GPU, and the nodes and check points of each.
_PANELS, _NODES, _CHECKS = 20, 6, 3


def on_gpu() -> bool:
    """Return whether the kernel runs on a GPU."""
    return jax.default_backend() != "cpu"


def check_platform() -> None:
    """Refuse a platform that cannot run the kernel."""
    if jax.default_backend() not in ("cpu", "gpu"):
        raise ValueError(
            "The compiled kernel of ModeBinnedTransientLikelihoodFD needs the CPU or the GPU "
            f"backend of JAX, not '{jax.default_backend()}'."
        )
    if not jax.config.jax_enable_x64:
        raise ValueError(
            "The compiled kernel of ModeBinnedTransientLikelihoodFD needs double precision. "
            "Set the option jax_enable_x64."
        )
    compiler, kind = ("nvcc", "CUDA") if on_gpu() else ("c++", "C++")
    if shutil.which(compiler) is None:
        raise ValueError(
            f"The compiled kernel of ModeBinnedTransientLikelihoodFD needs the {kind} compiler "
            f"'{compiler}', which was not found."
        )


def build(
    strain: Callable,
    response: Callable,
    modes: Callable,
    binary: Callable,
    size: int,
    f_ref: float,
    identity: Optional[tuple[object, ...]] = None,
) -> str:
    """Generate and compile the kernel, and register it with JAX.

    Args:
        strain: Function of a vector of parameters, one frequency and the precession angles
            for ripple. It returns the real and the imaginary part of each mode in each
            detector. The CPU kernel uses it.
        response: The same for modes with the value 1. The CUDA kernel uses it with ``modes``.
        modes: Function of a vector of parameters and one frequency that returns the real and
            the imaginary part of each co-precessing mode.
        binary: Function of the vector of parameters that returns the masses, the spins, the
            reference phase and the inclination.
        size: Number of parameters.
        f_ref: Reference frequency in Hz.
        identity: All that the functions depend on besides the code of Jim and ripple. With it,
            the generated code is kept on disk. Without it, the code is always generated.

    Returns:
        str: Name of the registered function.
    """
    check_platform()
    gpu = on_gpu()

    def generate() -> str:
        if not gpu:
            return slow_angles.source(strain, binary, size, f_ref)
        # Two small steps run faster on a GPU than a large one.
        code = slow_angles.source(response, binary, size, f_ref)
        code += "\n" + lane_source.source(modes, size, "Modes")
        return gpu_source.source(code)

    if identity is None:
        code = generate()
    else:
        code = generated_code(("mode_binning", gpu, size, f_ref, *identity), generate)
    source = Path(__file__).with_name("mode_binning.cu" if gpu else "mode_binning.cc")
    with TemporaryDirectory() as folder:
        include = Path(folder).resolve()
        (include / "mode_binning_wave.inc").write_text(code)
        output = include / "mode_binning.so"
        if gpu:
            architecture = str(jax.devices()[0].compute_capability).replace(".", "")
            flags = ["nvcc", "-x", "cu", "-std=c++17", "-shared", "-Xcompiler=-fPIC"]
            # The headers of JAX give warnings.
            flags += ["-O3", "-w", f"-arch=sm_{architecture}"]
            flags += [f"-DMODE_BINNING_PANELS={_PANELS}"]
        else:
            flags = ["c++", "-std=c++17", "-shared", "-fPIC", "-O3", "-march=native"]
            flags += ["-fno-math-errno", "-fno-trapping-math"]
            flags += ["-fopenmp"] if sys.platform == "linux" else []
        flags += [f"-I{include}", f"-I{Path(lane_source.__file__).parent}"]
        # As a system folder, its headers give no warnings.
        flags += [
            f"-I{jax.ffi.include_dir()}" if gpu else f"-isystem{jax.ffi.include_dir()}"
        ]
        NativeCache().build(flags, source, include, output)
        library = ctypes.CDLL(os.fspath(output))
    name = f"mode_binning_{next(_NUMBERS)}"
    jax.ffi.register_ffi_target(
        name,
        jax.ffi.pycapsule(library.mode_binning_call),
        platform="CUDA" if gpu else "cpu",
    )
    _LIBRARIES[name] = library
    return name


def _parts(values: np.ndarray) -> np.ndarray:
    """Return the real and imaginary parts of the last axis next to each other."""
    parts = np.stack([values.real, values.imag], axis=-1)
    return np.ascontiguousarray(parts.reshape(*values.shape[:-1], -1), dtype=float)


def _panels(f: np.ndarray) -> np.ndarray:
    """Return the panels of the precession angles for the CUDA kernel, as one vector.

    The band is cut into panels of equal width in g^(1/3), where g = 2 f / m is the frequency of
    the mode m = 2 with the same orbital frequency. It has the lower end, the nodes, the check
    points and the weights of the nodes at the check points of each panel. Then follow, for each
    frequency and m, the panel and the weights of its nodes. The interpolated functions are
    multiplied by g, so the weights hold the ratio of the frequencies.
    """
    first = np.cbrt(f[0] / 2)
    width = (np.cbrt(2 * f[-1]) - first) / _PANELS
    turn = np.pi * (np.arange(_NODES) + 0.5) / _NODES
    signs = (-1.0) ** np.arange(_NODES) * np.sin(turn)
    middle = first + (np.arange(_PANELS) + 0.5) * width
    nodes = middle[:, None] + 0.5 * width * np.cos(turn)
    checks = middle[:, None] + 0.5 * width * (np.arange(_CHECKS) - 1)

    def weights(x: np.ndarray, at: np.ndarray) -> np.ndarray:
        distance = x[..., None] - at
        on_node = distance == 0
        found = signs / np.where(on_node, 1, distance)
        found = found * at**3 / (found.sum(axis=-1) * x**3)[..., None]
        # A frequency on a node takes the value of this node.
        return np.where(on_node.any(axis=-1, keepdims=True), on_node, found)

    low = (first + np.arange(_PANELS) * width) ** 3
    at_checks = weights(checks, nodes[:, None]).reshape(_PANELS, -1)
    panels = np.column_stack([low, nodes**3, checks**3, at_checks])
    x = np.cbrt(2 * f[:, None] / np.arange(1, 5)).ravel()
    panel = np.clip((x - first) / width, 0, _PANELS - 1).astype(int)
    modes = np.column_stack([panel, weights(x, nodes[panel])])
    return np.concatenate([panels.ravel(), modes.ravel()])


def tables(
    frequencies: Float[Array, " n_edges"],
    summaries: tuple[tuple[Complex[Array, "..."], ...], ...],
    turns: Complex[Array, "n_harmonics n_phases"],
) -> tuple[np.ndarray, ...]:
    """Put the edges, the reference, the sums of the bins and the phases in the order of the kernel."""
    inverse, sums = [], []
    for reference, linear, quadratic in summaries:
        inverse.append(1 / np.asarray(reference))
        for values in (linear, quadratic):
            # The kernel reads all sums of one mode or pair of modes together.
            values = np.swapaxes(np.asarray(values), 0, 1)
            sums.append(values.reshape(-1, values.shape[-1]))
    f = np.asarray(frequencies, dtype=float)
    found = (
        f,
        _parts(np.concatenate(inverse).T),
        _parts(np.concatenate(sums).T),
        _parts(np.asarray(turns).T),
    )
    return (*found, _panels(f)) if on_gpu() else found


def evaluate(
    name: str, point: Float[Array, " n_parameters"], *arrays: np.ndarray | Array
) -> FloatScalar:
    """Return the log likelihood of one point. ``vmap`` passes the whole batch in one call."""
    call = jax.ffi.ffi_call(
        name, jax.ShapeDtypeStruct((), jnp.float64), vmap_method="expand_dims"
    )
    return call(point, *arrays)
