"""The integral over calibration errors for a waveform with several orders of the orbital phase."""

from collections.abc import Sequence
from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp
from jaxtyping import Array, Complex, Float

from jimgw.core.single_event.aligned.likelihood import factor_excess
from jimgw.typing import FloatScalar


class CalibrationErrors(NamedTuple):
    """The Gaussian prior of the calibration errors of one detector, around their mean.

    Attributes:
        basis: Spline through one at each node and zero at the others, for each frequency.
        amplitude: Standard deviation of the relative amplitude error at each node.
        phase: Standard deviation of the phase error at each node in radians.
    """

    basis: Float[Array, "n_freq n_nodes"]
    amplitude: Float[Array, " n_nodes"]
    phase: Float[Array, " n_nodes"]


def integrate_calibration(
    strains: Sequence[Complex[Array, "n_orders n_freq"]],
    data: Sequence[Complex[Array, " n_freq"]],
    weights: Sequence[Float[Array, " n_freq"]],
    errors: Sequence[CalibrationErrors],
    turns: Complex[Array, "n_orders n_phases"],
) -> FloatScalar:
    """Average the likelihood over the orbital phase and the calibration errors.

    The calibration multiplies the strain of the signal by ``(1 + a) (2 + ip) / (2 - ip)``, with
    splines ``a`` and ``p`` for the errors of amplitude and phase. For the linear factor
    ``1 + a + ip`` the log likelihood at a fixed orbital phase is a parabola in the errors, so that
    integral is exact and always exists. The result is then corrected for the full factor at the
    best errors, as for aligned spins.

    Args:
        strains: The signal in each detector, split by the order in the orbital phase.
        data: Complex conjugate of the data times the weight, for each detector.
        weights: Four times the frequency step over the noise, for each detector.
        errors: The prior of the calibration errors of each detector.
        turns: Factor of each order at each orbital phase.

    Returns:
        FloatScalar: The log likelihood relative to noise.
    """
    pairs = turns.conj()[:, None] * turns[None]

    def filters(strain: Array, match: Array, weight: Array) -> tuple[Array, Array]:
        """Return the matched filter and the power at each orbital phase."""
        linear = strain @ match
        square = (strain.conj() * weight) @ strain.T
        return linear @ turns, jnp.einsum("abk,ab->k", pairs, square).real

    total, best = jnp.zeros(turns.shape[1]), []
    for strain, match, weight, (basis, *widths) in zip(
        strains, data, weights, errors, strict=True
    ):
        center, power = filters(strain, match, weight)
        total += center.real - power / 2
        slope = turns.T @ ((strain * match) @ basis)
        products = strain.conj()[:, None] * strain[None] * weight
        pull = jnp.einsum("abk,abn->kn", pairs, products @ basis).real
        gram = jnp.einsum("abf,fm,fn->abmn", products, basis, basis, optimize=True)
        gram = jnp.einsum("abk,abmn->kmn", pairs, gram).real
        for width, side in zip(widths, (slope.real - pull, -slope.imag), strict=True):
            curvature = jnp.eye(len(width)) + width[:, None] * gram * width
            root = jnp.linalg.cholesky(curvature)
            half = solve_triangular(root, (width * side)[..., None], lower=True)
            total += jnp.sum(half[..., 0] ** 2, axis=1) / 2
            total -= jnp.sum(jnp.log(jnp.diagonal(root, axis1=1, axis2=2)), axis=1)
            solved = solve_triangular(root.mT, half, lower=False)
            best.append(width * solved[..., 0])
    place = jnp.argmax(total)
    linear = full = jnp.zeros(len(total))
    for i, (strain, match, weight, error) in enumerate(
        zip(strains, data, weights, errors, strict=True)
    ):
        size, phase = (error.basis @ x[place] for x in best[2 * i : 2 * i + 2])
        factor = 1 + size + 1j * phase
        for excess in (0.0, factor_excess(size, phase)):
            center, power = filters(strain * (factor + excess), match, weight)
            if isinstance(excess, float):
                linear += center.real - power / 2
            else:
                full += center.real - power / 2
    value = logsumexp(total) + logsumexp(full) - logsumexp(linear)
    return value - jnp.log(turns.shape[1])
