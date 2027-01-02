"""Tests of the integral over calibration errors for several orders of the orbital phase."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.special import logsumexp

from jimgw.core.single_event.mode_calibration import (
    CalibrationErrors,
    integrate_calibration,
)

NODES, PHASES, ORDERS = 5, 64, np.arange(1, 5)
TURNS = np.exp(1j * ORDERS[:, None] * 2 * np.pi * np.arange(PHASES) / PHASES)


def event(snr, width, seed=0, shift=0.0):
    """Return a signal of four orders in two detectors, its data with an error, and the priors."""
    rng = np.random.default_rng(seed)
    f = np.geomspace(20.0, 1000.0, 300)
    x = np.log(f / f[0]) / np.log(f[-1] / f[0])
    basis = CubicSpline(np.linspace(0, 1, NODES), np.eye(NODES))(x)
    detectors = []
    for _ in range(2):
        weight = np.exp(-(((x - 0.4) / 0.3) ** 2))
        sizes = np.array([0.1, 1.0, 0.3, 0.1])[:, None]
        strain = sizes * np.exp(
            1j * (ORDERS[:, None] * 9 * x + rng.uniform(0, 6, (4, 1)))
        )
        strain = strain * snr / np.sqrt(np.sum(np.abs(strain.sum(0)) ** 2 * weight) * 2)
        errors = width * (shift + rng.standard_normal((2, NODES)))
        noise = rng.standard_normal((2, len(f))) / np.sqrt(weight)
        observed = (
            strain.sum(0) * bilby_factor(basis, *errors) + noise[0] + 1j * noise[1]
        )
        prior = CalibrationErrors(basis, *np.full((2, NODES), width))
        detectors.append((strain, observed.conj() * weight, weight, prior))
    return [list(x) for x in zip(*detectors, strict=True)]


def bilby_factor(basis, size, phase):
    """Return the calibration factor for errors at the nodes, in the last axis."""
    a, p = size @ basis.T, phase @ basis.T
    return (1 + a) * (2 + 1j * p) / (2 - 1j * p)


def at_errors(strains, data, weights, factors):
    """Return the log likelihood for given calibration factors, averaged over the phase."""
    values = 0.0
    for strain, match, weight, factor in zip(
        strains, data, weights, factors, strict=True
    ):
        linear = (factor * match) @ strain.T @ TURNS
        pairs = (strain.conj()[:, None] * strain[None] * weight).reshape(16, -1)
        square = (np.abs(factor) ** 2 @ pairs.T).reshape(-1, 4, 4)
        power = np.einsum("nab,ak,bk->nk", square, TURNS.conj(), TURNS).real
        values = values + linear.real - power / 2
    return logsumexp(values, axis=1) - np.log(PHASES)


def by_draws(strains, data, weights, errors, count=50_000):
    """Average over errors drawn from a wide Student distribution around the best fit."""
    from scipy.optimize import minimize
    from scipy.stats import multivariate_t

    size = 4 * NODES
    widths = np.concatenate([np.concatenate(e[1:]) for e in errors])

    def log_posterior(u):
        u = np.atleast_2d(u)
        parts = (u * widths).reshape(len(u), 2, 2, NODES)
        factors = [
            bilby_factor(e.basis, parts[:, i, 0], parts[:, i, 1])
            for i, e in enumerate(errors)
        ]
        return at_errors(strains, data, weights, factors) - np.sum(u**2, axis=1) / 2

    def curvature(u, step=1e-2):
        """Return the matrix of second derivatives from finite differences."""
        moves = step * np.eye(size)
        corners = [
            log_posterior((u + a * moves[:, None] + b * moves).reshape(-1, size))
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1))
        ]
        mixed = corners[0] - corners[1] - corners[2] + corners[3]
        return -mixed.reshape(size, size) / (4 * step**2)

    fit = minimize(lambda u: -log_posterior(u)[0], np.zeros(size), method="BFGS")
    spread = np.linalg.inv(curvature(fit.x))
    proposal = multivariate_t(fit.x, (spread + spread.T) / 2, df=10, seed=1)
    logs = []
    for _ in range(count // 5000):
        u = proposal.rvs(5000)
        logs.append(log_posterior(u) - proposal.logpdf(u))
    logs = np.concatenate(logs) - size / 2 * np.log(2 * np.pi)
    scaled = np.exp(logs - logs.max())
    error = scaled.std() / scaled.mean() / np.sqrt(len(logs))
    return logsumexp(logs) - np.log(len(logs)), error


@pytest.mark.parametrize(
    ("snr", "width", "limit"),
    [(25.0, 0.05, 0.05), (80.0, 0.05, 0.15), (80.0, 0.1, 0.3)],
)
def test_matches_the_average_over_random_calibrations(snr, width, limit):
    """The calibration changes the three values by 0.03, 7 and 58."""
    inputs = event(snr, width)
    expected, error = by_draws(*inputs)
    assert error < 0.005
    assert abs(float(integrate_calibration(*inputs, TURNS)) - expected) < limit


def test_without_errors_it_is_the_average_over_the_phase():
    *inputs, errors = event(30.0, 0.0)
    ones = [np.ones((1, inputs[2][0].size))] * 2
    value = integrate_calibration(*inputs, errors, TURNS)
    assert np.isclose(value, at_errors(*inputs, ones)[0], rtol=1e-12, atol=0.0)


def test_poor_fits_have_a_finite_value():
    strains, data, weights, errors = event(200.0, 0.3)
    wrong = [-3 * strain for strain in strains]
    assert jnp.isfinite(
        jax.jit(integrate_calibration)(wrong, data, weights, errors, TURNS)
    )
