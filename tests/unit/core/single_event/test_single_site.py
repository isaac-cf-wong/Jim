"""Tests of the sky positions that detectors at one site cannot tell apart."""

import numpy as np
import pytest

from jimgw.core.constants import C_SI
from jimgw.core.single_event.detector import get_ET, get_ET_2L, get_H1, get_L1
from jimgw.core.single_event.single_site import equivalent_positions, single_site

GMST = 1.3
NAMES = ("ra", "dec", "psi", "theta_jn", "phi_jl")


def sources(time="t_c", count=20):
    """Return random sources over the whole sky."""
    rng = np.random.default_rng(3)
    ra, psi, theta, phi, when = rng.random((5, count))
    return {
        "ra": 2 * np.pi * ra,
        "dec": np.arcsin(rng.uniform(-1, 1, count)),
        "psi": np.pi * psi,
        "theta_jn": np.pi * theta,
        "phi_jl": 2 * np.pi * phi,
        time: 0.01 * when,
        "M_c": np.arange(count) + 20.0,
    }


def positions(detectors, samples):
    site = single_site(detectors)
    assert site is not None
    return equivalent_positions(samples, *site, GMST, np.asarray(detectors[0].vertex))


@pytest.mark.parametrize("network", [get_ET, lambda: [get_H1()]])
def test_the_response_is_the_same(network):
    """The mirrored binary has the opposite cross polarization, and so has its response."""
    detectors, samples = network(), sources()
    # The detectors of the triangle lie in planes that differ by the curvature of the Earth.
    tolerance = 2e-3 if len(detectors) > 1 else 1e-6
    found = positions(detectors, samples)
    assert len(found) == 8
    for detector in detectors:
        sky = [
            detector.antenna_pattern(p["ra"], p["dec"], p["psi"], GMST) for p in found
        ]
        for i, response in enumerate(sky):
            sign = -1 if i >= 4 else 1
            np.testing.assert_allclose(response["p"], sky[0]["p"], atol=tolerance)
            np.testing.assert_allclose(
                response["c"], sign * np.asarray(sky[0]["c"]), atol=tolerance
            )


@pytest.mark.parametrize("time", ["t_c", "t_det"])
def test_the_signal_arrives_at_the_centre_at_the_same_time(time):
    detectors = get_ET()
    site = single_site(detectors)
    assert site is not None
    first = detectors[0]
    arrivals = []
    for p in positions(detectors, sources(time)):
        geocentre = p[time]
        if time == "t_det":
            geocentre = geocentre - first.delay_from_geocenter(p["ra"], p["dec"], GMST)
        omega = first._source_direction(p["ra"], p["dec"], GMST)
        arrivals.append(geocentre + first._project_delay(omega, site[0], C_SI))
    np.testing.assert_allclose(arrivals, np.array(arrivals[:1] * 8), atol=1e-12)


def test_every_position_gives_the_same_set():
    """The choice by weight keeps the posterior only if the operations form a group."""
    detectors = [get_H1()]

    def vectors(p):
        angles = [f(k * p[n]) for n, k in (("ra", 1), ("psi", 2)) for f in (np.cos, np.sin)]  # fmt: skip
        turn = [np.cos(p["phi_jl"]), np.sin(p["phi_jl"])]
        return np.stack([*angles, np.sin(p["dec"]), p["theta_jn"], *turn, 1e3 * p["t_c"]], -1)  # fmt: skip

    first = positions(detectors, sources())
    expected = np.stack([vectors(p) for p in first])
    for p in first:
        again = np.stack([vectors(q) for q in positions(detectors, p)])
        distance = np.abs(again[:, None] - expected).max(-1)
        assert distance.min(1).max() < 1e-6
        # Each position is found once.
        assert all(len(set(column)) == 8 for column in distance.argmin(1).T)


def test_the_samples_come_first_and_unchanged():
    samples = sources()
    found = positions(get_ET(), samples)
    for name, values in samples.items():
        np.testing.assert_array_equal(found[0][name], values)
        if name not in (*NAMES, "t_c"):
            assert all((p[name] == values).all() for p in found)


@pytest.mark.parametrize("network", [get_ET_2L, lambda: [get_H1(), get_L1()]])
def test_two_sites_are_told_apart(network):
    assert single_site(network()) is None


@pytest.mark.parametrize(
    "change", [{"psi": None}, {"t_c": None}, {"ra": np.full(20, -0.1)}]
)
def test_other_parameters_are_refused(change):
    samples = {k: v for k, v in (sources() | change).items() if v is not None}
    assert positions(get_ET(), samples) is None
