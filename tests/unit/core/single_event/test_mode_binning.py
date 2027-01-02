"""Tests of the mode-by-mode binned likelihood of IMRPhenomXPHM."""

import copy
import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from jimgw.core.single_event.detector import get_ET, get_H1, get_L1, get_V1
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.single_event.single_site import equivalent_positions, single_site
from jimgw.core.single_event.time_utils import greenwich_mean_sidereal_time
from jimgw.core.single_event.transform_utils import spin_angles_to_cartesian_spin
from jimgw.core.single_event.transforms import SpinAnglesToCartesianSpinTransform
from jimgw.core.single_event.waveform import RippleIMRPhenomD, RippleIMRPhenomXPHM

xphm = importlib.import_module("ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM")
if not hasattr(xphm, "_coprecessing_modes"):
    pytest.skip("ripple without separate XPHM modes", allow_module_level=True)

from jimgw.core.single_event import mode_binning_native
from jimgw.core.single_event.aligned.likelihood import calibration_curve
from jimgw.core.single_event.mode_binning import (
    _ORDERS,
    ModeBinnedTransientLikelihoodFD,
    _lift,
    _turn_to_zero_phase,
)

GPS, F_MIN = 1126259462.4, 20.0
F_MAX = {"H1": 500.0, "L1": 450.0, "V1": 300.0}
# The same phases in both averages: a loud signal needs many more for the integral itself.
PHASES = 16
TRUTH = {
    "M_c": 28.0,
    "eta": 0.235,
    "s1_x": 0.4,
    "s1_y": -0.2,
    "s1_z": 0.3,
    "s2_x": -0.1,
    "s2_y": 0.5,
    "s2_z": -0.2,
    "d_L": 500.0,
    "phase_c": 0.7,
    "t_c": 0.004,
    "iota": 1.1,
    "ra": 1.375,
    "dec": -0.8,
    "psi": 0.4,
}
SCALES = {
    "M_c": 0.1,
    "eta": 0.002,
    "d_L": 25.0,
    "phase_c": 0.3,
    "t_c": 2e-4,
    "iota": 0.05,
    "ra": 0.01,
    "dec": 0.01,
    "psi": 0.05,
}


REFERENCE = {**TRUTH, "M_c": 28.03, "iota": 1.08, "t_c": 0.0041, "s1_y": -0.15}


# Equal masses and equal aligned spins have no modes of odd order.
SYMMETRIC = {**TRUTH, "eta": 0.25, "s1_x": 0.0, "s1_y": 0.0, "s1_z": 0.3}
SYMMETRIC |= {"s2_x": 0.0, "s2_y": 0.0, "s2_z": 0.3}


# A binary for which IMRPhenomXPHM has no usable precession angles.
REFUSED = {"M_c": 17.48385098872788, "eta": 0.17497299446581446}
REFUSED |= {"s1_x": 0.06040637387592876, "s1_y": -0.060971215699233874}
REFUSED |= {"s1_z": -0.07046989952558672, "s2_x": 0.15231131565577988}
REFUSED |= {"s2_y": 0.6823636876645965, "s2_z": -0.32584551531075856}


class Compiled(xphm.IMRPhenomXPHM):
    """The same waveform, compiled: without that each evaluation takes many seconds."""

    __call__ = jax.jit(xphm.IMRPhenomXPHM.__call__, static_argnums=0)


def simulated(getters, signal=True):
    """Return detectors with noise, and with a precessing signal in it if wanted."""
    waveform, detectors = RippleIMRPhenomXPHM(f_ref=20.0), []
    # One instance, because each new one is compiled again.
    compiled = Compiled(20.0)
    for i, get in enumerate(getters):
        detector = get()
        detector.load_and_set_psd()
        detector.simulate_and_set_noise(
            duration=2.0,
            sampling_frequency=1024.0,
            trigger_time=GPS,
            post_trigger_duration=1.0,
            f_min=F_MIN,
            f_max=512.0,
            rng_key=jax.random.key(i),
        )
        if signal:
            # The start of the signal wraps around, for both likelihoods alike.
            detector.inject_signal(compiled, TRUTH, allow_wraparound=True)
        detectors.append(detector)
    return detectors, waveform


@pytest.fixture(scope="module")
def network():
    """Return three detectors with data, and the waveform."""
    return simulated((get_H1, get_L1, get_V1))


@pytest.fixture(scope="module")
def noise():
    """Return one detector with noise only, which needs no waveform, and the waveform."""
    return simulated((get_H1,), signal=False)


def near_the_truth(count, seed=0):
    """Return points around the true parameters, with random in-plane spins."""
    rng = np.random.default_rng(seed)
    points = {k: np.full(count, v) for k, v in TRUTH.items()}
    for name, scale in SCALES.items():
        points[name] = points[name] + scale * rng.standard_normal(count)
    for name in ("s1_x", "s1_y", "s2_x", "s2_y"):
        points[name] = points[name] + 0.1 * rng.uniform(-1, 1, count)
    return points


def turned(params, phase):
    """Turn both in-plane spins by minus the phase, which keeps the direction of the observer."""
    c, s = jnp.cos(phase), jnp.sin(phase)
    result = {**params, "phase_c": phase}
    for i in (1, 2):
        x, y = params[f"s{i}_x"], params[f"s{i}_y"]
        result |= {f"s{i}_x": c * x + s * y, f"s{i}_y": c * y - s * x}
    return result


@pytest.fixture(scope="module")
def pair(network):
    """Return the compiled unbinned and phase-averaged binned likelihoods of two detectors."""
    detectors, waveform = network
    bounds = {"f_min": F_MIN, "f_max": {name: F_MAX[name] for name in ("H1", "L1")}}
    exact = TransientLikelihoodFD(detectors[:2], waveform, **bounds)
    binned = ModeBinnedTransientLikelihoodFD(
        detectors[:2],
        waveform,
        reference_parameters=REFERENCE,
        phase_marginalization=True,
        n_phases=PHASES,
        **bounds,
    )
    assert binned.marginalized_parameter_names == ("phase_c",)
    return jax.jit(exact.evaluate), jax.jit(binned.evaluate)


def average(evaluate, at_phase):
    """Average a likelihood over the phase, for the parameters that ``at_phase`` returns."""
    phases = 2 * np.pi * np.arange(PHASES) / PHASES
    values = jnp.array([evaluate(at_phase(phase)) for phase in phases])
    return logsumexp(values) - jnp.log(PHASES)


def test_lifted_reference_keeps_the_arrival_time():
    """Where the waveform is zero, the reference still has the phase of its arrival time."""
    phase = np.exp(-2j * np.pi * np.arange(5) * 0.13)
    size = np.array([[3.0, 2.0, 1.0, 0.0, 0.0]])
    np.testing.assert_allclose(_lift(size * phase, 0.02, phase), (size + 0.06) * phase)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("count", "epsilon", "tolerance"), [(2, 1e-3, 1e-6), (3, 0.05, 0.02)]
)
def test_sampled_phase_matches_the_unbinned_likelihood(
    network, count, epsilon, tolerance
):
    """The value agrees with every frequency, and exactly if each frequency is an edge."""
    detectors, waveform = network
    detectors = detectors[:count]
    bounds = {"f_min": F_MIN, "f_max": {d.name: F_MAX[d.name] for d in detectors}}
    exact = TransientLikelihoodFD(detectors, waveform, **bounds)
    binned = ModeBinnedTransientLikelihoodFD(
        detectors,
        waveform,
        reference_parameters=REFERENCE,
        epsilon=epsilon,
        **bounds,
    )
    points = near_the_truth(8)
    # One point at a time keeps the memory low.
    expected = jax.lax.map(exact.evaluate, points)
    found = jax.lax.map(binned.evaluate, points)
    # The signal is loud enough for a wrong mode or detector to show.
    assert float(jnp.max(expected)) > 50
    np.testing.assert_allclose(found, expected, rtol=0.0, atol=tolerance)
    every = len(binned.frequencies) - 1
    assert binned.n_bins == every if count == 2 else binned.n_bins < 0.6 * every


def envelope(mean, width, f_max):
    """Return a prior of the calibration errors with a smooth mean."""
    x = np.linspace(0, 1, 10)
    means = {"mu_A": mean * np.cos(3 * x), "mu_phi": mean * np.sin(4 * x + 1)}
    widths = {name: np.full(10, width) for name in ("sigma_A", "sigma_phi")}
    return {"f": np.geomspace(F_MIN, f_max, 10), **means, **widths}


class Miscalibrated(Compiled):
    """The waveform times a calibration factor."""

    def __init__(self, calibration):
        super().__init__(20.0)
        self._calibration = calibration

    def __call__(self, frequency, params):
        factor = calibration_curve(np.asarray(frequency), self._calibration)[1]
        return {k: x * factor for k, x in super().__call__(frequency, params).items()}


@pytest.mark.slow
def test_mean_calibration_multiplies_the_waveform(network):
    """The binned and the unbinned values agree with a waveform that has the calibration in it."""
    detectors, waveform = network
    bounds = {"f_min": F_MIN, "f_max": F_MAX["H1"]}
    calibration = envelope(0.1, 0.0, F_MAX["H1"])
    found = ModeBinnedTransientLikelihoodFD(
        detectors[:1],
        waveform,
        reference_parameters=REFERENCE,
        calibration={"H1": calibration},
        **bounds,
    )
    exact = TransientLikelihoodFD(detectors[:1], Miscalibrated(calibration), **bounds)
    plain = TransientLikelihoodFD(detectors[:1], Compiled(20.0), **bounds)
    binned, each, averaged = (
        jax.jit(f)
        for f in (
            found.evaluate,
            found.evaluate_every_frequency,
            found.evaluate_with_calibration,
        )
    )
    for i in range(3):
        point = {k: x[i] for k, x in near_the_truth(3).items()}
        expected = exact.evaluate(point)
        assert abs(expected - plain.evaluate(point)) > 0.1
        every = each(point)
        np.testing.assert_allclose(every, expected, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(binned(point), expected, rtol=0.0, atol=0.02)
        # Without a width the average is the value at the mean.
        average = averaged(point)
        np.testing.assert_allclose(average, expected, rtol=0.0, atol=1e-6)


@pytest.mark.slow
def test_average_over_calibration_errors(network):
    """Small errors change the value by what random calibrations give."""
    detectors, waveform = network
    bounds = {"f_min": F_MIN, "f_max": {name: F_MAX[name] for name in ("H1", "L1")}}
    calibration = {name: envelope(0.05, 0.02, F_MAX[name]) for name in ("H1", "L1")}
    found = ModeBinnedTransientLikelihoodFD(
        detectors[:2],
        waveform,
        reference_parameters=REFERENCE,
        calibration=calibration,
        phase_marginalization=True,
        **bounds,
    )
    assert found.has_calibration_errors
    points = near_the_truth(4)
    values = found.evaluate_samples_with_calibration(points)
    # Copies of the same frequencies and modes, with a sum over random factors.
    rng, expected = np.random.default_rng(0), []
    frequencies = found.frequencies
    groups = np.zeros((4, len(_ORDERS)))
    groups[_ORDERS - 1, np.arange(len(_ORDERS))] = 1
    turns = np.exp(2j * np.pi * np.arange(1, 5)[:, None] * np.arange(256) / 256)
    for i in range(4):
        point = {k: x[i] for k, x in points.items()} | {"phase_c": 0.0}
        wave = jax.jit(found._mode_waveform)(
            frequencies, found._prepare_parameters(point)
        )
        logs = 0.0
        for j, detector in enumerate(detectors[:2]):
            sky = {"p": wave.plus, "c": wave.cross}
            params = found._in_earth_frame(found._prepare_parameters(point))
            response = found._earth_frame_responses(frequencies, sky, params)[j]
            strain = groups @ np.asarray(wave.modes * response)
            basis, _ = calibration_curve(
                np.asarray(frequencies), calibration[detector.name]
            )
            a, p = 0.02 * rng.standard_normal((2, 20000, 10)) @ np.asarray(basis).T
            factor = (1 + a) * (2 + 1j * p) / (2 - 1j * p)
            z = factor @ (strain * found._weighted_data(j)).T @ turns
            pairs = strain.conj()[:, None] * strain[None] * found._detector_weight(j)
            square = (np.abs(factor) ** 2 @ pairs.reshape(16, -1).T).reshape(-1, 4, 4)
            power = np.einsum("nab,ak,bk->nk", square, turns.conj(), turns).real
            logs = logs + z.real - power / 2
        average = logsumexp(logs, axis=1) - np.log(256)
        scale = np.exp(average - average.max())
        assert scale.std() / scale.mean() / np.sqrt(len(scale)) < 0.03
        expected.append(float(logsumexp(average) - np.log(len(average))))
    np.testing.assert_allclose(values, expected, rtol=0.0, atol=0.1)


@pytest.mark.parametrize("names", [(), ("L1",), ("H1", "L1")])
def test_calibration_needs_exactly_the_detectors(noise, names):
    detectors, waveform = noise
    with pytest.raises(ValueError, match="exactly the detectors"):
        ModeBinnedTransientLikelihoodFD(
            detectors,
            waveform,
            reference_parameters=REFERENCE,
            f_min=F_MIN,
            f_max=F_MAX["H1"],
            calibration={name: envelope(0.0, 0.01, F_MAX["H1"]) for name in names},
        )


# The first reference has the masses and spins of the best point of a search for GW150914. With it,
# the log likelihood was wrong by more than 1 while each mode used the given reference.
# In the second one, the spins along the orbital angular momentum cancel the effect of the unequal
# masses on the (2, 1) mode at about 130 Hz. That never gave a large error.
VANISHING = {
    "nearly equal masses": {
        "eta": 0.24996520244617734,
        "s1_x": -0.26187046870329234,
        "s1_y": -0.6357717731125918,
        "s1_z": -0.4290578876448558,
        "s2_x": -0.08491772121961853,
        "s2_y": 0.025374463381170206,
        "s2_z": 0.320488050757002,
    },
    "unequal spins": {"eta": 0.7 / 1.7**2, "s1_z": 0.31, "s2_z": -0.31},
}


@pytest.mark.slow
@pytest.mark.parametrize("case", VANISHING)
def test_a_vanishing_mode_of_the_reference(network, pair, case):
    """The binned value stays accurate if a mode of the given reference passes through zero."""
    detectors, waveform = network
    names = ("H1", "L1")
    binned = ModeBinnedTransientLikelihoodFD(
        detectors[:2],
        waveform,
        reference_parameters={**REFERENCE, **VANISHING[case]},
        phase_marginalization=True,
        n_phases=PHASES,
        f_min=F_MIN,
        f_max={name: F_MAX[name] for name in names},
    )
    exact, evaluate = pair[0], jax.jit(binned.evaluate)
    points, rng = near_the_truth(12, seed=5), np.random.default_rng(6)
    q = rng.uniform(0.6, 1.0, 12)
    points["eta"] = q / (1 + q) ** 2
    points = [{k: v[i] for k, v in points.items()} for i in range(12)]
    expected = [average(exact, lambda phase, p=p: turned(p, phase)) for p in points]
    found = [evaluate(p) for p in points]
    np.testing.assert_allclose(found, expected, rtol=0.0, atol=0.1)
    # The value without bins is that of the other class.
    every = jax.jit(binned.evaluate_every_frequency)
    found = [every(p) for p in points]
    np.testing.assert_allclose(found, expected, rtol=0.0, atol=1e-6)


@pytest.mark.slow
def test_averaged_phase_turns_the_spins(pair):
    """The average equals that over phase_c with turning spins, and not with fixed ones."""
    exact, binned = pair
    points = near_the_truth(3, seed=1)
    rows = [{k: v[i] for k, v in points.items()} for i in range(3)]
    found = [binned(p) for p in rows]
    expected = [average(exact, lambda phase, p=p: turned(p, phase)) for p in rows]
    fixed = [average(exact, lambda phase, p=p: {**p, "phase_c": phase}) for p in rows]
    np.testing.assert_allclose(found, expected, rtol=0.0, atol=0.02)
    assert np.abs(np.subtract(fixed, expected)).max() > 0.5


@pytest.mark.slow
def test_averaged_phase_with_spin_angles(pair):
    """With the usual spin angles the average over phase_c needs no condition on the prior."""
    exact, binned = pair
    angles = (1.2, 0.8, 1.0, 1.9, 2.1, 0.6, 0.5)
    names = ("iota", "s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z")
    q = 0.6
    convert = jax.jit(
        lambda phase: spin_angles_to_cartesian_spin(
            *angles, TRUTH["M_c"], q, 20.0, phase
        )
    )

    def at_phase(phase):
        converted = dict(zip(names, convert(phase), strict=True))
        return {**TRUTH, **converted, "eta": q / (1 + q) ** 2, "phase_c": phase}

    np.testing.assert_allclose(
        binned(at_phase(0.0)), average(exact, at_phase), rtol=0.0, atol=0.02
    )


@pytest.mark.slow
def test_waveform_cache_and_given_edges(network):
    """The cache gives the same value at another distance, and given edges are used."""
    detectors, waveform = network
    edges = np.geomspace(20.1, 500.0, 200)
    binned = ModeBinnedTransientLikelihoodFD(
        detectors[:1],
        waveform,
        reference_parameters=REFERENCE,
        f_min=F_MIN,
        f_max=500.0,
        bin_edges=edges,
    )
    grid = np.asarray(binned.freq_grid)
    assert grid[0] == 20.0 and grid[-1] == 500.0 and len(grid) <= 201
    assert np.abs(grid[:, None] - edges).min(axis=0).max() <= 0.25

    @jax.jit
    def both(far):
        cache = binned.generate_waveform(TRUTH)
        return binned.evaluate_from_waveform(far, cache), binned.evaluate(far)

    np.testing.assert_allclose(*both({**TRUTH, "d_L": 700.0}), rtol=1e-10)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"waveform": RippleIMRPhenomD(f_ref=20.0)}, "needs IMRPhenomXPHM"),
        ({"detectors": get_ET(earth_rotation=True)}, "earth_rotation switched on"),
        ({"detectors": get_ET(finite_arm_length=True)}, "finite_arm_length switched"),
        *(
            ({"reference_parameters": {**TRUTH, name: bad}}, f"finite, got {{'{name}'")
            for name in ("s1_x", "ra", "dec", "psi", "t_c")
            for bad in (np.nan, np.inf)
        ),
        # The parameter is finite, but the waveform at a distance of zero is not.
        pytest.param(
            {"reference_parameters": {**TRUTH, "d_L": 0.0}},
            "is not finite",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            {"reference_parameters": {**TRUTH, "M_c": 3000.0}, "f_max": 25.0},
            "is zero in the frequency range",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            {"reference_parameters": SYMMETRIC},
            r"modes \[\(2, 1\), \(3, 3\)\] are missing",
            marks=pytest.mark.slow,
        ),
        ({"bin_edges": [30.0]}, "at least two increasing"),
        ({"bin_edges": []}, "at least two increasing"),
        ({"bin_edges": [30.0, 2000.0]}, "must lie in the frequency range"),
        ({"bin_edges": [30.0, 40.0], "epsilon": 0.1}, "at most one"),
        ({"epsilon": 0.0}, "finite positive"),
        ({"n_phases": 8}, "at least 16"),
        ({"n_phases": 17.5}, "must be an integer"),
        (
            {"phase_marginalization": True, "fixed_parameters": {"phase_c": 0.0}},
            "phase_c fixed",
        ),
    ],
)
def test_inputs_that_are_refused(noise, change, message):
    """Each refused input names its cause."""
    detectors, waveform = noise
    arguments = {
        "detectors": detectors[:1],
        "waveform": waveform,
        "reference_parameters": REFERENCE,
        "f_min": F_MIN,
        "f_max": 500.0,
    } | change
    with pytest.raises((ValueError, TypeError), match=message):
        ModeBinnedTransientLikelihoodFD(**arguments)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("averaged", "fixed"),
    [
        # A function of its own parameter must be applied once.
        (False, {"ra": lambda p: p["ra"] + 0.1}),
        # A function can read a parameter that the waveform does not have.
        (True, {"dec": lambda p: p["other"], "psi": TRUTH["psi"]}),
    ],
    ids=["sampled", "averaged"],
)
def test_compiled_kernel_matches_the_portable_code(network, averaged, fixed):
    """Both versions agree for a batch, for a single point and with fixed parameters."""
    detectors, waveform = network
    reference = {**REFERENCE, "other": REFERENCE["dec"]}
    if "ra" in fixed:
        reference["ra"] -= 0.1
    portable, compiled = (
        ModeBinnedTransientLikelihoodFD(
            detectors,
            waveform,
            reference_parameters=reference,
            fixed_parameters=fixed,
            f_min=F_MIN,
            f_max=F_MAX,
            phase_marginalization=averaged,
            n_phases=PHASES,
            compiled=choice,
        )
        for choice in (False, True)
    )
    points = near_the_truth(11, seed=2)
    if averaged:
        points["other"] = points.pop("dec")
        del points["phase_c"], points["psi"]
    else:
        points["ra"] = points["ra"] - 0.1
    # No waveform at a distance of zero, so neither version has a finite value there.
    points["d_L"][5] = 0.0
    # No precession angles for this binary, so its likelihood is zero.
    for name, value in REFUSED.items():
        points[name][7] = value
    expected = np.asarray(jax.lax.map(portable.evaluate, points))
    found = np.asarray(jax.jit(jax.vmap(compiled.evaluate))(points))
    assert not np.isfinite(expected[5]) and not np.isfinite(found[5])
    assert expected[7] == -np.inf and found[7] == -np.inf
    good = ~np.isin(np.arange(11), [5, 7])
    assert expected[good].max() > 50
    np.testing.assert_allclose(found[good], expected[good], rtol=0.0, atol=1e-3)
    single = compiled.evaluate({k: v[3] for k, v in points.items()})
    # The points of a batch share the nodes of the interpolation, so this is not exact.
    np.testing.assert_allclose(single, found[3], rtol=0.0, atol=1e-4)
    # Both versions also agree on every frequency, and more closely than the values of the bins do.
    exact, without_bins = (
        x.evaluate_samples_every_frequency(points) for x in (portable, compiled)
    )
    assert exact[7] == -np.inf and without_bins[7] == -np.inf
    np.testing.assert_allclose(without_bins[good], exact[good], rtol=0.0, atol=3e-4)
    assert np.abs(found[good] - exact[good]).max() > 1e-3


def test_compiled_kernel_needs_a_known_platform_and_double_precision(
    noise, monkeypatch
):
    """The other platforms are refused before anything is built."""
    detectors, waveform = noise

    def build():
        ModeBinnedTransientLikelihoodFD(
            detectors, waveform, reference_parameters=REFERENCE, compiled=True
        )

    with jax.enable_x64(False), pytest.raises(ValueError, match="double precision"):
        build()
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    with pytest.raises(
        ValueError, match="the CPU or the GPU backend of JAX, not 'tpu'"
    ):
        build()


@pytest.mark.parametrize("bin_edges", [[30.0], [30.0, 2000.0]])
def test_refused_bin_edges_leave_the_detectors_as_they_were(bin_edges):
    """The data can still be changed after bin edges are refused."""
    detectors, waveform = simulated((get_H1,), signal=False)
    with pytest.raises(ValueError, match="'bin_edges' must"):
        ModeBinnedTransientLikelihoodFD(
            detectors,
            waveform,
            reference_parameters=REFERENCE,
            f_min=F_MIN,
            f_max=500.0,
            bin_edges=bin_edges,
        )
    assert not detectors[0].is_frozen


ANGLES = {"theta_jn": 1.1, "phi_jl": 1.0, "tilt_1": 1.0, "tilt_2": 0.8}
ANGLES |= {"phi_12": 2.0, "a_1": 0.7, "a_2": 0.4, "M_c": 28.0, "q": 0.6}


def test_an_averaged_reference_is_turned_to_zero_phase():
    """The spin angles give in-plane spins that depend on the phase, for the same signal."""
    turned = dict(
        SpinAnglesToCartesianSpinTransform(20.0).forward(ANGLES | {"phase_c": 0.7})
    )
    expected = SpinAnglesToCartesianSpinTransform(20.0, fixed_phase=True).forward(
        ANGLES
    )
    assert abs(turned["s1_x"] - expected["s1_x"]) > 0.1
    _turn_to_zero_phase(turned)
    assert turned["phase_c"] == 0.0
    for name in ("s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z", "iota"):
        np.testing.assert_allclose(turned[name], expected[name], rtol=0, atol=1e-12)


def test_a_missing_reference_parameter_is_refused(noise):
    detectors, waveform = noise
    reference = {k: v for k, v in REFERENCE.items() if k not in ("s1_x", "ra")}
    with pytest.raises(ValueError, match="'s1_x', 'ra'.* missing"):
        ModeBinnedTransientLikelihoodFD(
            detectors,
            waveform,
            reference_parameters=reference,
            phase_marginalization=True,
        )


@pytest.mark.parametrize(
    ("fixed", "name"),
    [
        ({"s1_x": 0.0}, "s1_x"),
        ({"s2_y": 0.0}, "s2_y"),
        ({"s1_x": 0.0, "s1_y": 0.2}, "s1_y"),
        ({"s1_x": 0.0, "s1_y": 0.0, "s2_x": 0.1}, "s2_x"),
        ({"s2_x": 0.0, "s2_y": lambda p: p["s1_y"]}, "s2_y"),
    ],
)
def test_the_average_refuses_a_fixed_in_plane_spin(noise, fixed, name):
    detectors, waveform = noise
    with pytest.raises(ValueError, match=f"{name} fixed"):
        ModeBinnedTransientLikelihoodFD(
            detectors,
            waveform,
            reference_parameters=REFERENCE,
            fixed_parameters=fixed,
            phase_marginalization=True,
        )


@pytest.mark.slow
def test_the_average_accepts_a_spin_fixed_to_the_axis():
    """The fixed components fill the reference, and the other spin still turns."""
    detectors, waveform = simulated((get_H1,), signal=False)
    reference = {k: v for k, v in REFERENCE.items() if k not in ("s1_x", "s1_y")}
    reference["phase_c"] = 0.7
    expected = dict(reference)
    _turn_to_zero_phase(expected)
    likelihood = ModeBinnedTransientLikelihoodFD(
        detectors,
        waveform,
        reference_parameters=reference,
        fixed_parameters={"s1_x": 0.0, "s1_y": 0.0},
        f_min=F_MIN,
        f_max=500.0,
        phase_marginalization=True,
    )
    assert expected["s2_x"] != reference["s2_x"]
    assert likelihood.reference_parameters == expected | {"s1_x": 0.0, "s1_y": 0.0}


@pytest.mark.parametrize(("backend", "compiler"), [("cpu", "c\\+\\+"), ("gpu", "nvcc")])
def test_compiled_kernel_needs_a_compiler(monkeypatch, backend, compiler):
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    monkeypatch.setattr(
        mode_binning_native.shutil, "which", lambda name: f"/usr/bin/{name}"
    )
    mode_binning_native.check_platform()
    monkeypatch.setattr(mode_binning_native.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match=f"compiler '{compiler}', which was not found"):
        mode_binning_native.check_platform()


def test_panels_of_the_cuda_kernel_interpolate_a_smooth_function():
    """The weights give a function at the check points and at the frequency of each mode."""
    f = np.sort(np.r_[20.0, 1024.0, np.random.default_rng(0).uniform(20, 1024, 50)])
    table = mode_binning_native._panels(f)
    panels = table[: 20 * 28].reshape(20, 28)
    modes = table[20 * 28 :].reshape(len(f), 4, 7)

    def smooth(g):
        return g ** (-5 / 3) + 0.1 / g

    nodes, checks = panels[:, 1:7], panels[:, 7:10]
    assert np.all((nodes > panels[:, :1]) & (checks[:, :1] >= 0.999 * panels[:, :1]))
    found = np.einsum("pcn,pn->pc", panels[:, 10:].reshape(20, 3, 6), smooth(nodes))
    np.testing.assert_allclose(found, smooth(checks), rtol=1e-6, atol=0.0)
    chosen = smooth(nodes)[modes[..., 0].astype(int)]
    found = np.sum(modes[..., 1:] * chosen, axis=-1)
    expected = smooth(2 * f[:, None] / np.arange(1, 5))
    np.testing.assert_allclose(found, expected, rtol=1e-6, atol=0.0)


def test_panels_of_the_cuda_kernel_with_frequencies_on_the_nodes():
    """A frequency on a node takes the value of this node, and its neighbours stay close to it."""
    nodes = mode_binning_native._panels(np.array([20.0, 1024.0]))[: 20 * 28]
    nodes = nodes.reshape(20, 28)[:, 1:7].ravel()
    nodes = nodes[(nodes > 21) & (nodes < 1023)]
    # The cube root of one of these neighbours is the node itself.
    steps = 1 + np.finfo(float).eps * np.arange(-4, 5)
    f = np.sort(np.r_[20.0, 1024.0, (nodes[:, None] * steps).ravel()])
    table = mode_binning_native._panels(f)
    assert np.isfinite(table).all()
    weights = table[20 * 28 :].reshape(len(f), 4, 7)[1:-1, 1, 1:]
    np.testing.assert_allclose(weights.max(axis=-1), 1, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(weights.sum(axis=-1), 1, rtol=1e-12, atol=0.0)


def test_programs_and_kernel_do_not_contain_the_time_or_the_data_of_the_event():
    """Two events differ only in the inputs of the JAX programs, so both use the same ones."""
    found = []
    for later, seed in ((0.0, 0), (1234567.25, 5)):
        detectors = []
        for i, get in enumerate((get_H1, get_L1)):
            detector = get()
            detector.load_and_set_psd()
            detector.simulate_and_set_noise(
                duration=2.0,
                sampling_frequency=1024.0,
                trigger_time=GPS + later,
                post_trigger_duration=1.0,
                f_min=F_MIN,
                f_max=512.0,
                rng_key=jax.random.key(seed + i),
            )
            detectors.append(detector)
        binned = ModeBinnedTransientLikelihoodFD(
            detectors,
            RippleIMRPhenomXPHM(f_ref=20.0),
            reference_parameters=REFERENCE,
            phase_marginalization=True,
        )
        point = {k: jnp.asarray(v) for k, v in TRUTH.items() if k != "phase_c"}
        programs = [
            jax.jit(function).lower(point).as_text()
            for function in (binned.evaluate, binned.evaluate_every_frequency)
        ]
        found.append((programs, binned._kernel_identity()))
    assert found[0] == found[1]


def test_time_of_the_event_is_an_input_of_the_program():
    """JAX writes small constants into its programs, which would then serve only one event."""
    programs = []
    for later in (0.0, 1234567.25):
        detectors, _ = simulated((get_H1, get_L1), signal=False)
        for detector in detectors:
            detector.data = copy.copy(detector.data)
            detector.data.trigger_time += later
            detector.data.start_time += later
        binned = ModeBinnedTransientLikelihoodFD.__new__(
            ModeBinnedTransientLikelihoodFD
        )
        binned._sources = tuple(detectors)
        binned._set_clock()
        point = {"ra": jnp.asarray(1.0), "t_c": jnp.asarray(0.01)}
        programs.append(jax.jit(binned._in_earth_frame).lower(point).as_text())
    assert programs[0] == programs[1]


def test_responses_in_the_frame_of_the_earth():
    """They are the responses of the detectors, also if one of them has an earlier start."""
    detectors, _ = simulated((get_H1, get_L1, get_V1), signal=False)
    detectors[1].data = copy.copy(detectors[1].data)
    detectors[1].data.start_time -= 0.5
    binned = ModeBinnedTransientLikelihoodFD.__new__(ModeBinnedTransientLikelihoodFD)
    binned._sources = tuple(detectors)
    binned._set_clock()
    f = jnp.linspace(F_MIN, 512.0, 40)
    sky = {"p": jnp.exp(1j * f / 50), "c": 0.4j * jnp.exp(1j * f / 70)}
    found = binned._earth_frame_responses(f, sky, binned._in_earth_frame(TRUTH))
    for detector, values in zip(detectors, found, strict=True):
        expected = detector.fd_response(f, sky, TRUTH)
        np.testing.assert_allclose(values, expected, rtol=1e-9, atol=0.0)


def test_kernel_identity_has_all_that_the_response_depends_on():
    """Other detectors, start times and settings give other code, and unknown classes none."""
    detectors, _ = simulated((get_H1, get_L1, get_V1), signal=False)

    def identity(detectors, averaged=True, f_ref=20.0):
        binned = ModeBinnedTransientLikelihoodFD.__new__(
            ModeBinnedTransientLikelihoodFD
        )
        binned._sources, binned._f_ref = tuple(detectors), f_ref
        binned.phase_marginalization = averaged
        binned._set_clock()
        return binned._kernel_identity()

    early = copy.copy(detectors[1])
    early.data = copy.copy(early.data)
    early.data.start_time -= 0.5
    turned = copy.copy(detectors[1])
    turned.xarm_azimuth = turned.xarm_azimuth + 0.1
    found = [
        identity(detectors[:2]),
        identity(detectors),
        identity(detectors[1::-1]),
        identity([detectors[0], early]),
        identity([detectors[0], turned]),
        identity(detectors[:2], averaged=False),
        identity(detectors[:2], f_ref=25.0),
    ]
    assert None not in found
    assert len(set(found)) == len(found)
    other = copy.copy(detectors[1])
    other.__class__ = type("Other", (type(other),), {"__module__": "elsewhere"})
    assert identity([detectors[0], other]) is None


def test_one_site_cannot_tell_eight_sky_positions_apart(network):
    """The turned and mirrored sources give the same likelihood, for a precessing binary."""
    detectors, waveform = network
    likelihood = ModeBinnedTransientLikelihoodFD(
        detectors[:1],
        waveform,
        reference_parameters=REFERENCE,
        f_min=F_MIN,
        f_max=500.0,
        phase_marginalization=True,
        n_phases=4096,
    )
    angles = {"theta_jn": 1.1, "phi_jl": 1.0, "tilt_1": 1.0, "tilt_2": 0.8}
    angles |= {"phi_12": 2.0, "a_1": 0.7, "a_2": 0.4, "q": 0.7, "M_c": 28.0}
    angles |= {"ra": 1.375, "dec": -0.8, "psi": 0.4, "t_c": 0.004, "d_L": 500.0}
    site = single_site(detectors[:1])
    assert site is not None
    found = equivalent_positions(
        {k: np.array([v]) for k, v in angles.items()},
        *site,
        float(greenwich_mean_sidereal_time(GPS)),
        np.asarray(detectors[0].vertex),
    )
    assert found is not None
    spins = SpinAnglesToCartesianSpinTransform(freq_ref=20.0)
    points = []
    for p in found:
        x = spins.forward(
            {k: jnp.asarray(v[0]) for k, v in p.items()} | {"phase_c": 0.0}
        )
        q = x.pop("q")
        points.append(x | {"eta": q / (1 + q) ** 2})
    stacked = {k: jnp.stack([jnp.asarray(p[k]) for p in points]) for k in points[0]}
    values = likelihood.evaluate_samples_every_frequency(stacked)
    assert np.ptp([p["iota"] for p in points]) > 0.1
    np.testing.assert_allclose(values, values[0], rtol=0, atol=1e-4)
