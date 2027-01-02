"""Tests for the outputs of the CLI: the corner plot, and the check of the frequency bins."""

import json
import logging
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.cli._config import PipelineConfig
from jimgw.cli._data import build_data
from jimgw.cli._jim import build_jim
from jimgw.cli._likelihood import build_likelihood
from jimgw.cli._output import (
    _exchange_positions,
    _injection_truths_in_prior_space,
    _save_corner,
    write_outputs,
)
from jimgw.cli._prior import build_prior
from jimgw.cli._waveform import build_waveform
from jimgw.core.single_event.data import Data
from jimgw.core.single_event.detector import GroundBased2G, get_H1, get_L1
from jimgw.core.single_event.helpers import (
    get_default_likelihood_transforms,
    get_default_periodic,
    get_default_sample_transforms,
)
from jimgw.core.single_event.mode_binning import ModeBinnedTransientLikelihoodFD
from jimgw.core.single_event.single_site import equivalent_positions, single_site
from jimgw.core.single_event.time_utils import (
    greenwich_mean_sidereal_time as compute_gmst,
)

GPS_TIME = 1126259462.4
INJECTED_T_C = 0.03
RA, DEC = 1.375, -1.21


def _raw_config(time_parameter, tmp_path):
    prior = {
        "M_c": {"type": "uniform", "min": 20.0, "max": 40.0},
        "q": {"type": "uniform", "min": 0.125, "max": 1.0},
        "s1_z": {"type": "uniform", "min": -0.99, "max": 0.99},
        "s2_z": {"type": "uniform", "min": -0.99, "max": 0.99},
        "iota": {"type": "sine"},
        "d_L": {"type": "power_law", "min": 1.0, "max": 2000.0, "alpha": 2.0},
        time_parameter: {"type": "uniform", "min": -0.1, "max": 0.1},
        "phase_c": {"type": "uniform", "min": 0.0, "max": 2 * np.pi},
        "psi": {"type": "uniform", "min": 0.0, "max": np.pi},
        "ra": {"type": "uniform", "min": 0.0, "max": 2 * np.pi},
        "dec": {"type": "cosine"},
    }
    return {
        "data": {
            "type": "injection",
            "detectors": ["H1", "L1"],
            "trigger_time": GPS_TIME,
            "duration": 4.0,
            "sampling_frequency": 2048.0,
            "noise_seed": 0,
            "injection_parameters": {
                "M_c": 28.3,
                "q": 0.85,
                "s1_z": 0.3,
                "s2_z": -0.2,
                "iota": 0.4,
                "d_L": 440.0,
                "t_c": INJECTED_T_C,
                "phase_c": 0.5,
                "psi": 0.1,
                "ra": RA,
                "dec": DEC,
            },
        },
        "waveform": {"approximant": "IMRPhenomD", "f_ref": 20.0},
        "prior": prior,
        "sampling": {"detector_frame_time": True},
        "likelihood": {"f_min": 20.0, "f_max": 1024.0},
        "sampler": {
            "type": "flowmc",
            "n_chains": 2,
            "n_local_steps": 2,
            "n_global_steps": 2,
            "n_training_loops": 1,
            "n_production_loops": 1,
            "n_epochs": 1,
            "global_thinning": 1,
        },
        "output": {"dir": str(tmp_path / "output")},
    }


def _truths(time_parameter, tmp_path):
    """The truth markers that the corner plot of a run without sampling would use."""
    cfg = PipelineConfig.model_validate(_raw_config(time_parameter, tmp_path))
    waveform = build_waveform(cfg.waveform)
    ifos = build_data(
        cfg.data,
        f_min=cfg.likelihood.f_min,
        f_max=cfg.likelihood.f_max,
        waveform=waveform,
    )
    prior = build_prior(cfg.prior)
    sample_transforms = get_default_sample_transforms(prior, ifos)
    likelihood_transforms = get_default_likelihood_transforms(
        prior,
        ifos,
        waveform,
        phase_marginalization=cfg.likelihood.phase_marginalization,
    )
    likelihood = build_likelihood(
        cfg.likelihood,
        ifos,
        waveform,
        prior=prior,
        likelihood_transforms=likelihood_transforms,
        data_cfg=cfg.data,
    )
    jim = build_jim(
        likelihood,
        prior,
        sample_transforms,
        likelihood_transforms,
        get_default_periodic(prior, sample_transforms),
        cfg,
        verbose=False,
    )
    truths = _injection_truths_in_prior_space(
        cfg.data.injection_parameters,
        jim.likelihood_transforms,
        waveform,
        ifos=list(jim.likelihood.detectors),
        jim=jim,
    )
    return truths, ifos


class TestInjectionTruths:
    """An injection is given by its geocentric ``t_c``; the prior may use either time."""

    @pytest.mark.slow
    def test_the_truth_follows_the_time_parameter_of_the_prior(self, tmp_path):
        truths_t_c, _ = _truths("t_c", tmp_path)
        truths_t_det, ifos = _truths("t_det", tmp_path)

        assert truths_t_c is not None and truths_t_det is not None
        assert "t_det" not in truths_t_c
        assert "t_c" not in truths_t_det
        np.testing.assert_allclose(truths_t_c["t_c"], INJECTED_T_C)
        # With the default time frame, the arrival time is that at the first detector.
        delay = ifos[0].delay_from_geocenter(RA, DEC, compute_gmst(GPS_TIME))
        np.testing.assert_allclose(truths_t_det["t_det"], INJECTED_T_C + float(delay))
        # Both are the same point, so the likelihood there is the same.
        np.testing.assert_allclose(
            truths_t_det["log_likelihood"],
            truths_t_c["log_likelihood"],
            rtol=0.0,
            atol=1e-6,
        )


class TestCornerParameters:
    @staticmethod
    def _samples():
        rng = np.random.default_rng(0)
        return {name: rng.normal(size=50) for name in ("M_c", "q", "t_det")}

    def test_a_missing_corner_parameter_is_reported(
        self, tmp_path, caplog, monkeypatch
    ):
        # The "jimgw" logger does not propagate to the root logger, where caplog listens.
        monkeypatch.setattr(logging.getLogger("jimgw"), "propagate", True)
        with caplog.at_level("WARNING"):
            _save_corner(tmp_path, self._samples(), ["M_c", "t_c"])
        assert (tmp_path / "corner.png").exists()
        message = " ".join(record.message for record in caplog.records)
        assert "['t_c']" in message
        assert "M_c, q, t_det" in message

    def test_nothing_is_reported_when_all_are_sampled(
        self, tmp_path, caplog, monkeypatch
    ):
        monkeypatch.setattr(logging.getLogger("jimgw"), "propagate", True)
        with caplog.at_level("WARNING"):
            _save_corner(tmp_path, self._samples(), ["M_c", "t_det"])
        assert "corner_parameters" not in " ".join(r.message for r in caplog.records)


@pytest.mark.parametrize("names", [None, ["M_c", "q", "t_det"]])
def test_the_corner_plot_is_written(tmp_path, names):
    _save_corner(tmp_path, TestCornerParameters._samples(), names)
    assert (tmp_path / "corner.png").exists()


class _Binned(ModeBinnedTransientLikelihoodFD):
    """A binned likelihood without data, with a known value on every frequency."""

    def __init__(
        self, fails=False, kernel_error=0.0, zero_below=-1.0, calibration=None
    ):
        self._fails, self._error, self._zero = fails, kernel_error, zero_below
        self._calibration = calibration
        self.detectors, self.phase_marginalization = [get_H1(), get_L1()], True

    def evaluate_every_frequency(self, params):
        if self._fails:
            raise RuntimeError("no memory")
        value = -params["doubled"]
        return jnp.where(params["doubled"] < 2 * self._zero, -jnp.inf, value)

    def evaluate_samples_every_frequency(self, samples):
        """Stand for the compiled kernel."""
        return np.asarray(self.evaluate_every_frequency(samples)) + self._error

    def evaluate_samples_with_calibration(self, samples):
        """Return a likelihood that the calibration errors change by a known function."""
        value = np.asarray(self.evaluate_every_frequency(samples))
        return value + self._calibration(np.asarray(samples["doubled"]) / 2)


class _Double:
    """A transform from the prior to the parameter of the likelihood."""

    def forward(self, point):
        return {"doubled": 2 * point["x"]}


def _write(tmp_path, error, likelihood, count=1000):
    """Return the outputs of a run with one parameter, whose binned values have the given errors."""
    x = (np.arange(count) + 0.5) / count
    error = error(x) if callable(error) else error
    jim = SimpleNamespace(
        likelihood=likelihood,
        likelihood_transforms=[_Double()],
        prior_parameter_names=("x",),
        get_samples=lambda n_samples: {"x": x, "log_likelihood": -2 * x + error},
        get_diagnostics=lambda: {"log_Z": jnp.asarray(1.5), "ess": 800.0},
    )
    output = SimpleNamespace(
        dir=tmp_path / "run", overwrite=False, n_samples=0, save_corner=False
    )
    cfg = SimpleNamespace(
        output=output,
        sampler=SimpleNamespace(type="lightning"),
        model_dump=lambda **options: {},
    )
    write_outputs(jim, cfg)
    text = (tmp_path / "run" / "diagnostics.json").read_text()

    def refuse(name):
        raise ValueError(f"{name} is not valid JSON")

    found = json.loads(text, parse_constant=refuse)
    return found, dict(np.load(tmp_path / "run" / "samples.npz"))


def test_samples_are_corrected_for_the_error_of_the_bins(tmp_path, caplog):
    """A known error turns a uniform density into exp(-x), with a known mean, evidence and efficiency."""
    found, samples = _write(tmp_path, lambda x: x, _Binned())
    decay = 1 - np.exp(-1)
    np.testing.assert_allclose(samples["x"].mean(), 1 - np.exp(-1) / decay, atol=1e-3)
    np.testing.assert_allclose(samples["log_likelihood"], -2 * samples["x"])
    np.testing.assert_allclose(found["binning_log_Z_change"], np.log(decay), atol=1e-5)
    np.testing.assert_allclose(found["log_Z"], 1.5 + np.log(decay), atol=1e-5)
    efficiency = 2 * decay**2 / (1 - np.exp(-2))
    np.testing.assert_allclose(found["binning_efficiency"], efficiency, atol=1e-5)
    np.testing.assert_allclose(found["ess"], 800 * efficiency, atol=1e-2)
    np.testing.assert_allclose(found["binning_largest_difference"], 1.0, atol=1e-3)
    np.testing.assert_allclose(found["binning_median_difference"], 0.5, atol=1e-3)
    assert "Do not use" not in caplog.text


def test_an_equal_error_keeps_every_sample(tmp_path):
    found, samples = _write(tmp_path, 0.3, _Binned(), count=10)
    np.testing.assert_allclose(found["binning_efficiency"], 1.0)
    np.testing.assert_allclose(found["log_Z"], 1.2)
    np.testing.assert_allclose(np.sort(samples["x"]), (np.arange(10) + 0.5) / 10)
    assert found["checked_samples"] == 10


@pytest.mark.parametrize(("slope", "warned"), [(4.0, False), (6.0, True)])
def test_a_low_efficiency_gives_a_warning(tmp_path, caplog, slope, warned):
    """The efficiency for an error of slope s is 2 tanh(s / 2) / s."""
    found, _ = _write(tmp_path, lambda x: slope * x, _Binned())
    expected = 2 * np.tanh(slope / 2) / slope
    np.testing.assert_allclose(found["binning_efficiency"], expected, atol=1e-4)
    assert ("not accurate enough" in caplog.text) == warned


def test_samples_without_likelihood_on_every_frequency_are_dropped(tmp_path, caplog):
    found, samples = _write(tmp_path, 0.0, _Binned(zero_below=0.25))
    assert samples["x"].min() > 0.25
    assert np.isfinite(samples["log_likelihood"]).all()
    np.testing.assert_allclose(found["binning_efficiency"], 0.75)
    np.testing.assert_allclose(found["log_Z"], 1.5 + np.log(0.75))
    assert found["checked_largest_difference"] == 0.0
    assert found["binning_largest_difference"] == 0.0
    assert "Do not use" not in caplog.text


@pytest.mark.parametrize("error", [np.nan, np.inf])
def test_values_that_are_not_numbers_are_not_used(tmp_path, caplog, error):
    found, samples = _write(tmp_path, 0.0, _Binned(kernel_error=error))
    assert "is not a number for some samples" in caplog.text
    assert "binning_efficiency" not in found and found["log_Z"] == 1.5
    np.testing.assert_allclose(samples["x"], (np.arange(1000) + 0.5) / 1000)


def test_the_correction_cannot_fail_a_run(tmp_path, caplog):
    found, samples = _write(tmp_path, 0.0, _Binned(fails=True))
    assert found["log_Z"] == 1.5 and len(samples["x"]) == 1000
    assert "Could not correct the error of the frequency bins: no memory" in caplog.text
    assert "Could not check the likelihood of the samples: no memory" in caplog.text


@pytest.mark.parametrize(("error", "warned"), [(0.49, False), (-0.51, True)])
def test_the_kernel_is_compared_with_the_portable_code(tmp_path, caplog, error, warned):
    found, _ = _write(tmp_path, 0.0, _Binned(kernel_error=error))
    assert found["checked_samples"] == 256
    np.testing.assert_allclose(found["checked_largest_difference"], abs(error))
    assert ("portable code" in caplog.text) == warned


@pytest.mark.parametrize(("slope", "warned"), [(1.0, False), (30.0, True)])
def test_calibration_errors_are_included_by_weights(tmp_path, caplog, slope, warned):
    """A change of slope s turns a uniform density into exp(s x), with a known mean and evidence."""
    likelihood = _Binned(calibration=lambda x: slope * x)
    found, samples = _write(tmp_path, 0.0, likelihood, count=20000)
    grown = np.expm1(slope) / slope
    mean = (1 + 1 / np.expm1(slope)) - 1 / slope
    np.testing.assert_allclose(samples["x"].mean(), mean, atol=4e-3)
    expected = (slope - 2) * samples["x"]
    np.testing.assert_allclose(samples["log_likelihood"], expected, atol=1e-12)
    np.testing.assert_allclose(found["log_Z"], 1.5 + np.log(grown), atol=1e-3)
    np.testing.assert_allclose(
        found["calibration_log_Z_change"], np.log(grown), atol=1e-3
    )
    efficiency = 2 * np.tanh(slope / 2) / slope
    np.testing.assert_allclose(found["calibration_efficiency"], efficiency, atol=1e-3)
    assert ("by weights" in caplog.text) == warned


def test_each_copy_of_a_sample_gets_its_own_value(tmp_path):
    """The weights for the bins leave copies, which are evaluated once for the calibration."""
    likelihood = _Binned(calibration=lambda x: x)
    found, samples = _write(tmp_path, lambda x: 3 * x, likelihood)
    assert len(np.unique(samples["x"])) < len(samples["x"])
    np.testing.assert_allclose(samples["log_likelihood"], -samples["x"])
    np.testing.assert_allclose(
        found["log_Z"], 1.5 + np.log(-np.expm1(-2) / 2), atol=1e-2
    )


@pytest.mark.parametrize("fails", [True, False])
def test_missing_calibration_errors_are_reported(tmp_path, caplog, fails):
    def change(x):
        if fails:
            raise RuntimeError("no memory")
        return np.full_like(x, np.nan)

    found, samples = _write(tmp_path, 0.0, _Binned(calibration=change))
    assert "The calibration errors are not included" in caplog.text
    assert "calibration_efficiency" not in found and len(samples["x"]) == 1000


def test_other_likelihoods_are_not_corrected(tmp_path):
    found, _ = _write(tmp_path, 9.0, SimpleNamespace())
    assert not [name for name in found if name.startswith(("binning", "checked"))]


class _OneSite(_Binned):
    """A likelihood for one detector that prefers the northern sky by a factor of three."""

    def __init__(self, fails=False):
        super().__init__(fails=fails)
        detector = get_H1()
        detector.set_data(
            Data.from_td(
                jnp.zeros(16), 1 / 16, start_time=GPS_TIME - 0.5, trigger_time=GPS_TIME
            )
        )
        self.detectors = [detector]

    def evaluate_samples_every_frequency(self, samples):
        if self._fails:
            raise RuntimeError("no memory")
        return np.where(np.asarray(samples["dec"]) > 0, np.log(3.0), 0.0)


def _exchange(likelihood, count=40000, **change):
    """Return samples that all start close to one sky position, after the exchange."""
    rng = np.random.default_rng(1)
    samples = {"ra": 1.0, "dec": 0.9, "psi": 0.4, "theta_jn": 1.1, "phi_jl": 1.0}
    samples = {k: v + 0.01 * rng.random(count) for k, v in samples.items()}
    samples |= {"t_c": np.zeros(count), "log_likelihood": np.full(count, np.log(3.0))}
    samples |= change
    jim = SimpleNamespace(
        likelihood=likelihood,
        likelihood_transforms=[],
        prior_parameter_names=tuple(k for k in samples if k != "log_likelihood"),
        prior=SimpleNamespace(log_prob=lambda p: jnp.log(jnp.cos(p["dec"]))),
    )
    found = {}
    return samples, _exchange_positions(jim, samples, found), found


def test_positions_of_one_site_get_their_shares():
    """Each of the eight positions has the share of its likelihood, whatever the sampler found."""
    likelihood = _OneSite()
    before, drawn, found = _exchange(likelihood)
    detector = likelihood.detectors[0]
    assert isinstance(detector, GroundBased2G)
    middle = {k: np.array([np.mean(v)]) for k, v in before.items()}
    site = single_site([detector])
    assert site is not None
    places = equivalent_positions(
        middle,
        *site,
        float(compute_gmst(GPS_TIME)),
        np.asarray(detector.vertex),
    )
    assert places is not None

    def direction(p):
        flat = np.cos(p["dec"])
        return np.stack(
            [flat * np.cos(p["ra"]), flat * np.sin(p["ra"]), np.sin(p["dec"])], -1
        )

    nearness = direction(drawn) @ np.concatenate([direction(p) for p in places]).T
    assert nearness.max(1).min() > np.cos(0.03)
    shares = np.bincount(nearness.argmax(1), minlength=8) / len(nearness)
    expected = np.array([3.0 if p["dec"][0] > 0 else 1.0 for p in places])
    assert len(set(expected)) == 2
    np.testing.assert_allclose(shares, expected / expected.sum(), atol=0.01)
    np.testing.assert_allclose(
        drawn["log_likelihood"], np.where(drawn["dec"] > 0, np.log(3.0), 0.0)
    )
    assert found == {"site_positions": 8, "site_moved": pytest.approx(1 - shares[0])}


@pytest.mark.parametrize(
    ("fails", "change", "text"),
    [
        (True, {}, "are not exchanged"),
        (False, {"ra": np.full(40000, -1.0)}, "counted from zero"),
    ],
)
def test_positions_stay_if_they_cannot_be_exchanged(caplog, fails, change, text):
    before, after, found = _exchange(_OneSite(fails), **change)
    assert after is before and not found and text in caplog.text
