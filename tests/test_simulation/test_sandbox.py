"""Tests for the SynapseFlow sandbox pipeline."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brainnn.calibration import stimulation as stim
from brainnn.calibration.calibration_logic import CalibrationEngine, CorticalZone
from brainnn.calibration.neuroplasticity import (
    CI_WORD_SCORES_CHANG_2010,
    CI_WORD_SCORES_SLADEN_2017,
    DAYS_PER_MONTH,
    FAST_LEARNING_CURVE,
    LEARNING_TAU_MONTHS_CHANG_2010,
    LEARNING_TAU_MONTHS_SLADEN_2017,
    LearningCurve,
    NeuroplasticityController,
    fit_saturating_curve,
    saturating_curve,
)
from brainnn.synesthesia.synesthesia_engine import SynesthesiaConfig, SynesthesiaEngine
from simulation.sandbox import (
    SimulationSandbox,
    band_of_electrode,
    generate_synthetic_impedance,
    rebin_levels,
)


def _audio(seconds=0.25, sr=44100, freq=440):
    t = np.arange(int(sr * seconds)) / sr
    return 0.8 * np.sin(2 * np.pi * freq * t)


@pytest.fixture(scope="module")
def sandbox():
    return SimulationSandbox()


@pytest.fixture(scope="module")
def result(sandbox):
    return sandbox.run(_audio(), onboarding_day=14)


# --- onboarding ramp and engine (unchanged behaviour) -----------------------

def test_schedule_respects_its_own_step_limit():
    schedule = NeuroplasticityController.default_schedule()
    values = [schedule[d] for d in sorted(schedule)]
    steps = np.diff(values)
    assert values[0] == 0.10 and values[-1] == 1.0
    assert (steps >= 0).all()
    assert steps.max() <= NeuroplasticityController.MAX_JUMP + 1e-9


def test_intensity_scales_band_output():
    """Regression: intensity was applied before normalisation and cancelled out."""
    def peak(intensity, method="audio_to_bands"):
        cfg = SynesthesiaConfig(fft_window=256, hop_size=128)
        cfg.intensity = intensity
        return getattr(SynesthesiaEngine(cfg), method)(_audio()).max()

    assert np.isclose(peak(1.0), 1.0)
    assert np.isclose(peak(0.1), 0.1)
    assert np.isclose(peak(0.1, "audio_to_rgb"), 0.1)  # old name still works


# --- pure helpers -----------------------------------------------------------

def test_rebin_levels_averages_hops_into_frames():
    levels = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
    out = rebin_levels(levels, hop_s=0.005, frame_ms=20.0)  # 4 hops per frame
    assert out.shape == (3, 3)
    assert np.allclose(out[:, 0], [1.5, 5.5, 8.5])


def test_band_of_electrode_splits_columns_into_strips():
    bands = band_of_electrode((2, 9)).reshape(2, 9)
    assert np.array_equal(bands[0], [0, 0, 0, 1, 1, 1, 2, 2, 2])
    assert np.array_equal(bands[0], bands[1])
    assert set(band_of_electrode((10, 10))) == {0, 1, 2}


def test_synthetic_impedance_follows_the_reported_distribution():
    imp = generate_synthetic_impedance(960, rng=np.random.default_rng(0))
    dead = imp > 1_500_000
    assert dead.sum() == 80  # 8 of 96
    assert np.mean(imp[~dead]) == pytest.approx(47_000, rel=0.02)


# --- array and calibration --------------------------------------------------

def test_every_electrode_is_in_v1(result):
    zones = {p.zone for p in result.calibration.active_electrodes}
    assert zones == {CorticalZone.VISUAL_V1}
    assert set(result.calibration.zone_map()) == {CorticalZone.VISUAL_V1}
    assert CalibrationEngine()._classify_zone(9, 9) is CorticalZone.VISUAL_V1
    assert result.array.in_v1.all()


def test_thresholds_are_per_electrode_and_in_a_plausible_range(result):
    thr = result.thresholds_uA
    working = np.isfinite(thr)
    assert 80 <= working.sum() < 100  # some electrodes fail calibration
    assert np.unique(np.round(thr[working], 3)).size > 10
    # at or above the model's rheobase; the bulk within Fernandez's 7-128 uA
    assert thr[working].min() >= 23.9 - 1e-6
    assert 30 < np.median(thr[working]) < 128
    profiles = result.calibration.electrode_profiles
    assert all(p.phosphene_threshold_uA == thr[p.electrode_id] for p in profiles)
    assert not hasattr(profiles[0], "charge_density_limit")


def test_calibration_is_cached_between_runs(sandbox, result):
    again = sandbox.run(_audio(), onboarding_day=3)
    assert again.calibration is result.calibration
    assert np.array_equal(again.thresholds_uA, result.thresholds_uA)


# --- stimulation ------------------------------------------------------------

def test_stimulation_is_explicit_pulse_trains_within_limits(result):
    T, E = result.amplitudes_uA.shape
    assert E == 100 and T == len(result.band_levels) == 12  # 40 STFT hops of 5.8 ms in 20 ms frames
    assert (result.pulse_width_us, result.frequency_hz, result.frame_ms) == (170, 300, 20)
    trains = result.pulse_trains(T // 2)
    assert len(trains) == E
    driven = [t for t in trains if t.amplitude_uA > 0]
    assert driven
    for t in driven:
        assert stim.check_safety(t, stim.UTAH_MICROELECTRODE).is_safe
    s = result.safety
    assert s["n_hard_violations"] == 0
    assert s["max_amplitude_uA"] <= s["ceiling_uA"] == pytest.approx(128)
    assert s["max_charge_per_phase_nC"] <= 21.76 + 1e-9
    # Any amplitude above the 23.9 uA rheobase at 170 us exceeds 4 nC/phase, so
    # every driven electrode is flagged against the Cogan advisory level.
    assert s["n_electrodes_above_advisory"] == int((result.amplitudes_uA > 0).any(axis=0).sum())


def test_driven_electrodes_are_at_or_above_their_own_threshold(result):
    amp, thr = result.amplitudes_uA, result.thresholds_uA
    on = amp > 0
    assert (amp[on] >= np.broadcast_to(thr, amp.shape)[on] - 1e-9).all()
    assert (amp[:, ~np.isfinite(thr)] == 0).all()


def test_strict_limits_leave_nothing_to_stimulate():
    """With a hard 4 nC/phase cap the ceiling (23.5 uA) is below the rheobase."""
    sb = SimulationSandbox(limits=stim.MICRO_LIMITS_COGAN_4NC)
    res = sb.run(_audio(), onboarding_day=14)
    assert res.safety["ceiling_uA"] == pytest.approx(4.0 / 0.170)
    assert res.amplitudes_uA.max() == 0
    assert res.percept_brightness.max() == 0
    assert res.safety["n_electrodes_threshold_above_ceiling"] == int(
        np.isfinite(res.thresholds_uA).sum())


def test_macro_contacts_are_refused_by_the_phosphene_sandbox():
    with pytest.raises(ValueError):
        SimulationSandbox(electrode=stim.SURFACE_DISK_2MM)


# --- percept ----------------------------------------------------------------

def test_a_tone_lights_up_only_its_band_of_the_array(sandbox, result):
    # 440 Hz is in the middle band (250-4000 Hz)
    peak = result.phosphene_brightness.max(axis=0)
    working = np.isfinite(result.thresholds_uA)
    mid = (result.electrode_band == 1) & working
    low = (result.electrode_band == 0) & working
    assert (peak[mid] > 0.5).all()
    assert peak[low].max() < peak[mid].min()
    bass = sandbox.run(_audio(freq=100), onboarding_day=14)
    peak_bass = bass.phosphene_brightness.max(axis=0)
    assert peak_bass[low].mean() > peak_bass[mid].mean()


def test_percept_is_achromatic_and_sits_in_the_arrays_patch_of_visual_field(result):
    img = result.render_percept(len(result.band_levels) - 1)
    assert img.ndim == 2 and 0 < img.max() <= 1
    assert result.phosphene_brightness.min() >= 0 and result.phosphene_brightness.max() <= 1
    x0, x1, _, _ = result.array.field_extent_deg()
    assert x1 < 0  # left hemifield only


def test_phosphenes_need_time_to_build_up_and_are_larger_further_out(result):
    assert result.percept_brightness[0] < result.percept_brightness[-1]
    last = result.amplitudes_uA[-1]
    on = last > 0
    sig, ecc = result.phosphene_sigma_deg[-1][on], result.array.ecc_deg[on]
    size_per_sqrt_current = sig / np.sqrt(last[on])
    assert np.corrcoef(size_per_sqrt_current, ecc)[0, 1] > 0.99


def test_percept_brightness_grows_with_onboarding_day(sandbox):
    """The ramp widens the current range in use, so phosphenes get brighter."""
    runs = [sandbox.run(_audio(), onboarding_day=d) for d in (1, 7, 14)]
    resp = [r.cortical_response.mean() for r in runs]  # old name, same array
    assert resp[0] < resp[1] < resp[2]
    assert [r.range_fraction for r in runs] == [0.1, pytest.approx(0.55, abs=0.1), 1.0]
    # thresholds do not move with the day: only the range above them does
    assert all(np.array_equal(r.thresholds_uA, runs[0].thresholds_uA) for r in runs)


def test_legacy_result_fields_still_work(result):
    assert result.rgb_frames is result.band_levels
    assert result.cortical_response is result.percept_brightness
    rasters = result.spike_trains
    assert len(rasters) == len(result.band_levels)
    assert rasters[0].shape == (3, 20)


# --- learning curve ---------------------------------------------------------

def test_learning_time_constants_are_the_fits_to_the_published_scores():
    start, plateau, tau = fit_saturating_curve(CI_WORD_SCORES_SLADEN_2017)
    assert tau == pytest.approx(LEARNING_TAU_MONTHS_SLADEN_2017, abs=0.01)
    t, y = np.array(CI_WORD_SCORES_SLADEN_2017).T
    assert np.abs(saturating_curve(t, start, plateau, tau) - y).max() < 2.0
    _, _, tau_fast = fit_saturating_curve(CI_WORD_SCORES_CHANG_2010)
    assert tau_fast == pytest.approx(LEARNING_TAU_MONTHS_CHANG_2010, abs=0.01)


def test_learning_curve_saturates_and_is_separate_from_amplitude(sandbox):
    curve = LearningCurve()
    days = np.array([0, 14, 90, 365, 3650])
    frac = curve.fraction_of_plateau(days)
    assert frac[0] == 0 and (np.diff(frac) > 0).all() and frac[-1] > 0.999
    assert curve.fraction_of_plateau(curve.tau_days) == pytest.approx(1 - np.exp(-1))
    assert curve.days_to_fraction(0.5) == pytest.approx(curve.tau_days * np.log(2))
    assert curve.tau_days == pytest.approx(3.35 * DAYS_PER_MONTH)
    assert FAST_LEARNING_CURVE.fraction_of_plateau(14) > curve.fraction_of_plateau(14)
    # Two weeks is a small part of the way on either time scale's slower end.
    assert curve.fraction_of_plateau(14) < 0.15

    # Training time changes the learning fraction and nothing about stimulation.
    a = sandbox.run(_audio(), onboarding_day=14, training_days=14)
    b = sandbox.run(_audio(), onboarding_day=14, training_days=180)
    assert b.learning_fraction > a.learning_fraction
    assert np.array_equal(a.amplitudes_uA, b.amplitudes_uA)
    assert np.array_equal(a.phosphene_brightness, b.phosphene_brightness)
