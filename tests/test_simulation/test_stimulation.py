"""Tests for biphasic pulse trains and the stimulation safety limits."""

import math

import numpy as np
import pytest

from brainnn.calibration import stimulation as stim
from brainnn.synesthesia.synesthesia_engine import PulseTrainEncoder, SpikeTrainEncoder


def test_default_train_is_the_fernandez_protocol():
    p = stim.BiphasicPulseTrain(amplitude_uA=128)
    assert (p.pulse_width_us, p.interphase_us, p.frequency_hz, p.train_duration_ms) == (
        170, 60, 300, 166)
    # The paper describes this train as 50 pulses and 128 uA as 21.76 nC/phase.
    assert p.n_pulses == 50
    assert p.charge_per_phase_nC == pytest.approx(21.76)
    # Their threshold range of 7-128 uA is quoted as 1.2-20.4 nC/phase for the
    # lowest value and matches 7 uA * 170 us.
    assert stim.BiphasicPulseTrain(7).charge_per_phase_nC == pytest.approx(1.19)


def test_waveform_is_charge_balanced_and_regular():
    p = stim.BiphasicPulseTrain(amplitude_uA=50, train_duration_ms=20)
    t, i = p.waveform(dt_us=10)
    assert i.min() == -50 and i.max() == 50
    assert abs(i.sum()) < 1e-9
    onsets = p.pulse_onsets_ms()
    assert len(onsets) == p.n_pulses == 6
    assert np.allclose(np.diff(onsets), 1000 / 300)
    assert np.array_equal(p.to_raster(), p.to_raster())  # deterministic
    assert p.to_raster().sum() == 6


def test_pulse_must_fit_in_period():
    with pytest.raises(ValueError):
        stim.BiphasicPulseTrain(amplitude_uA=10, pulse_width_us=2000, frequency_hz=300)
    with pytest.raises(ValueError):
        stim.BiphasicPulseTrain(amplitude_uA=-1)


def test_electrode_kind_must_match_area():
    with pytest.raises(ValueError):
        stim.ElectrodeSpec("big micro", "micro", 1e-2)
    with pytest.raises(ValueError):
        stim.ElectrodeSpec("tiny macro", "macro", 2e-5)
    with pytest.raises(ValueError):
        stim.ElectrodeSpec("macro without area", "macro")


def test_micro_unsafe_request_is_clipped():
    request = stim.BiphasicPulseTrain(amplitude_uA=500)
    safe, report = stim.enforce_safety(request, stim.UTAH_MICROELECTRODE)
    assert report.clipped and report.is_safe
    assert safe.amplitude_uA == pytest.approx(128)
    assert safe.charge_per_phase_nC == pytest.approx(21.76)
    assert safe.pulse_width_us == request.pulse_width_us
    # Still above Cogan's 4 nC/phase, which is reported, not hidden.
    assert report.advisories
    # No area for the Utah tip, so no charge density is invented.
    assert report.charge_density_uC_cm2 is None and report.shannon_k is None


def test_micro_unsafe_request_is_rejected():
    with pytest.raises(stim.UnsafeStimulationError):
        stim.enforce_safety(stim.BiphasicPulseTrain(500), stim.UTAH_MICROELECTRODE, mode="reject")


def test_micro_strict_limit_is_4_nC_per_phase():
    request = stim.BiphasicPulseTrain(amplitude_uA=66.8)  # mean threshold in Fernandez 2021
    safe, report = stim.enforce_safety(
        request, stim.UTAH_MICROELECTRODE, stim.MICRO_LIMITS_COGAN_4NC)
    assert report.clipped
    assert safe.charge_per_phase_nC == pytest.approx(4.0)
    assert safe.amplitude_uA == pytest.approx(4.0 / 0.170)


def test_micro_longer_phase_lowers_the_amplitude_ceiling():
    short = stim.max_safe_amplitude_uA(170, stim.UTAH_MICROELECTRODE)
    long = stim.max_safe_amplitude_uA(400, stim.UTAH_MICROELECTRODE)
    assert short == pytest.approx(128)
    assert long == pytest.approx(21.76 / 0.4)


def test_safe_request_passes_through_unchanged():
    request = stim.BiphasicPulseTrain(amplitude_uA=60)
    safe, report = stim.enforce_safety(request, stim.UTAH_MICROELECTRODE)
    assert safe is request and not report.clipped


def test_macro_charge_density_and_shannon():
    e = stim.SURFACE_DISK_2MM
    area = math.pi * 0.01
    assert e.geometric_area_cm2 == pytest.approx(area)
    # 2 mA, 200 us -> 0.4 uC/phase -> 12.7 uC/cm2
    ok = stim.check_safety(
        stim.BiphasicPulseTrain(2000, pulse_width_us=200, frequency_hz=50), e)
    assert ok.is_safe
    assert ok.charge_density_uC_cm2 == pytest.approx(0.4 / area)
    assert ok.shannon_k == pytest.approx(math.log10(0.4 / area) + math.log10(0.4))


def test_macro_unsafe_request_is_clipped_to_the_density_limit():
    e = stim.SURFACE_DISK_2MM
    request = stim.BiphasicPulseTrain(20_000, pulse_width_us=200, frequency_hz=50)
    assert not stim.check_safety(request, e).is_safe
    safe, report = stim.enforce_safety(request, e)
    assert report.clipped and report.is_safe
    # For this area 30 uC/cm2 binds before Shannon k = 1.85.
    assert report.charge_density_uC_cm2 == pytest.approx(30.0)
    assert report.shannon_k < 1.85
    with pytest.raises(stim.UnsafeStimulationError):
        stim.enforce_safety(request, e, mode="reject")


def test_macro_shannon_binds_for_a_large_contact():
    # 0.06 cm2 is the DBS-sized contact Cogan et al. use as their example.
    e = stim.ElectrodeSpec("0.06 cm2 contact", "macro", 0.06)
    limits = stim.SafetyLimits(shannon_k=1.5)
    amp = stim.max_safe_amplitude_uA(100, e, limits)
    report = stim.check_safety(stim.BiphasicPulseTrain(amp, pulse_width_us=100, frequency_hz=100),
                               e, limits)
    assert report.shannon_k == pytest.approx(1.5)
    over = stim.check_safety(
        stim.BiphasicPulseTrain(amp * 1.1, pulse_width_us=100, frequency_hz=100), e, limits)
    assert not over.is_safe


def test_shannon_is_not_applied_to_micro_contacts():
    e = stim.ElectrodeSpec("2000 um2 tip", "micro", 2e-5)
    report = stim.check_safety(stim.BiphasicPulseTrain(20), e)
    assert report.shannon_k is None
    assert report.charge_density_uC_cm2 == pytest.approx(3.4e-3 / 2e-5)  # 170 uC/cm2


def test_encoder_amplitudes_stay_between_threshold_and_ceiling():
    enc = PulseTrainEncoder()
    thr = np.array([30.0, 60.0, 200.0, np.inf])
    amp = enc.amplitudes(np.ones(4), thr)
    assert np.allclose(amp, [128, 128, 0, 0])  # threshold above ceiling -> not driven
    assert np.allclose(enc.amplitudes(np.zeros(4), thr), 0)
    half = enc.amplitudes(np.full(4, 0.5), thr)
    assert np.allclose(half[:2], [30 + 0.5 * 98, 60 + 0.5 * 68])
    # the ramp scales the range above threshold, never the threshold itself
    tenth = enc.amplitudes(np.ones(4), thr, range_fraction=0.1)
    assert np.allclose(tenth[:2], [30 + 9.8, 60 + 6.8])


def test_encoder_returns_explicit_safe_pulse_trains():
    enc = PulseTrainEncoder()
    trains = enc.encode(np.array([0.0, 0.5, 1.0]), thresholds_uA=40.0, duration_ms=20.0)
    assert [type(t) for t in trains] == [stim.BiphasicPulseTrain] * 3
    assert trains[0].amplitude_uA == 0
    assert trains[1].amplitude_uA < trains[2].amplitude_uA == pytest.approx(128)
    for t in trains:
        assert (t.pulse_width_us, t.frequency_hz, t.train_duration_ms) == (170, 300, 20)
        assert stim.check_safety(t, enc.electrode).is_safe


def test_legacy_spike_encoder_is_regular_and_deterministic():
    enc = SpikeTrainEncoder(max_rate_hz=300, min_rate_hz=5)
    values = np.array([0.0, 0.5, 1.0])
    a, b = enc.encode(values, duration_ms=20.0), enc.encode(values, duration_ms=20.0)
    assert a.shape == (3, 20) and a.dtype == np.int8
    assert np.array_equal(a, b)
    assert a[0].sum() == 1 and a[1].sum() == 4 and a[2].sum() == 6
    onsets = np.where(a[2])[0]
    assert set(np.diff(onsets)) <= {3, 4}  # 3.33 ms period on a 1 ms grid
