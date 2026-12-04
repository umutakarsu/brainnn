"""Band-power estimator, artifact channel and controllers on synthetic traces (pure numpy)."""

import numpy as np
import pytest

from brainnn.implant import control as K
from brainnn.implant.sensing import ArtifactChannel, CausalBandPower, lfp_proxy

FS = 1000.0


def _sine(freq, amp=1.0, seconds=3.0):
    t = np.arange(int(seconds * FS)) / FS
    return amp * np.sin(2 * np.pi * freq * t)


# ───────────────────────────── band power ─────────────────────────────

def test_band_power_of_in_band_sine_is_half_amplitude_squared():
    power = CausalBandPower(FS, (30.0, 80.0)).run(_sine(50.0, amp=2.0))
    assert power[-500:].mean() == pytest.approx(2.0, rel=0.05)


def test_band_power_rejects_out_of_band_and_dc():
    est = lambda x: CausalBandPower(FS, (30.0, 80.0), order=4).run(x)[-500:].mean()  # noqa: E731
    assert est(_sine(5.0)) < 0.01
    assert est(_sine(300.0)) < 0.01
    assert est(np.full(3000, 7.0)) < 1e-6


def test_band_power_is_causal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = x.copy()
    y[1200:] += 5.0 * rng.normal(size=800)
    a, b = CausalBandPower(FS, (30.0, 80.0)).run(x), CausalBandPower(FS, (30.0, 80.0)).run(y)
    assert np.array_equal(a[:1200], b[:1200])
    assert not np.allclose(a[1200:], b[1200:])


def test_band_power_tracks_a_step_in_amplitude_with_the_smoothing_lag():
    x = np.concatenate([_sine(50.0, 1.0, 2.0), _sine(50.0, 3.0, 2.0)])
    power = CausalBandPower(FS, (30.0, 80.0), smooth_tau_s=0.2).run(x)
    assert power[1900:2000].mean() == pytest.approx(0.5, rel=0.1)
    assert power[-100:].mean() == pytest.approx(4.5, rel=0.1)
    assert power[2050] < 0.5 * 4.5  # 50 ms after the step it has not caught up


def test_band_must_be_below_nyquist():
    with pytest.raises(ValueError):
        CausalBandPower(FS, (30.0, 600.0))


def test_lfp_proxy_sums_current_magnitudes():
    assert lfp_proxy(np.array([1.0, 3.0]), np.array([-2.0, -4.0])) == pytest.approx(5.0)


# ───────────────────────────── artifact ─────────────────────────────

def _run_channel(channel, lfp, pulse_every=8, amplitude=1000.0):
    return np.array([channel.update(v, amplitude if k % pulse_every == 0 else 0.0)
                     for k, v in enumerate(lfp)])


def test_artifact_swamps_band_power_without_blanking_and_is_removed_with_it():
    rng = np.random.default_rng(1)
    lfp = _sine(45.0, 0.1) + 0.02 * rng.normal(size=3000)
    clean = CausalBandPower(FS, (30.0, 80.0)).run(lfp)[-1000:].mean()
    raw = _run_channel(ArtifactChannel(0.01, tail_tau_samples=0.5, blanking=False), lfp)
    held = _run_channel(ArtifactChannel(0.01, tail_tau_samples=0.5, blanking=True, blank_samples=4), lfp)
    p_raw = CausalBandPower(FS, (30.0, 80.0)).run(raw)[-1000:].mean()
    p_held = CausalBandPower(FS, (30.0, 80.0)).run(held)[-1000:].mean()
    assert np.abs(raw).max() > 50 * np.abs(lfp).max()
    assert p_raw > 20 * clean
    assert np.abs(held).max() < 1.5 * np.abs(lfp).max()
    assert p_held == pytest.approx(clean, rel=0.5)


def test_artifact_channel_passes_signal_through_when_not_stimulating():
    lfp = np.random.default_rng(2).normal(size=200)
    out = _run_channel(ArtifactChannel(0.01), lfp, amplitude=0.0)
    assert np.array_equal(out, lfp)


# ───────────────────────────── controllers ─────────────────────────────

def test_onoff_controller():
    c = K.OnOffController(threshold=1.0, max_amplitude=5.0)
    assert [c.update(b) for b in (0.5, 1.5, 1.0, 2.0)] == [0.0, 5.0, 0.0, 5.0]


def test_dual_threshold_ramps_holds_and_respects_limits():
    c = K.DualThresholdController(lower=1.0, upper=2.0, max_amplitude=10.0, ramp_time_s=0.1, tick_s=0.01)
    up = [c.update(3.0) for _ in range(5)]
    assert up == pytest.approx([1, 2, 3, 4, 5])
    assert [c.update(1.5) for _ in range(3)] == pytest.approx([5, 5, 5])  # between thresholds: hold
    assert [c.update(0.5) for _ in range(2)] == pytest.approx([4, 3])
    assert max(c.update(3.0) for _ in range(50)) == pytest.approx(10.0)
    assert min(c.update(0.0) for _ in range(50)) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        K.DualThresholdController(2.0, 1.0, 1.0, 0.1, 0.01)


def test_dual_threshold_switches_less_than_onoff_on_a_noisy_biomarker():
    rng = np.random.default_rng(3)
    slow = 1.5 + np.sin(2 * np.pi * np.arange(3000) / 1000.0)  # crosses both thresholds
    trace = slow + 0.3 * rng.normal(size=3000)
    onoff = K.OnOffController(1.5, 1.0)
    dual = K.DualThresholdController(1.0, 2.0, 1.0, ramp_time_s=0.05, tick_s=0.01)
    s_onoff = K.count_switches(np.array([onoff.update(b) for b in trace]))
    s_dual = K.count_switches(np.array([dual.update(b) for b in trace]))
    assert s_dual < s_onoff / 5


def test_pi_controller_proportional_integral_and_clipping():
    c = K.PIController(setpoint=1.0, kp=2.0, ki=10.0, max_amplitude=5.0, tick_s=0.1)
    assert c.update(0.5) == 0.0                      # below setpoint: clipped at zero, no negative wind-up
    assert c.integral == 0.0
    assert c.update(1.5) == pytest.approx(2.0 * 0.5 + 10.0 * 0.05)
    assert c.update(1.5) == pytest.approx(2.0 * 0.5 + 10.0 * 0.10)
    assert c.update(100.0) == 5.0


def test_pi_anti_windup_recovers_promptly():
    c = K.PIController(setpoint=1.0, kp=1.0, ki=5.0, max_amplitude=2.0, tick_s=0.01)
    for _ in range(1000):  # ten seconds saturated
        assert c.update(10.0) == 2.0
    off_after = next(k for k in range(1000) if c.update(0.0) == 0.0)
    assert off_after < 5


def test_pi_log_error_is_symmetric_in_ratio():
    c = K.PIController(setpoint=1.0, kp=1.0, ki=0.0, max_amplitude=10.0, tick_s=0.01, log=True)
    assert c.update(10.0) == pytest.approx(1.0)
    assert c.update(100.0) == pytest.approx(2.0)
    assert c.update(0.1) == 0.0
    assert c.update(0.0) == 0.0  # zero power must not raise


def test_constant_and_replay_controllers_ignore_the_biomarker():
    assert K.ConstantController(3.0).update(1e9) == 3.0
    r = K.ReplayController([1.0, 2.0, 3.0], shift=2)
    assert [r.update(b) for b in (0, 99, -1, 5)] == [3.0, 1.0, 2.0, 3.0]


def test_yoked_replay_preserves_energy_duty_and_switches():
    rng = np.random.default_rng(4)
    trace = np.repeat(rng.random(40) > 0.6, 25).astype(float) * 2.0
    trace[0] = trace[-1] = 0.0
    r = K.ReplayController(trace, shift=333)
    replayed = np.array([r.update(0.0) for _ in range(len(trace))])
    assert np.sum(replayed**2) == pytest.approx(np.sum(trace**2))
    assert np.mean(replayed > 0) == pytest.approx(np.mean(trace > 0))
    assert abs(K.count_switches(replayed) - K.count_switches(trace)) <= 2
    assert not np.array_equal(replayed, trace)


def test_energy_matched_amplitude_is_rms():
    trace = np.array([0.0, 0.0, 4.0, 4.0])
    rms = K.energy_matched_amplitude(trace)
    assert rms == pytest.approx(np.sqrt(8.0))
    assert len(trace) * rms**2 == pytest.approx(np.sum(trace**2))


def test_count_switches():
    assert K.count_switches(np.array([0, 0, 1, 2, 0, 0, 3])) == 3
    assert K.count_switches(np.zeros(5)) == 0
