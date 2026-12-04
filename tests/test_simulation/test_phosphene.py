"""Tests for the V1 phosphene model (Dynaphos equations)."""

import numpy as np
import pytest

from brainnn.calibration import phosphene as ph


def test_retinotopic_map_round_trip():
    v1 = ph.V1Map()
    ecc = np.array([0.5, 2.0, 5.0, 20.0, 60.0])
    ang = np.array([-1.2, -0.3, 0.0, 0.7, 1.4])
    x, y = v1.to_cortex(ecc, ang)
    ecc2, ang2, valid = v1.to_visual_field(x, y)
    assert valid.all()
    assert np.allclose(ecc2, ecc) and np.allclose(ang2, ang)
    fx, fy = v1.to_cortex(0.0, 0.0)
    assert abs(fx) < 1e-9 and abs(fy) < 1e-9  # fovea at the origin


def test_points_outside_v1_are_flagged():
    v1 = ph.V1Map()
    _, _, valid = v1.to_visual_field(np.array([20.0, 20.0]), np.array([0.0, 40.0]))
    assert valid[0] and not valid[1]


def test_magnification_is_the_derivative_of_the_map_and_falls_with_eccentricity():
    v1 = ph.V1Map()
    ecc = np.array([0.5, 2.0, 10.0, 30.0])
    h = 1e-5
    numeric = (v1.to_cortex(ecc + h, 0.0)[0] - v1.to_cortex(ecc - h, 0.0)[0]) / (2 * h)
    assert np.allclose(v1.magnification(ecc), numeric, rtol=1e-6)
    assert (np.diff(v1.magnification(ecc)) < 0).all()


def test_phosphene_size_grows_with_current_and_eccentricity():
    # D = 2*sqrt(I/K): 675 uA activates a 2 mm diameter
    assert ph.activated_cortex_diameter_mm(675.0) == pytest.approx(2.0)
    assert ph.activated_cortex_diameter_mm(0.0) == 0.0
    sizes_i = ph.phosphene_diameter_deg(np.array([20.0, 60.0, 120.0]), 5.0)
    assert (np.diff(sizes_i) > 0).all()
    sizes_e = ph.phosphene_diameter_deg(60.0, np.array([1.0, 5.0, 20.0]))
    assert (np.diff(sizes_e) > 0).all()
    assert ph.phosphene_sigma_deg(60.0, 5.0) == pytest.approx(
        ph.phosphene_diameter_deg(60.0, 5.0) / 4)


def test_no_phosphene_at_or_below_the_rheobase():
    p = ph.DynaphosParams()
    peak, _ = ph.simulate_train(np.array([0.0, 10.0, p.rheobase_uA]))
    assert np.all(peak == 0)
    assert np.all(ph.brightness(peak, p.a_thr) == 0)


def test_brightness_has_a_threshold_then_rises_and_saturates():
    p = ph.DynaphosParams()
    amps = np.array([20.0, 30.0, 50.0, 70.0, 100.0, 128.0])
    peak, _ = ph.simulate_train(amps)
    b = ph.brightness(peak, p.a_thr)
    # "for stimulation amplitudes of 20 uA and lower, the simulator generated
    # no phosphenes" (van der Grinten et al. 2024, their figure on brightness)
    assert b[0] == 0
    assert b[1] == 0 and b[2] > 0
    assert (np.diff(b[2:]) > 0).all()
    assert 0.98 < b[-1] <= 1.0


def test_brightness_grows_with_frequency_and_pulse_width():
    p = ph.DynaphosParams()
    def bright(**kw):
        peak, _ = ph.simulate_train(np.array([60.0]), **kw)
        return float(peak[0])
    assert bright(frequency_hz=300) > bright(frequency_hz=100)
    assert bright(pulse_width_us=170) > bright(pulse_width_us=80)
    assert bright(train_duration_ms=166) > bright(train_duration_ms=40)


def test_threshold_amplitude_matches_the_simulated_train():
    p = ph.DynaphosParams()
    thr = ph.threshold_amplitude_uA(np.array([p.a_thr, 2 * p.a_thr, 0.0, 1.0]))
    assert thr[0] < thr[1]
    assert thr[2] == pytest.approx(p.rheobase_uA, abs=1e-6)
    assert np.isinf(thr[3])  # unreachable
    below, _ = ph.simulate_train(thr[:2] - 0.01)
    above, _ = ph.simulate_train(thr[:2] + 0.01)
    targets = np.array([p.a_thr, 2 * p.a_thr])
    assert (below < targets).all() and (above >= targets).all()
    # The model's median threshold sits inside the measured range of
    # Fernandez et al. 2021 (66.8 +/- 36.5 uA, range 7-128 uA).
    assert 7 < thr[0] < 128


def test_sampled_thresholds_are_reproducible_and_non_negative():
    a = ph.sample_activation_thresholds(500, np.random.default_rng(1))
    b = ph.sample_activation_thresholds(500, np.random.default_rng(1))
    assert np.array_equal(a, b) and (a >= 0).all()
    assert abs(np.median(a) - ph.DynaphosParams().a_thr) < 2e-8


def test_habituation_trace_dims_a_repeated_train():
    first, state = ph.simulate_train(np.array([80.0]))
    assert state.trace_uA[0] > 0
    for _ in range(20):  # let activation decay; the trace barely decays
        state = ph.step_activation(state, np.array([0.0]), 170, 300, 20)
    state.activation[:] = 0.0
    second, _ = ph.simulate_train(np.array([80.0]), state=state)
    assert second[0] < first[0]


def test_array_is_a_small_patch_of_one_hemifield():
    arr = ph.V1Array()
    assert arr.n_electrodes == 100 and arr.in_v1.all()
    # 10 x 10 at 0.4 mm = 3.6 mm on a side, as Fernandez et al. describe
    assert arr.x_mm.max() - arr.x_mm.min() == pytest.approx(3.6)
    assert arr.y_mm.max() - arr.y_mm.min() == pytest.approx(3.6)
    assert (arr.x_deg < 0).all()  # left hemifield
    assert np.median(arr.ecc_deg) == pytest.approx(5.0, abs=0.5)
    # the whole array covers only a few degrees
    assert np.ptp(arr.x_deg) < 5 and np.ptp(arr.y_deg) < 5
    # further along the eccentricity axis -> larger phosphenes for equal current
    sig = arr.sigma_deg(60.0).reshape(arr.grid_shape)
    assert (np.diff(sig, axis=1) > 0).all()
    assert (ph.V1Array(hemifield="right").x_deg > 0).all()


def test_a_grid_too_large_for_v1_reports_electrodes_outside_it():
    arr = ph.V1Array(grid_shape=(160, 4), center_ecc_deg=2.0)
    assert not arr.in_v1.all() and arr.in_v1.any()


def test_render_percept_is_achromatic_and_placed_correctly():
    extent = (-4.0, 4.0, -4.0, 4.0)
    img = ph.render_percept([-2.0, 2.0], [2.0, -2.0], [0.3, 0.3], [1.0, 0.5], extent, 81)
    assert img.ndim == 2  # one channel: no colour
    assert img.min() >= 0 and img.max() <= 1
    # (-2, +2) is upper left: row 20, col 20 on an 81-point grid over +/-4
    assert img[20, 20] == pytest.approx(1.0)
    assert img[60, 60] == pytest.approx(0.5)
    assert img[20, 60] < 1e-6
    assert ph.render_percept([0.0], [0.0], [0.3], [0.0], extent, 21).max() == 0


# --- cross-check against pulse2percept's implementation ---------------------

def _p2p():
    pytest.importorskip("pulse2percept")
    from pulse2percept.implants.cortex import NeuroPortArray
    from pulse2percept.models.cortex import DynaphosModel
    from pulse2percept.stimuli import BiphasicPulseTrain
    return NeuroPortArray, DynaphosModel, BiphasicPulseTrain


def test_matches_pulse2percept_location_and_size():
    NeuroPortArray, DynaphosModel, _ = _p2p()
    implant = NeuroPortArray()
    model = DynaphosModel(implant, implant_position=(15000, 0), verbose=False)
    v1 = ph.V1Map()
    for name in ["45", "1", "96"]:
        e = implant[name]
        px, py = model.visual_field_map.v1_to_dva(
            np.array([e.x + 15000.0]), np.array([e.y + 0.0]))
        ecc, ang, valid = v1.to_visual_field((e.x + 15000.0) / 1000, e.y / 1000)
        assert valid
        assert ecc == pytest.approx(float(np.hypot(px[0], py[0])), rel=1e-4)
        assert abs(ecc * np.sin(ang)) == pytest.approx(abs(float(py[0])), abs=1e-4)
    vm = model.visual_field_map
    assert (v1.k, v1.a, v1.b, v1.alpha) == (vm.k, vm.a, vm.b, vm.alpha1)


def test_matches_pulse2percept_brightness_time_course():
    NeuroPortArray, DynaphosModel, P2PTrain = _p2p()
    implant = NeuroPortArray()
    model = DynaphosModel(implant, implant_position=(15000, 0), xrange=(-1.12, -1.02),
                          yrange=(-0.1, 0.1), step=0.0025, verbose=False)
    model.build()
    p = ph.DynaphosParams()
    assert (p.rheobase_uA, p.sig_slope, p.a50, p.a_thr, p.kappa_trace) == (
        model.rheobase, model.sig_slope, model.a50, model.a_thr, model.kappa_trace)
    for amp in [30.0, 66.8, 100.0, 128.0]:
        stim = {"45": P2PTrain(300, amp, 0.17, interphase_dur=0.06, stim_dur=166)}
        percept = model.predict_percept(stim, t_percept=np.arange(0, 180, 20))
        theirs = percept.data.max(axis=(0, 1))  # peak of the blob at each time
        state = ph.ActivationState.zeros(1)
        ours = []
        for _ in range(8):
            state = ph.step_activation(state, np.array([amp]), 170, 300, 20, p)
            ours.append(float(ph.brightness(state.activation, p.a_thr, p)[0]))
        # pulse2percept reports step n at t = (n + 1) * dt
        assert np.allclose(theirs[1:], ours, atol=5e-3), (amp, theirs, ours)
