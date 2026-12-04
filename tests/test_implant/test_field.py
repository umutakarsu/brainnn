"""Field math, activating function and steering (pure numpy)."""

import numpy as np
import pytest

from brainnn.implant import field as F

SIGMA = 0.3


def test_point_source_potential_units():
    """1 mA (1000 uA) at 1 mm in 0.3 S/m tissue is about 265 mV."""
    v = F.potential([(1.0, 0.0, 0.0)], [(0.0, 0.0, 0.0)], [1000.0], SIGMA)
    assert v[0] == pytest.approx(1000.0 / (4 * np.pi * SIGMA), rel=1e-9)
    assert v[0] == pytest.approx(265.26, rel=1e-3)


def test_potential_superposes_and_is_linear_in_current():
    pts = np.random.default_rng(0).uniform(-2, 2, (20, 3)) + 5.0
    contacts = [(0, 0, 0), (1, 0, 0)]
    both = F.potential(pts, contacts, [30.0, -70.0])
    assert np.allclose(both, F.potential(pts, contacts, [30.0, 0]) + F.potential(pts, contacts, [0, -70.0]))
    assert np.allclose(F.potential(pts, contacts, [60.0, -140.0]), 2 * both)


def test_gradient_and_activating_function_match_finite_differences():
    rng = np.random.default_rng(1)
    pts = rng.uniform(0.3, 1.5, (30, 3))
    axes = rng.normal(size=(30, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    contacts = [(0.0, 0.0, 0.0), (-0.5, 0.1, 0.0)]
    cur = np.array([120.0, -40.0])
    h = 1e-3
    v0 = F.potential(pts, contacts, cur)
    vp = F.potential(pts + h * axes, contacts, cur)
    vm = F.potential(pts - h * axes, contacts, cur)
    assert np.allclose(F.lead_field_gradient(pts, contacts, axes) @ cur, (vp - vm) / (2 * h), rtol=1e-4)
    assert np.allclose(F.lead_field_activating(pts, contacts, axes) @ cur, (vp - 2 * v0 + vm) / h**2,
                       rtol=1e-3, atol=1e-3)


def test_activating_function_sign_under_a_cathode():
    """A fibre passing a cathode is depolarised at the nearest point; a radial fibre is hyperpolarised."""
    point, cathode = [(0.0, 0.5, 0.0)], [(0.0, 0.0, 0.0)]
    transverse = F.lead_field_activating(point, cathode, [(1.0, 0.0, 0.0)])[0, 0] * -100.0
    radial = F.lead_field_activating(point, cathode, [(0.0, 1.0, 0.0)])[0, 0] * -100.0
    assert transverse > 0 > radial
    # magnitude: I / (4 pi sigma r^3) for the transverse fibre, twice that for the radial one
    assert transverse == pytest.approx(100.0 / (4 * np.pi * SIGMA * 0.5**3), rel=1e-9)
    assert radial == pytest.approx(-2 * transverse, rel=1e-9)
    # an anode reverses both
    assert F.lead_field_activating(point, cathode, [(1.0, 0.0, 0.0)])[0, 0] * 100.0 < 0


def test_activating_function_falls_off_as_r_cubed():
    a = F.lead_field_activating([(0, 0.5, 0), (0, 1.0, 0)], [(0, 0, 0)], [(1, 0, 0), (1, 0, 0)])[:, 0]
    assert a[0] / a[1] == pytest.approx(8.0)


def test_short_pulse_gain_scale():
    """PW d / (4 rho c): 200 us, 1 um, 150 Ohm cm, 1 uF/cm2 -> 3.33e-3 mm^2."""
    assert F.short_pulse_gain_mm2(0.2, 1.0, 150.0, 1.0) == pytest.approx(3.333e-3, rel=1e-3)
    assert F.short_pulse_gain_mm2(0.4) == pytest.approx(2 * F.short_pulse_gain_mm2(0.2))
    # 100 uA cathodic pulse, transverse fibre at 0.5 mm: about 0.7 mV, well below threshold
    dv = F.pulse_depolarisation([(0, 0.5, 0)], [(0, 0, 0)], [(1, 0, 0)], [-100.0])[0]
    assert dv == pytest.approx(0.707, rel=1e-2)


def _toy_populations():
    rng = np.random.default_rng(3)
    contacts = np.array([(-0.75, 0, 0), (-0.25, 0, 0), (0.25, 0, 0), (0.75, 0, 0)])
    target = np.column_stack([rng.uniform(-1, 0, 60), rng.uniform(0.1, 0.7, 60), rng.uniform(-0.3, 0.3, 60)])
    off = target + np.array([1.0, 0, 0])
    axes = np.tile([0.0, 1.0, 0.0], (60, 1))
    return (F.lead_field_activating(target, contacts, axes), F.lead_field_activating(off, contacts, axes))


def test_steering_weights_spare_the_off_target_population():
    a_t, a_o = _toy_populations()
    w = F.steering_weights(a_t, a_o)
    assert np.abs(w).sum() == pytest.approx(1.0)
    assert (a_t @ w).mean() > 0

    # w maximises mean target drive per unit of (off-target power + ridge penalty on current)
    cov = a_o.T @ a_o / len(a_o)
    cov = cov + 1e-3 * np.trace(cov) / 4 * np.eye(4)

    def ratio(weights):
        return (a_t @ weights).mean() / np.sqrt(weights @ cov @ weights)

    rng = np.random.default_rng(0)
    others = list(np.eye(4)) + list(-np.eye(4)) + list(rng.normal(size=(200, 4)))
    assert all(ratio(w) >= ratio(o) - 1e-9 for o in others)
    # and it spares the off-target population better than the nearest-contact monopolar
    off_rms = lambda weights: np.sqrt(np.mean((a_o @ weights) ** 2)) / (a_t @ weights).mean()  # noqa: E731
    assert off_rms(w) < off_rms(np.eye(4)[1])


def test_recruitment_and_selectivity():
    depol = np.array([0.001, 0.002, 0.004, -0.003])  # mV per uA
    assert F.recruitment(depol, 5000.0, 10.0) == pytest.approx(0.5)  # 0.002 and 0.004 reach 10 mV
    amp = F.amplitude_for_recruitment(depol, 0.5, 10.0)
    assert amp == pytest.approx(5000.0)
    assert F.recruitment(depol, amp, 10.0) >= 0.5
    assert F.amplitude_for_recruitment(-np.abs(depol), 0.5, 10.0) == np.inf
    s = F.selectivity(depol, np.array([0.0001, 0.003]), 10.0, 0.5)
    assert s["target"] == pytest.approx(0.5) and s["off_target"] == pytest.approx(0.5)


def test_pulse_energy_and_charge():
    assert F.pulse_energy_uj([1000.0], 0.2, 1.0) == pytest.approx(0.2)  # (1 mA)^2 * 1 kOhm * 200 us
    assert F.pulse_charge_nc([1000.0], 0.2) == pytest.approx(200.0)    # 1 mA * 200 us
    assert F.pulse_energy_uj([600.0, -400.0]) < F.pulse_energy_uj([1000.0])  # splitting current saves energy
    assert F.pulse_charge_nc([600.0, -400.0]) == pytest.approx(F.pulse_charge_nc([1000.0]))


def test_temporal_interference_envelope():
    pair_a = np.array([(-5.0, -3.0, 0.0), (-5.0, 3.0, 0.0)])
    pair_b = np.array([(5.0, -3.0, 0.0), (5.0, 3.0, 0.0)])
    x = np.linspace(-4, 4, 81)
    pts = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    env = F.ti_envelope(pts, pair_a, pair_b, 1000.0, 1000.0, (0, 1, 0))
    assert x[np.argmax(env)] == pytest.approx(0.0, abs=1e-9)  # equal currents: peak midway, not at a pair
    assert np.allclose(env, env[::-1])
    assert np.allclose(F.ti_envelope(pts, pair_a, pair_b, 1000.0, 0.0, (0, 1, 0)), 0.0)  # needs both carriers
    shifted = F.ti_envelope(pts, pair_a, pair_b, 1500.0, 500.0, (0, 1, 0))
    assert x[np.argmax(shifted)] > 0  # steering by current ratio moves the peak towards the weaker pair
