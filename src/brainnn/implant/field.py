"""Electrode field model and its coupling to neurons (pure numpy, no Brian2).

Units throughout: current in uA, distance in mm, conductivity in S/m, potential
in mV.  With these units ``V = I / (4 pi sigma r)`` comes out in mV directly.

Physics
-------
* Point current sources in an infinite homogeneous isotropic medium,
  quasi-static.  At DBS frequencies tissue is quasi-static, so there is no
  propagation delay between contacts and "phased array" focusing is not
  possible; the only spatial degree of freedom is the amplitude (and sign) on
  each contact, i.e. current steering.
* Coupling to a neuron uses the activating function (Rattay 1986): the term
  that drives a passive cable is the second spatial derivative of the
  extracellular potential along the fibre.  For a pulse much shorter than the
  membrane time constant the cable equation reduces to

      dV = PW * d / (4 * rho_i * c_m) * d2Ve/ds2

  which does not depend on membrane resistance.  ``dV`` is the depolarisation of
  the spike-initiating segment at the end of the pulse.
* Temporal interference (Grossman et al. 2017) is provided as a field-only
  calculation; it is not coupled to the spiking model, because a leaky
  integrate-and-fire neuron cannot demodulate a kHz carrier.
"""

from __future__ import annotations

import numpy as np

TISSUE_SIGMA = 0.3  # S/m; value used for the LFP volume conductor in Feng et al. 2019
MIN_DISTANCE_MM = 0.02  # contact radius scale; avoids the point-source singularity


def _as_points(x) -> np.ndarray:
    return np.atleast_2d(np.asarray(x, dtype=float))


def lead_field_potential(points, contacts, sigma: float = TISSUE_SIGMA) -> np.ndarray:
    """Potential (mV) at each point per 1 uA on each contact.

    Returns an array of shape (n_points, n_contacts).
    """
    p, c = _as_points(points), _as_points(contacts)
    r = np.linalg.norm(p[:, None, :] - c[None, :, :], axis=2)
    r = np.maximum(r, MIN_DISTANCE_MM)
    return 1.0 / (4.0 * np.pi * sigma * r)


def potential(points, contacts, currents, sigma: float = TISSUE_SIGMA) -> np.ndarray:
    """Potential (mV) at each point for the given contact currents (uA)."""
    return lead_field_potential(points, contacts, sigma) @ np.asarray(currents, dtype=float)


def lead_field_gradient(points, contacts, axes, sigma: float = TISSUE_SIGMA) -> np.ndarray:
    """Directional derivative dVe/ds (mV/mm) along each neuron's axis per 1 uA per contact."""
    p, c, u = _as_points(points), _as_points(contacts), _as_points(axes)
    d = p[:, None, :] - c[None, :, :]
    r = np.maximum(np.linalg.norm(d, axis=2), MIN_DISTANCE_MM)
    cos = np.einsum("nck,nk->nc", d, u) / r
    return -cos / (4.0 * np.pi * sigma * r**2)


def lead_field_activating(points, contacts, axes, sigma: float = TISSUE_SIGMA) -> np.ndarray:
    """Activating function d2Ve/ds2 (mV/mm^2) along each axis per 1 uA per contact.

    For V = k / r the second derivative along unit vector u is
    k * (3 cos^2(theta) - 1) / r^3, with theta the angle between u and the
    source-to-point vector.  Shape (n_points, n_contacts).
    """
    p, c, u = _as_points(points), _as_points(contacts), _as_points(axes)
    d = p[:, None, :] - c[None, :, :]
    r = np.maximum(np.linalg.norm(d, axis=2), MIN_DISTANCE_MM)
    cos = np.einsum("nck,nk->nc", d, u) / r
    return (3.0 * cos**2 - 1.0) / (4.0 * np.pi * sigma * r**3)


def short_pulse_gain_mm2(
    pulse_width_ms: float = 0.2,
    fibre_diameter_um: float = 1.0,
    rho_i_ohm_cm: float = 150.0,
    c_m_uF_cm2: float = 1.0,
) -> float:
    """PW * d / (4 rho_i c_m) in mm^2: mV of depolarisation per (mV/mm^2) of activating function.

    Short-pulse limit of the passive cable equation (valid for PW << membrane tau).
    """
    pw_s = pulse_width_ms * 1e-3
    d_cm = fibre_diameter_um * 1e-4
    gain_cm2 = pw_s * d_cm / (4.0 * rho_i_ohm_cm * c_m_uF_cm2 * 1e-6)
    return gain_cm2 * 100.0  # cm^2 -> mm^2


def pulse_depolarisation(points, contacts, axes, currents, gain_mm2: float | None = None,
                         sigma: float = TISSUE_SIGMA) -> np.ndarray:
    """Depolarisation (mV) of each neuron's initiating segment at the end of one pulse."""
    gain = short_pulse_gain_mm2() if gain_mm2 is None else gain_mm2
    act = lead_field_activating(points, contacts, axes, sigma)
    return gain * (act @ np.asarray(currents, dtype=float))


def steering_weights(lead_target: np.ndarray, lead_off: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Contact weights that depolarise the target while sparing the off-target population.

    Maximises the mean target depolarisation subject to a fixed mean-square
    off-target depolarisation: w ~ (A_off' A_off / n + ridge * I)^-1 mean(A_target).
    ``lead_*`` are (n_neurons, n_contacts) depolarisation-per-uA matrices.  The
    result is normalised to sum(|w|) = 1, so an amplitude multiplying it is the
    total current magnitude over contacts.  Weights are signed; the net current
    returns through a distant reference.
    """
    a_t, a_o = np.asarray(lead_target, float), np.asarray(lead_off, float)
    cov = a_o.T @ a_o / len(a_o)
    cov = cov + ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    w = np.linalg.solve(cov, a_t.mean(axis=0))
    return w / np.abs(w).sum()


def recruitment(depol_per_ua: np.ndarray, amplitude_ua: float, threshold_mv: float) -> float:
    """Fraction of neurons whose pulse depolarisation reaches ``threshold_mv``."""
    return float(np.mean(np.asarray(depol_per_ua) * amplitude_ua >= threshold_mv))


def amplitude_for_recruitment(depol_per_ua: np.ndarray, fraction: float, threshold_mv: float) -> float:
    """Smallest amplitude (uA, same sign convention as the pattern) recruiting ``fraction``.

    Returns inf if fewer than ``fraction`` of the neurons are depolarised at all.
    """
    d = np.asarray(depol_per_ua, float)
    needed = np.where(d > 0, threshold_mv / np.where(d > 0, d, 1.0), np.inf)
    k = int(np.ceil(fraction * len(d))) - 1
    return float(np.sort(needed)[max(k, 0)])


def selectivity(depol_target: np.ndarray, depol_off: np.ndarray, threshold_mv: float,
                target_fraction: float = 0.5) -> dict:
    """Off-target recruitment at the amplitude that recruits ``target_fraction`` of the target."""
    amp = amplitude_for_recruitment(depol_target, target_fraction, threshold_mv)
    if not np.isfinite(amp):
        return {"amplitude_ua": float("inf"), "target": 0.0, "off_target": float("nan")}
    return {
        "amplitude_ua": amp,
        "target": recruitment(depol_target, amp, threshold_mv),
        "off_target": recruitment(depol_off, amp, threshold_mv),
    }


def pulse_energy_uj(currents_ua, pulse_width_ms: float = 0.2, impedance_kohm: float = 1.0) -> float:
    """Energy of one rectangular pulse, sum_k I_k^2 R PW, in microjoules."""
    i_a = np.asarray(currents_ua, float) * 1e-6
    return float(np.sum(i_a**2) * impedance_kohm * 1e3 * pulse_width_ms * 1e-3 * 1e6)


def pulse_charge_nc(currents_ua, pulse_width_ms: float = 0.2) -> float:
    """Charge moved in one pulse phase, sum_k |I_k| PW, in nanocoulombs."""
    return float(np.sum(np.abs(currents_ua)) * 1e-6 * pulse_width_ms * 1e-3 * 1e9)


def ti_envelope(points, pair_a, pair_b, current_a: float, current_b: float, direction,
                sigma: float = TISSUE_SIGMA) -> np.ndarray:
    """Temporal-interference envelope modulation amplitude along ``direction`` (mV/mm).

    Two electrode pairs carry kHz currents at f and f + df.  Along a direction n
    the field oscillates at the carrier with an envelope at df whose
    peak-to-peak modulation is 2 * min(|E_a . n|, |E_b . n|) (Grossman et al.
    2017, the single-direction case).  Each ``pair_*`` is a (2, 3) array of
    source and sink positions.
    """
    p = _as_points(points)
    n = np.asarray(direction, float)
    n = np.broadcast_to(n / np.linalg.norm(n), p.shape)

    def field_along(pair, current):
        g = lead_field_gradient(p, pair, n, sigma)  # dV/ds per uA per contact
        return -(g @ np.array([current, -current]))  # E = -grad V

    e_a, e_b = field_along(pair_a, current_a), field_along(pair_b, current_b)
    return 2.0 * np.minimum(np.abs(e_a), np.abs(e_b))
