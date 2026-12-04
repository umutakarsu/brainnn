"""Stimulation controllers and open-loop comparators (pure numpy).

Every controller has ``update(biomarker) -> amplitude`` called once per control
tick, where amplitude is in [0, max_amplitude].  Open-loop comparators ignore
the biomarker.

* ``OnOffController``        single threshold, full amplitude or nothing.
* ``DualThresholdController`` hysteresis between two thresholds with a ramp,
  as in clinical adaptive DBS (Little et al. 2013 used a single threshold with
  ramping; dual thresholds are the later convention).
* ``PIController``           proportional-integral with clamping anti-windup
  (cf. Fleming et al. 2020).
* ``ConstantController``     continuous open-loop stimulation.
* ``ReplayController``       plays back a recorded amplitude trace.  Fed a
  time-shifted closed-loop trace it is a yoked control: identical duty, charge,
  energy and switch count, but no contingency on the brain state.
"""

from __future__ import annotations

import numpy as np


class OnOffController:
    def __init__(self, threshold: float, max_amplitude: float):
        self.threshold = threshold
        self.max_amplitude = max_amplitude

    def update(self, biomarker: float) -> float:
        return self.max_amplitude if biomarker > self.threshold else 0.0


class DualThresholdController:
    """Ramp up while the biomarker is above ``upper``, down while below ``lower``, hold between."""

    def __init__(self, lower: float, upper: float, max_amplitude: float, ramp_time_s: float,
                 tick_s: float):
        if lower > upper:
            raise ValueError("lower threshold must not exceed upper threshold")
        self.lower, self.upper = lower, upper
        self.max_amplitude = max_amplitude
        self._step = max_amplitude * tick_s / ramp_time_s
        self.amplitude = 0.0

    def update(self, biomarker: float) -> float:
        if biomarker > self.upper:
            self.amplitude = min(self.max_amplitude, self.amplitude + self._step)
        elif biomarker < self.lower:
            self.amplitude = max(0.0, self.amplitude - self._step)
        return self.amplitude


class PIController:
    """amplitude = clip(kp * e + ki * integral(e)), e = biomarker - setpoint.

    The integrator is frozen while the output is saturated in the direction of
    the error (clamping anti-windup).  With ``log=True`` the error is taken in
    log10 units, e = log10(biomarker / setpoint): band power is strongly
    right-skewed, so on the raw scale excursions above the setpoint dwarf those
    below it and the integrator unwinds slowly.
    """

    def __init__(self, setpoint: float, kp: float, ki: float, max_amplitude: float, tick_s: float,
                 log: bool = False):
        self.setpoint, self.kp, self.ki = setpoint, kp, ki
        self.max_amplitude = max_amplitude
        self.tick_s = tick_s
        self.log = log
        self.integral = 0.0

    def update(self, biomarker: float) -> float:
        if self.log:
            e = float(np.log10(max(biomarker, 1e-300) / self.setpoint))
        else:
            e = biomarker - self.setpoint
        raw = self.kp * e + self.ki * (self.integral + e * self.tick_s)
        saturated_high = raw >= self.max_amplitude and e > 0
        saturated_low = raw <= 0.0 and e < 0
        if not (saturated_high or saturated_low):
            self.integral += e * self.tick_s
        return float(np.clip(self.kp * e + self.ki * self.integral, 0.0, self.max_amplitude))


class ConstantController:
    def __init__(self, amplitude: float):
        self.amplitude = amplitude

    def update(self, biomarker: float) -> float:
        return self.amplitude


class ReplayController:
    """Plays back ``trace`` one value per tick, starting ``shift`` ticks in, wrapping around."""

    def __init__(self, trace, shift: int = 0):
        self.trace = np.asarray(trace, dtype=float)
        self._k = shift % len(self.trace)

    def update(self, biomarker: float) -> float:
        a = self.trace[self._k]
        self._k = (self._k + 1) % len(self.trace)
        return float(a)


def count_switches(amplitude: np.ndarray) -> int:
    """Number of off->on and on->off transitions in an amplitude trace."""
    on = np.asarray(amplitude) > 0
    return int(np.sum(on[1:] != on[:-1]))


def energy_matched_amplitude(amplitude: np.ndarray) -> float:
    """Constant amplitude delivering the same energy (sum of I^2) as the given trace: its RMS."""
    return float(np.sqrt(np.mean(np.asarray(amplitude, float) ** 2)))
