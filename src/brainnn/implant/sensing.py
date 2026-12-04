"""Sensing chain of the implant: LFP proxy -> artifact -> causal band power.

Pure numpy/scipy.  Everything here is causal and stateful, one sample at a
time, because an implant only ever sees the past.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


def lfp_proxy(i_exc: np.ndarray, i_inh: np.ndarray) -> float:
    """LFP proxy from synaptic currents onto principal cells.

    Sum of the magnitudes of excitatory and inhibitory synaptic currents,
    averaged over cells (the proxy of Mazzoni et al. 2008).  Units follow the
    inputs.
    """
    return float(np.mean(np.abs(i_exc)) + np.mean(np.abs(i_inh)))


class CausalBandPower:
    """Streaming band-power estimate: causal Butterworth band-pass, square, one-pole smoothing.

    ``update(x)`` consumes one sample and returns the current power estimate.
    The group delay of the band-pass plus the smoothing time constant is the
    detection latency the controller has to live with.
    """

    def __init__(self, fs: float, band: tuple[float, float], order: int = 2,
                 smooth_tau_s: float = 0.2):
        lo, hi = band
        if not 0 < lo < hi < fs / 2:
            raise ValueError(f"band {band} must lie inside (0, {fs / 2})")
        self.fs = fs
        self.band = band
        self._sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
        self._zi_template = sosfilt_zi(self._sos)
        self._alpha = 1.0 - np.exp(-1.0 / (smooth_tau_s * fs))
        self.reset()

    def reset(self) -> None:
        self._zi = None
        self.power = 0.0

    def update(self, x: float) -> float:
        if self._zi is None:  # start at steady state for the first sample: no step transient
            self._zi = self._zi_template * x
        y, self._zi = sosfilt(self._sos, [x], zi=self._zi)
        self.power += self._alpha * (y[0] ** 2 - self.power)
        return self.power

    def run(self, x: np.ndarray) -> np.ndarray:
        """Convenience: feed a whole trace, return the power trace (still causal)."""
        return np.array([self.update(v) for v in x])


class ArtifactChannel:
    """Adds the stimulation artifact to the sensed sample and optionally blanks it.

    A stimulation pulse appears on the sensing channel as a volume-conducted
    transient far larger than the neural signal.  Here a sample that contains a
    pulse receives ``gain * amplitude``, followed by an exponentially decaying
    amplifier tail.  With ``blanking`` the front end holds the last clean
    sample for ``blank_samples`` samples after each pulse (sample-and-hold),
    which removes the artifact at the cost of losing those samples.
    """

    def __init__(self, gain: float, tail_tau_samples: float = 1.0, blanking: bool = True,
                 blank_samples: int = 2):
        self.gain = gain
        self._decay = float(np.exp(-1.0 / tail_tau_samples)) if tail_tau_samples > 0 else 0.0
        self.blanking = blanking
        self.blank_samples = blank_samples
        self._tail = 0.0
        self._held = 0.0
        self._blank_left = 0

    def update(self, lfp: float, pulse_amplitude: float) -> float:
        """``pulse_amplitude`` is the stimulation amplitude if a pulse fell in this sample, else 0."""
        self._tail *= self._decay
        if pulse_amplitude != 0.0:
            self._tail += self.gain * pulse_amplitude
            self._blank_left = self.blank_samples
        if self.blanking and self._blank_left > 0:
            self._blank_left -= 1
            return self._held
        self._held = lfp + self._tail
        return self._held
