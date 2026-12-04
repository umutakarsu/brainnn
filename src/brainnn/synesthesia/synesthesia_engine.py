"""Synesthesia Engine — parametric cross-modal signal transformer.

Splits an input signal (microphone audio) into frequency bands and turns each
band's level into stimulation for a group of electrodes.

Pipeline:
    1. Audio → FFT → frequency bands
    2. Frequency bands → parametric mapping → one level in [0, 1] per band
    3. Band levels → biphasic pulse-train parameters per electrode

About "RGB" and colour: the three output channels were originally called red,
green and blue and described as colours the visual cortex would perceive. That
is not supportable. Intracortical stimulation of visual cortex evokes small,
essentially colourless phosphenes (Fernandez et al. 2021, J Clin Invest: "the
subject usually reported that the evoked perceptions were colorless (white)"),
and there is no known way to choose a phosphene's colour. What stimulation can
control is where a phosphene appears (which electrode), and how bright and how
large it is (current, pulse rate). So the three channels are just three band
levels; the sandbox maps them to three groups of electrodes, i.e. to three
regions of the visual field whose phosphenes brighten with the band's level.
``audio_to_rgb`` survives as an alias of ``audio_to_bands`` for old callers.

Whether a person could learn to use sound delivered as phosphenes this way is
untested; the mapping is an engineering choice, not a model of synesthesia.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from brainnn.core.config import ModalityType


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SynesthesiaMapping:
    """Defines how one frequency band maps to an output channel."""
    # Frequency band edges (Hz)
    freq_low: float
    freq_high: float
    # Output channel index (0, 1, 2 = low, mid, high band)
    output_channel: int
    # Gain multiplier for this band [0, ∞)
    gain: float = 1.0
    # Phase offset in radians (for temporal alignment)
    phase_offset: float = 0.0
    # Non-linearity: "linear", "log", "sigmoid", "exponential"
    transfer_function: str = "log"


@dataclass
class SynesthesiaConfig:
    """Full configuration for the synesthesia engine."""
    # Source and target modalities
    source_modality: ModalityType = ModalityType.AUDITORY
    target_modality: ModalityType = ModalityType.VISUAL
    # Sample rate of input signal (Hz)
    sample_rate: int = 44100
    # FFT window size (samples)
    fft_window: int = 2048
    # Hop size for STFT (samples)
    hop_size: int = 512
    # Number of output channels (band levels)
    n_output_channels: int = 3
    # Per-band mappings
    mappings: list[SynesthesiaMapping] = field(default_factory=lambda: [
        # Low band → channel 0
        SynesthesiaMapping(freq_low=20, freq_high=250, output_channel=0,
                           gain=1.2, transfer_function="log"),
        # Mid band → channel 1
        SynesthesiaMapping(freq_low=250, freq_high=4000, output_channel=1,
                           gain=1.0, transfer_function="log"),
        # High band → channel 2
        SynesthesiaMapping(freq_low=4000, freq_high=20000, output_channel=2,
                           gain=0.8, transfer_function="log"),
    ])
    # Global output gain
    master_gain: float = 1.0
    # Processing-latency budget (ms). An engineering target for this project:
    # the 10 ms default has no perceptual source (it was once described as a
    # "perceptual binding" limit; no such figure was found in the literature).
    max_latency_ms: float = 10.0
    # Output scale [0, 1] applied after normalisation
    intensity: float = 1.0


# ---------------------------------------------------------------------------
# Transfer functions
# ---------------------------------------------------------------------------

def _apply_transfer(values: np.ndarray, func_name: str) -> np.ndarray:
    """Apply a named non-linear transfer function."""
    if func_name == "linear":
        return values
    elif func_name == "log":
        return np.log1p(values)
    elif func_name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-values))
    elif func_name == "exponential":
        return np.expm1(np.clip(values, 0, 5))
    else:
        return values


# ---------------------------------------------------------------------------
# Core Engine
# ---------------------------------------------------------------------------

class SynesthesiaEngine:
    """Transforms audio into per-band levels that drive electrode groups.

    Usage:
        engine = SynesthesiaEngine(config)
        levels = engine.audio_to_bands(audio_waveform)   # (N_frames, 3) in [0, 1]

        # Or for real-time streaming:
        for chunk in audio_stream:
            levels = engine.process_chunk(chunk)
    """

    def __init__(self, config: SynesthesiaConfig | None = None) -> None:
        self.config = config or SynesthesiaConfig()
        self._validate_latency()
        # Pre-compute frequency bin edges for each mapping
        self._freq_bins = np.fft.rfftfreq(self.config.fft_window, 1.0 / self.config.sample_rate)

    def _validate_latency(self) -> None:
        """Verify that processing latency fits within the budget."""
        # FFT latency ≈ window_size / sample_rate * 1000 (ms)
        fft_latency_ms = (self.config.fft_window / self.config.sample_rate) * 1000
        if fft_latency_ms > self.config.max_latency_ms:
            raise ValueError(
                f"FFT window latency ({fft_latency_ms:.1f}ms) exceeds budget "
                f"({self.config.max_latency_ms}ms). Reduce fft_window or increase budget."
            )

    def audio_to_rgb(self, audio: np.ndarray) -> np.ndarray:
        """Deprecated name for ``audio_to_bands``. The output is not a colour."""
        return self.audio_to_bands(audio)

    def audio_to_bands(self, audio: np.ndarray) -> np.ndarray:
        """Convert an audio waveform to a sequence of band levels.

        Args:
            audio: (N_samples,) mono audio waveform, normalized to [-1, 1].

        Returns:
            (N_frames, n_output_channels) band levels in [0, 1], one frame per
            STFT hop.
        """
        # Compute STFT magnitude
        spectrogram = self._stft_magnitude(audio)  # (N_frames, N_freq_bins)
        n_frames = spectrogram.shape[0]

        # Initialize output
        rgb = np.zeros((n_frames, self.config.n_output_channels))

        # Apply each frequency-band mapping
        for mapping in self.config.mappings:
            band_energy = self._extract_band_energy(spectrogram, mapping)
            transformed = _apply_transfer(band_energy, mapping.transfer_function)
            rgb[:, mapping.output_channel] += transformed * mapping.gain

        # Normalize to [0, 1] first, then apply master gain and intensity
        # (neuroplasticity onboarding). Scaling before normalising cancelled both.
        max_val = np.max(rgb)
        if max_val > 0:
            rgb /= max_val

        return np.clip(rgb * self.config.master_gain * self.config.intensity, 0.0, 1.0)

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Process a single audio chunk for real-time streaming.

        Args:
            chunk: (fft_window,) audio samples.

        Returns:
            (n_output_channels,) band levels for this frame.
        """
        if len(chunk) < self.config.fft_window:
            chunk = np.pad(chunk, (0, self.config.fft_window - len(chunk)))

        # Single-frame FFT
        spectrum = np.abs(np.fft.rfft(chunk))
        output = np.zeros(self.config.n_output_channels)

        for mapping in self.config.mappings:
            mask = (self._freq_bins >= mapping.freq_low) & (self._freq_bins < mapping.freq_high)
            band_energy = float(np.mean(spectrum[mask])) if np.any(mask) else 0.0
            transformed = _apply_transfer(np.array([band_energy]), mapping.transfer_function)[0]
            output[mapping.output_channel] += transformed * mapping.gain

        # Normalize, then apply master gain and intensity (see audio_to_rgb)
        max_val = np.max(output)
        if max_val > 0:
            output /= max_val

        return np.clip(output * self.config.master_gain * self.config.intensity, 0.0, 1.0)

    def frequency_to_rgb(self, frequency_hz: float, amplitude: float = 1.0) -> tuple[float, float, float]:
        """Map a single pure tone to three band levels.

        Kept under its old name; the values are band levels, not a colour.

        Args:
            frequency_hz: Tone frequency in Hz.
            amplitude: Tone amplitude [0, 1].

        Returns:
            Three band levels in [0, 1].
        """
        rgb = [0.0, 0.0, 0.0]
        for mapping in self.config.mappings:
            if mapping.freq_low <= frequency_hz < mapping.freq_high:
                # Position within the band [0, 1]
                band_width = mapping.freq_high - mapping.freq_low
                position = (frequency_hz - mapping.freq_low) / band_width
                value = _apply_transfer(
                    np.array([amplitude * position]),
                    mapping.transfer_function,
                )[0] * mapping.gain
                rgb[mapping.output_channel] += value

        # Normalize
        max_val = max(rgb) if max(rgb) > 0 else 1.0
        return tuple(v / max_val for v in rgb)

    def _stft_magnitude(self, audio: np.ndarray) -> np.ndarray:
        """Compute STFT magnitude spectrogram."""
        window = self.config.fft_window
        hop = self.config.hop_size
        n_frames = max(1, (len(audio) - window) // hop + 1)

        spectrogram = np.zeros((n_frames, window // 2 + 1))
        for i in range(n_frames):
            start = i * hop
            frame = audio[start : start + window]
            if len(frame) < window:
                frame = np.pad(frame, (0, window - len(frame)))
            # Apply Hann window for spectral leakage reduction
            windowed = frame * np.hanning(window)
            spectrogram[i] = np.abs(np.fft.rfft(windowed))

        return spectrogram

    def _extract_band_energy(
        self, spectrogram: np.ndarray, mapping: SynesthesiaMapping,
    ) -> np.ndarray:
        """Extract mean energy in a frequency band across all frames."""
        mask = (self._freq_bins >= mapping.freq_low) & (self._freq_bins < mapping.freq_high)
        if not np.any(mask):
            return np.zeros(spectrogram.shape[0])
        return np.mean(spectrogram[:, mask], axis=1)


# ---------------------------------------------------------------------------
# Pulse-train encoder — band levels to electrode stimulation parameters
# ---------------------------------------------------------------------------

class PulseTrainEncoder:
    """Turns levels in [0, 1] into explicit biphasic pulse-train parameters.

    Level codes amplitude at a fixed pulse rate, phase duration and train
    duration, which is how Fernandez et al. 2021 varied their stimulation
    (1-128 uA at 300 Hz, 170 us/phase). A level at or below ``min_level`` means
    no stimulation; above it, level maps linearly onto the range from the
    electrode's threshold to its ceiling.

    The linear level-to-current map is a design choice. The ceiling is the
    largest amplitude the safety limits for the electrode size allow, so no
    returned train exceeds them.
    """

    def __init__(
        self,
        electrode=None,
        limits=None,
        pulse_width_us: float | None = None,
        frequency_hz: float | None = None,
        interphase_us: float | None = None,
        min_level: float = 0.02,
    ) -> None:
        from brainnn.calibration import stimulation as stim

        self._stim = stim
        self.electrode = electrode or stim.UTAH_MICROELECTRODE
        self.limits = limits or stim.default_limits(self.electrode)
        self.pulse_width_us = pulse_width_us or stim.FERNANDEZ_PHASE_US
        self.frequency_hz = frequency_hz or stim.FERNANDEZ_FREQUENCY_HZ
        self.interphase_us = (
            stim.FERNANDEZ_INTERPHASE_US if interphase_us is None else interphase_us
        )
        self.min_level = min_level

    @property
    def ceiling_uA(self) -> float:
        """Largest amplitude the safety limits allow at this phase duration."""
        return self._stim.max_safe_amplitude_uA(self.pulse_width_us, self.electrode, self.limits)

    def amplitudes(self, levels, thresholds_uA, range_fraction: float = 1.0) -> np.ndarray:
        """Amplitude (uA) for each electrode.

        Args:
            levels: (N,) levels in [0, 1].
            thresholds_uA: (N,) or scalar phosphene threshold per electrode.
            range_fraction: Fraction of the threshold-to-ceiling range in use.

        Returns:
            (N,) amplitudes, never above ``ceiling_uA``. Electrodes whose
            threshold is at or above the ceiling get zero: they cannot evoke a
            phosphene within the limits.
        """
        levels = np.clip(np.asarray(levels, float), 0.0, 1.0)
        thr = np.broadcast_to(np.asarray(thresholds_uA, float), levels.shape)
        ceiling = self.ceiling_uA
        usable = thr < ceiling
        thr = np.where(usable, thr, 0.0)
        amp = thr + levels * float(range_fraction) * (ceiling - thr)
        amp = np.where((levels > self.min_level) & usable, amp, 0.0)
        return np.minimum(amp, ceiling)

    def encode(self, levels, thresholds_uA, duration_ms: float = 20.0,
               range_fraction: float = 1.0) -> list:
        """One ``BiphasicPulseTrain`` per electrode."""
        return [
            self._stim.BiphasicPulseTrain(
                amplitude_uA=float(a), pulse_width_us=self.pulse_width_us,
                frequency_hz=self.frequency_hz, train_duration_ms=duration_ms,
                interphase_us=self.interphase_us,
            )
            for a in self.amplitudes(levels, thresholds_uA, range_fraction)
        ]


class SpikeTrainEncoder:
    """Compatibility wrapper: returns a binary pulse-onset raster.

    Earlier versions drew Poisson "spikes". A stimulator does not do that; it
    delivers regular pulse trains. This class keeps the old signature and
    output shape, but the pulses are now evenly spaced and deterministic. Rate
    still follows the value, as before. New code should use
    ``PulseTrainEncoder``, which returns amplitude, phase duration, frequency
    and train duration explicitly and stays within the safety limits.
    """

    def __init__(
        self,
        max_rate_hz: float = 300.0,
        min_rate_hz: float = 5.0,
        dt_ms: float = 1.0,
    ) -> None:
        self.max_rate = max_rate_hz
        self.min_rate = min_rate_hz
        self.dt = dt_ms / 1000.0  # convert to seconds

    def encode(self, values: np.ndarray, duration_ms: float = 20.0) -> np.ndarray:
        """Convert continuous values to a regular pulse raster.

        Args:
            values: (N_channels,) continuous values in [0, 1].
            duration_ms: Duration of the window.

        Returns:
            (N_channels, N_timesteps) binary array, 1 at each pulse onset.
        """
        n_channels = len(values)
        n_steps = int(duration_ms / (self.dt * 1000))
        spikes = np.zeros((n_channels, n_steps), dtype=np.int8)

        for ch in range(n_channels):
            rate = self.min_rate + values[ch] * (self.max_rate - self.min_rate)
            onsets = np.arange(0.0, duration_ms / 1000.0, 1.0 / rate)
            idx = np.floor(onsets / self.dt + 1e-9).astype(int)
            spikes[ch, idx[idx < n_steps]] = 1

        return spikes
