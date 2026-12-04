"""Neural Simulation Sandbox — a visual-cortex implant driven by sound, no hardware.

Pipeline:
    1. A V1 electrode array is placed on a retinotopic map; synthetic impedance
       and evoked-response data are run through CalibrationEngine.
    2. Each electrode gets a phosphene threshold from the phosphene model.
    3. SynesthesiaEngine splits audio into three band levels.
    4. Each band drives one third of the array. Level sets pulse amplitude
       between the electrode's threshold and the safety ceiling; the result is
       an explicit biphasic pulse train per electrode per 20 ms frame.
    5. The Dynaphos phosphene model turns those trains into phosphene
       brightness and size over time.
    6. A learning curve says how far through training the user is.

Grounded in the literature (see the modules for quotes and provenance):
    * pulse parameters, impedances, array geometry: Fernandez et al. 2021
    * safety limits: Cogan et al. 2016
    * phosphene location, size, threshold, brightness: van der Grinten et al.
      2024 (Dynaphos), cross-checked against pulse2percept 0.11
    * learning time scale: cochlear-implant word scores (Sladen 2017, Chang 2010)

Illustrative, with no source:
    * mapping three audio bands to three parts of the array, and band level to
      current linearly. Nobody has tested whether such a signal is usable.
    * the 14-day ramp of how much of the current range is used.
    * where the array sits in V1 (5 deg eccentricity by default).
    * the synthetic LFP / evoked-response calibration and its quality score.
    * applying a cochlear-implant learning time scale to this device.

The percept is achromatic. Nothing here produces colour.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from brainnn.calibration import phosphene as ph
from brainnn.calibration import stimulation as stim
from brainnn.calibration.calibration_logic import CalibrationEngine, CalibrationResult
from brainnn.calibration.neuroplasticity import LearningCurve, NeuroplasticityController
from brainnn.synesthesia.synesthesia_engine import (
    PulseTrainEncoder, SpikeTrainEncoder, SynesthesiaConfig, SynesthesiaEngine,
)


# ---------------------------------------------------------------------------
# Synthetic data generators (for testing without hardware)
# ---------------------------------------------------------------------------

def generate_synthetic_impedance(
    n_electrodes: int = 100,
    mean_ohm: float = 47_000,
    std_ohm: float = 4_800,
    dead_fraction: float = 8 / 96,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate synthetic impedance data.

    Defaults follow Fernandez et al. 2021 (J Clin Invest), who report "most of
    the impedances being in the range of 37 to 56 kOhm (47 +/- 4.8 kOhm; mean
    +/- SD)" and that phosphenes were evoked "with 88 of the 96 electrodes".
    The 8 unresponsive electrodes are represented here as open circuits
    (> 2 MOhm); the paper does not say that high impedance was the reason.

    Args:
        n_electrodes: Number of electrodes on the array.
        mean_ohm: Mean impedance.
        std_ohm: Standard deviation.
        dead_fraction: Fraction of electrodes given an impedance > 2 MOhm.
        rng: Random number generator for reproducibility.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    impedance = rng.normal(mean_ohm, std_ohm, n_electrodes)
    impedance = np.clip(impedance, 1_000, 1_200_000)

    # Mark some as dead
    n_dead = int(n_electrodes * dead_fraction)
    dead_indices = rng.choice(n_electrodes, n_dead, replace=False)
    impedance[dead_indices] = rng.uniform(2_000_000, 5_000_000, n_dead)

    return impedance


def generate_synthetic_lfp(
    n_electrodes: int = 100,
    n_samples: int = 30000,
    base_amplitude_uV: float = 50.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate synthetic Local Field Potential recordings (illustrative).

    Produces band-limited noise resembling real cortical LFP
    (dominant power in 1–100 Hz range).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Pink noise approximation: 1/f spectrum
    freqs = np.fft.rfftfreq(n_samples, d=1/30000)
    freqs[0] = 1  # avoid division by zero

    lfp = np.zeros((n_electrodes, n_samples))
    for i in range(n_electrodes):
        # Random phase, 1/f amplitude
        phases = rng.uniform(0, 2 * np.pi, len(freqs))
        amplitudes = base_amplitude_uV / np.sqrt(freqs)
        spectrum = amplitudes * np.exp(1j * phases)
        lfp[i] = np.fft.irfft(spectrum, n=n_samples)

    return lfp


def generate_synthetic_evoked(
    n_electrodes: int = 100,
    n_samples: int = 3000,
    amplitudes_uA: list[float] | None = None,
    rng: np.random.Generator | None = None,
) -> dict[float, np.ndarray]:
    """Generate synthetic evoked responses for calibration sweep (illustrative).

    Higher stimulus amplitude → larger, earlier evoked response. The shapes and
    constants are made up to exercise the calibration code; they are not fitted
    to recordings.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    if amplitudes_uA is None:
        amplitudes_uA = [5, 10, 20, 50, 100, 200, 500]

    t = np.arange(n_samples) / 30000  # 30 kHz sample rate
    responses = {}

    for amp in amplitudes_uA:
        evoked = np.zeros((n_electrodes, n_samples))
        for i in range(n_electrodes):
            # Evoked response: damped sinusoid starting after latency
            latency_s = max(0.001, 0.02 - amp * 0.00003)  # higher amp → shorter latency
            peak_uV = amp * 0.5 * (1 + 0.3 * rng.normal())  # proportional to stimulus
            mask = t > latency_s
            t_shifted = t - latency_s
            evoked[i, mask] = (
                peak_uV
                * np.exp(-t_shifted[mask] / 0.01)
                * np.sin(2 * np.pi * 200 * t_shifted[mask])
            )
            # Add noise
            evoked[i] += rng.normal(0, 10, n_samples)

        responses[amp] = evoked

    return responses


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def rebin_levels(levels: np.ndarray, hop_s: float, frame_ms: float) -> np.ndarray:
    """Average per-hop band levels into stimulation frames of ``frame_ms``.

    Args:
        levels: (N_hops, C) levels, one row per STFT hop of ``hop_s`` seconds.

    Returns:
        (N_frames, C) mean level in each stimulation frame.
    """
    levels = np.asarray(levels, float)
    idx = np.floor(np.arange(len(levels)) * hop_s / (frame_ms * 1e-3) + 1e-9).astype(int)
    n_frames = int(idx[-1]) + 1
    out = np.zeros((n_frames, levels.shape[1]))
    counts = np.bincount(idx, minlength=n_frames)[:, None]
    np.add.at(out, idx, levels)
    return out / np.maximum(counts, 1)


def band_of_electrode(grid_shape: tuple[int, int], n_bands: int = 3) -> np.ndarray:
    """Which band drives each electrode: the columns are split into equal strips.

    Columns run along the eccentricity axis of the V1 map, so band 0 lands
    nearest the fovea and the last band furthest out. This assignment is an
    arbitrary encoding choice.
    """
    rows, cols = grid_shape
    col = np.arange(rows * cols) % cols
    return np.minimum(col * n_bands // cols, n_bands - 1)


# ---------------------------------------------------------------------------
# Sandbox Runner
# ---------------------------------------------------------------------------

@dataclass
class SandboxResult:
    """Output from a sandbox simulation run.

    T = stimulation frames, E = electrodes.
    """
    calibration: CalibrationResult
    array: ph.V1Array
    # (T, 3) mean level of each audio band per stimulation frame, in [0, 1]
    band_levels: np.ndarray
    # (E,) index of the band driving each electrode
    electrode_band: np.ndarray
    # (E,) phosphene threshold for the standard 166 ms train (uA); inf = none
    thresholds_uA: np.ndarray
    # (T, E) pulse amplitude; the other pulse parameters are shared
    amplitudes_uA: np.ndarray
    pulse_width_us: float
    frequency_hz: float
    interphase_us: float
    frame_ms: float
    # (T, E) phosphene brightness in [0, 1] and Gaussian sigma (deg)
    phosphene_brightness: np.ndarray
    phosphene_sigma_deg: np.ndarray
    # (T,) mean phosphene brightness over working electrodes
    percept_brightness: np.ndarray
    # Charge per phase, ceiling, advisory counts
    safety: dict
    # State of the illustrative 14-day ramp
    onboarding_progress: dict
    # Fraction of the current range above threshold in use (from the ramp)
    range_fraction: float
    # Learning curve: fraction of the eventual gain reached after training_days
    training_days: float
    learning_fraction: float
    # Wall-clock compute time of this simulation, per frame and in total. It
    # says nothing about the latency of a device.
    latency_ms: float
    total_time_ms: float
    _raster_encoder: SpikeTrainEncoder = field(default_factory=SpikeTrainEncoder, repr=False)

    def pulse_trains(self, frame: int) -> list[stim.BiphasicPulseTrain]:
        """Explicit pulse-train parameters of every electrode in one frame."""
        return [
            stim.BiphasicPulseTrain(
                amplitude_uA=float(a), pulse_width_us=self.pulse_width_us,
                frequency_hz=self.frequency_hz, train_duration_ms=self.frame_ms,
                interphase_us=self.interphase_us,
            )
            for a in self.amplitudes_uA[frame]
        ]

    def render_percept(self, frame: int, resolution: int = 96) -> np.ndarray:
        """Achromatic image of the phosphenes in one frame (row 0 = top)."""
        return ph.render_percept(
            self.array.x_deg, self.array.y_deg, self.phosphene_sigma_deg[frame],
            self.phosphene_brightness[frame], self.array.field_extent_deg(), resolution,
        )

    # --- names used by older callers -------------------------------------
    @property
    def rgb_frames(self) -> np.ndarray:
        """Old name for ``band_levels``. These are band levels, not colours."""
        return self.band_levels

    @property
    def cortical_response(self) -> np.ndarray:
        """Old name for ``percept_brightness``."""
        return self.percept_brightness

    @property
    def spike_trains(self) -> list[np.ndarray]:
        """Old per-frame (3, N_timesteps) raster view of the band levels.

        Regular pulse onsets, for callers written against the old encoder. The
        stimulation itself is in ``amplitudes_uA`` / ``pulse_trains``.
        """
        return [self._raster_encoder.encode(f, duration_ms=self.frame_ms)
                for f in self.band_levels]


class SimulationSandbox:
    """End-to-end simulation of a sound-driven V1 array, without hardware.

    Usage:
        sandbox = SimulationSandbox()
        result = sandbox.run(audio, onboarding_day=5)
        result.amplitudes_uA          # (frames, electrodes)
        result.pulse_trains(0)        # explicit BiphasicPulseTrain per electrode
        result.render_percept(10)     # what the model says is seen

    Args:
        grid_shape: Electrode rows x columns at 0.4 mm pitch. The default is
            one Utah array; anything larger describes no existing device.
        center_ecc_deg: Visual-field eccentricity represented under the array
            centre. A free placement parameter.
        electrode: Contact type, for the safety limits.
        limits: Safety limits; defaults to those for the contact type.
        frame_ms: Stimulation update interval. 20 ms is the time step of the
            pulse2percept Dynaphos implementation.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int] = ph.UTAH_GRID_SHAPE,
        synesthesia_config: SynesthesiaConfig | None = None,
        seed: int = 42,
        center_ecc_deg: float = 5.0,
        electrode: stim.ElectrodeSpec = stim.UTAH_MICROELECTRODE,
        limits: stim.SafetyLimits | None = None,
        frame_ms: float = 20.0,
        learning_curve: LearningCurve | None = None,
    ) -> None:
        if electrode.kind != "micro":
            raise ValueError(
                "The phosphene model is fitted to intracortical microstimulation; "
                "surface (macro) contacts are only supported by the safety checks."
            )
        self.grid_shape = grid_shape
        self.n_electrodes = grid_shape[0] * grid_shape[1]
        self.rng = np.random.default_rng(seed)
        self.frame_ms = frame_ms

        self.array = ph.V1Array(grid_shape=grid_shape, center_ecc_deg=center_ecc_deg)
        self.calibration_engine = CalibrationEngine(grid_shape=grid_shape)
        # 1024 samples @ 44.1 kHz is a 23 ms analysis window with 43 Hz bins,
        # about one 20 ms stimulation frame. The engine's default 10 ms budget
        # has no perceptual source and would force a 256-sample window, whose
        # 172 Hz bins cannot separate the 20-250 Hz band from a 440 Hz tone.
        if synesthesia_config is None:
            synesthesia_config = SynesthesiaConfig(
                fft_window=1024, hop_size=256, max_latency_ms=25.0)
        self.synesthesia_engine = SynesthesiaEngine(synesthesia_config)
        self.encoder = PulseTrainEncoder(electrode=electrode, limits=limits)
        self.spike_encoder = SpikeTrainEncoder()  # raster view for old callers
        self.plasticity = NeuroplasticityController()
        self.learning_curve = learning_curve or LearningCurve()
        self.params = ph.DynaphosParams()
        self._calibrations: dict[str, tuple[CalibrationResult, np.ndarray]] = {}

    def calibrate(self, user_id: str = "sandbox_user") -> tuple[CalibrationResult, np.ndarray]:
        """Synthetic calibration plus per-electrode phosphene thresholds.

        Cached per user, so repeated runs compare like with like.

        Returns:
            (calibration, thresholds_uA). A threshold is inf for electrodes
            that failed calibration or fall outside the V1 map.
        """
        if user_id in self._calibrations:
            return self._calibrations[user_id]

        impedance = generate_synthetic_impedance(self.n_electrodes, rng=self.rng)
        baseline = generate_synthetic_lfp(self.n_electrodes, rng=self.rng)
        evoked = generate_synthetic_evoked(self.n_electrodes, rng=self.rng)
        calibration = self.calibration_engine.calibrate(
            user_id=user_id, impedance_data=impedance,
            baseline_lfp=baseline, evoked_responses=evoked,
        )

        # Phosphene threshold: the amplitude at which the standard train
        # (Fernandez et al. 2021: 166 ms, 300 Hz, 170 us/phase) reaches the
        # electrode's activation threshold in the Dynaphos cascade.
        a_thr = ph.sample_activation_thresholds(self.n_electrodes, self.rng, self.params)
        thresholds = ph.threshold_amplitude_uA(
            a_thr, self.encoder.pulse_width_us, self.encoder.frequency_hz,
            stim.FERNANDEZ_TRAIN_MS, self.frame_ms, self.params,
        )
        working = np.zeros(self.n_electrodes, dtype=bool)
        working[[e.electrode_id for e in calibration.active_electrodes]] = True
        thresholds = np.where(working & self.array.in_v1, thresholds, np.inf)
        for prof in calibration.electrode_profiles:
            i = prof.electrode_id
            prof.phosphene_threshold_uA = float(thresholds[i])
            if self.array.in_v1[i]:
                prof.phosphene_xy_deg = (float(self.array.x_deg[i]), float(self.array.y_deg[i]))

        self._a_thr = a_thr
        self._calibrations[user_id] = (calibration, thresholds)
        return calibration, thresholds

    def run(
        self,
        audio_input: np.ndarray,
        user_id: str = "sandbox_user",
        onboarding_day: int = 14,
        training_days: float | None = None,
    ) -> SandboxResult:
        """Run a full end-to-end simulation.

        Args:
            audio_input: (N_samples,) mono audio, normalized to [-1, 1].
            user_id: Identifier for the calibration profile.
            onboarding_day: Day of the illustrative ramp; sets how much of the
                current range above threshold is used.
            training_days: Days of training for the learning curve. Defaults to
                ``onboarding_day``.
        """
        import time
        t0 = time.perf_counter()

        # 1-2. Calibration and thresholds
        calibration, thresholds = self.calibrate(user_id)

        # Ramp (illustrative): fraction of the threshold-to-ceiling range in use.
        range_fraction = self.plasticity.schedule.get(onboarding_day, 1.0)
        self.plasticity.state.current_day = onboarding_day
        self.plasticity.state.current_intensity = range_fraction

        # 3. Audio → band levels, averaged into stimulation frames
        cfg = self.synesthesia_engine.config
        hop_levels = self.synesthesia_engine.audio_to_bands(audio_input)
        band_levels = rebin_levels(hop_levels, cfg.hop_size / cfg.sample_rate, self.frame_ms)

        # 4. Band levels → amplitude per electrode per frame (within limits)
        electrode_band = band_of_electrode(self.grid_shape, band_levels.shape[1])
        amplitudes = np.stack([
            self.encoder.amplitudes(frame[electrode_band], thresholds, range_fraction)
            for frame in band_levels
        ])

        # 5. Phosphene model, state carried from frame to frame
        state = ph.ActivationState.zeros(self.n_electrodes)
        bright = np.zeros_like(amplitudes)
        sigma = np.zeros_like(amplitudes)
        last_sigma = np.zeros(self.n_electrodes)
        for t, amp in enumerate(amplitudes):
            state = ph.step_activation(
                state, amp, self.encoder.pulse_width_us, self.encoder.frequency_hz,
                self.frame_ms, self.params,
            )
            bright[t] = ph.brightness(state.activation, self._a_thr, self.params)
            # Size follows the instantaneous current; while a phosphene fades
            # after stimulation stops it keeps its last size.
            last_sigma = np.where(amp > 0, self.array.sigma_deg(amp), last_sigma)
            sigma[t] = last_sigma
        working = np.isfinite(thresholds)
        bright[:, ~working] = 0.0
        percept = bright[:, working].mean(axis=1) if working.any() else np.zeros(len(bright))

        charge_nC = amplitudes * self.encoder.pulse_width_us * 1e-3
        advisory = self.encoder.limits.advisory_charge_per_phase_nC
        ceiling = self.encoder.ceiling_uA
        safety = {
            "electrode": self.encoder.electrode.name,
            "ceiling_uA": ceiling,
            "ceiling_charge_per_phase_nC": ceiling * self.encoder.pulse_width_us * 1e-3,
            "max_amplitude_uA": float(amplitudes.max(initial=0.0)),
            "max_charge_per_phase_nC": float(charge_nC.max(initial=0.0)),
            "advisory_charge_per_phase_nC": advisory,
            "n_electrodes_above_advisory": (
                0 if advisory is None else int((charge_nC > advisory).any(axis=0).sum())
            ),
            "n_electrodes_threshold_above_ceiling": int(
                (working & (thresholds >= ceiling)).sum()
            ),
            "n_hard_violations": int((amplitudes > ceiling + 1e-9).sum()),
        }

        training = float(onboarding_day if training_days is None else training_days)
        total_ms = (time.perf_counter() - t0) * 1000

        return SandboxResult(
            calibration=calibration,
            array=self.array,
            band_levels=band_levels,
            electrode_band=electrode_band,
            thresholds_uA=thresholds,
            amplitudes_uA=amplitudes,
            pulse_width_us=self.encoder.pulse_width_us,
            frequency_hz=self.encoder.frequency_hz,
            interphase_us=self.encoder.interphase_us,
            frame_ms=self.frame_ms,
            phosphene_brightness=bright,
            phosphene_sigma_deg=sigma,
            percept_brightness=percept,
            safety=safety,
            onboarding_progress=self.plasticity.get_progress(),
            range_fraction=range_fraction,
            training_days=training,
            learning_fraction=float(self.learning_curve.fraction_of_plateau(training)),
            latency_ms=total_ms / max(len(band_levels), 1),
            total_time_ms=total_ms,
        )


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("SynapseFlow — Neural Simulation Sandbox")
    print("=" * 60)

    # 1 second of synthetic audio (440 Hz sine + noise)
    sr = 44100
    t = np.arange(sr) / sr
    audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.default_rng(0).standard_normal(sr)
    audio = audio / np.max(np.abs(audio))

    sandbox = SimulationSandbox()
    for day in [1, 7, 14]:
        result = sandbox.run(audio, onboarding_day=day)
        working = np.isfinite(result.thresholds_uA)
        print(f"\n--- Day {day:2d} ---")
        print(f"  Current range in use:   {result.range_fraction:.0%} (illustrative ramp)")
        print(f"  Working electrodes:     {int(working.sum())}/{sandbox.n_electrodes}")
        print(f"  Median threshold:       {np.median(result.thresholds_uA[working]):.1f} uA")
        print(f"  Max charge per phase:   {result.safety['max_charge_per_phase_nC']:.1f} nC")
        print(f"  Electrodes > 4 nC/ph:   {result.safety['n_electrodes_above_advisory']}")
        print(f"  Mean phosphene bright.: {np.mean(result.percept_brightness):.3f}")
        print(f"  Learning curve:         {result.learning_fraction:.0%} of eventual gain")
