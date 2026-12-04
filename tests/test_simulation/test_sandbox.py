"""Tests for the SynapseFlow sandbox pipeline."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brainnn.calibration.neuroplasticity import NeuroplasticityController
from brainnn.synesthesia.synesthesia_engine import SynesthesiaConfig, SynesthesiaEngine
from simulation.sandbox import SimulationSandbox


def _audio(seconds=0.25, sr=44100):
    t = np.arange(int(sr * seconds)) / sr
    return 0.8 * np.sin(2 * np.pi * 440 * t)


def test_schedule_respects_its_own_step_limit():
    schedule = NeuroplasticityController.default_schedule()
    values = [schedule[d] for d in sorted(schedule)]
    steps = np.diff(values)
    assert values[0] == 0.10 and values[-1] == 1.0
    assert (steps >= 0).all()
    assert steps.max() <= NeuroplasticityController.MAX_JUMP + 1e-9


def test_intensity_scales_rgb_output():
    """Regression: intensity was applied before normalisation and cancelled out."""
    def peak(intensity):
        cfg = SynesthesiaConfig(fft_window=256, hop_size=128)
        cfg.intensity = intensity
        return SynesthesiaEngine(cfg).audio_to_rgb(_audio()).max()

    assert np.isclose(peak(1.0), 1.0)
    assert np.isclose(peak(0.1), 0.1)


def test_cortical_response_grows_with_onboarding_day():
    sandbox = SimulationSandbox(grid_shape=(8, 8))
    np.random.seed(0)
    resp = [sandbox.run(_audio(), onboarding_day=d).cortical_response.mean() for d in (1, 7, 14)]
    assert resp[0] < resp[1] < resp[2]
