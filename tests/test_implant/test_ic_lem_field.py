"""Tests for the IC-LEM volume-conductor field model."""

import numpy as np
import pytest

pytest.importorskip("brian2")

from brainnn.implant import ic_lem_simulation as iclem


def test_point_source_potential_is_in_millivolts():
    """V = I / (4 pi sigma r): 1 mA at 1 mm in 0.3 S/m tissue is about 265 mV."""
    X, Y, V = iclem.compute_single_electrode_field(201, 0.3, (0.0, 0.0), current=1.0)
    at_1mm = V[np.argmin(np.abs(Y[:, 0])), np.argmin(np.abs(X[0] - 1.0))]
    assert at_1mm == pytest.approx(1e3 / (4 * np.pi * 0.3), rel=1e-6)


def test_four_electrode_array_superposes_in_phase():
    """Quasi-static: equal currents add; the field is positive and nearly flat at the target."""
    X, Y, V, positions = iclem.compute_interference_pattern(101, 0.3)
    assert (V > 0).all()
    centre = V[50, 50]
    r = np.hypot(3.0, 3.0)
    assert centre == pytest.approx(4 * 1e3 / (4 * np.pi * 0.3 * r), rel=1e-6)
