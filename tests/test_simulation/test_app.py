"""Smoke test: the Streamlit app imports and its main path runs headlessly."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "simulation" / "app.py"


def _all_text(at) -> str:
    return " ".join(m.value for m in at.markdown).lower()


def test_app_landing_page_renders():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert "colourless" in _all_text(at)


def test_app_runs_the_simulation_and_keeps_its_state():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception
    text = _all_text(at)
    for heading in ("the sound", "band levels", "the array", "the pulses", "the percept",
                    "stimulation level and learning"):
        assert heading in text
    assert "nc/phase" in text and "placeholder" in text
    # Moving the frame slider must not drop back to the landing page.
    frame = [s for s in at.slider if s.label == "Frame"][0]
    frame.set_value(1).run()
    assert not at.exception
    assert "the percept" in _all_text(at)
    # Another sound and ramp day
    at.selectbox[0].set_value("Pure Tone (440 Hz)").run()
    assert not at.exception
