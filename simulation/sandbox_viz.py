"""Sandbox visualization — static figures of one simulation run.

Usage:
    python simulation/sandbox_viz.py [output_dir]

Writes sandbox_results_1.png (stimulation and percept) and
sandbox_results_2.png (array, thresholds, ramp and learning curve).
"""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brainnn.calibration.neuroplasticity import (
    CI_WORD_SCORES_CHANG_2010,
    CI_WORD_SCORES_SLADEN_2017,
    NeuroplasticityController,
    fit_saturating_curve,
    saturating_curve,
)
from simulation.sandbox import SimulationSandbox

BAND_NAMES = ["Low (20-250 Hz)", "Mid (250-4000 Hz)", "High (4-20 kHz)"]
BAND_COLORS = ["#EF4444", "#10B981", "#3B82F6"]  # plot colours only, not percepts


def demo_audio(sr: int = 44100) -> np.ndarray:
    """One second with a tone in each band."""
    t = np.arange(sr) / sr
    audio = (0.4 * np.sin(2 * np.pi * 110 * t) + 0.35 * np.sin(2 * np.pi * 440 * t)
             + 0.25 * np.sin(2 * np.pi * 5000 * t))
    return audio / np.max(np.abs(audio))


def figure_stimulation(results: dict, sandbox: SimulationSandbox):
    res = results[14]
    t_ms = np.arange(len(res.band_levels)) * res.frame_ms
    working = np.isfinite(res.thresholds_uA)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("SynapseFlow sandbox — stimulation and predicted percept (simulation)",
                 fontsize=15, fontweight="bold")

    ax = axes[0, 0]
    for i, (name, color) in enumerate(zip(BAND_NAMES, BAND_COLORS)):
        ax.plot(t_ms, res.band_levels[:, i], color=color, lw=2, label=name)
    ax.set(xlabel="Time (ms)", ylabel="Band level", title="Audio band levels (not colours)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    frame = int(np.argmax(res.percept_brightness))
    trains = res.pulse_trains(frame)
    for b, color in enumerate(BAND_COLORS):
        members = np.where((res.electrode_band == b) & working)[0]
        e = members[np.argsort(res.thresholds_uA[members])[len(members) // 2]]
        tt, cur = trains[e].waveform()
        ax.plot(tt, cur, color=color, lw=1,
                label=f"electrode {e}: {trains[e].amplitude_uA:.0f} uA, "
                      f"{trains[e].charge_per_phase_nC:.1f} nC/phase")
    ax.set(xlabel="Time within frame (ms)", ylabel="Current (uA)",
           title=f"Biphasic pulse trains, frame {frame} "
                 f"({res.pulse_width_us:.0f} us/phase, {res.frequency_hz:.0f} Hz)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 2]
    for b, (name, color) in enumerate(zip(BAND_NAMES, BAND_COLORS)):
        m = (res.electrode_band == b) & working
        ax.plot(t_ms, res.phosphene_brightness[:, m].mean(axis=1), color=color, lw=2, label=name)
    ax.set(xlabel="Time (ms)", ylabel="Mean phosphene brightness (0-1)", ylim=(0, 1.05),
           title="Phosphene brightness (Dynaphos model)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    extent = res.array.field_extent_deg()
    for ax, day in zip(axes[1], [1, 7, 14]):
        r = results[day]
        f = int(np.argmax(r.percept_brightness))
        ax.imshow(r.render_percept(f, 160), cmap="gray", vmin=0, vmax=1, extent=extent)
        ax.set(xlabel="Horizontal position (deg)", ylabel="Vertical position (deg)",
               title=f"Predicted percept, ramp day {day}\n"
                     f"({r.range_fraction:.0%} of current range; ramp is illustrative)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def figure_array(results: dict, sandbox: SimulationSandbox):
    res = results[14]
    arr = res.array
    working = np.isfinite(res.thresholds_uA)
    rows, cols = sandbox.grid_shape
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("SynapseFlow sandbox — array, thresholds, ramp and learning (simulation)",
                 fontsize=15, fontweight="bold")

    ax = axes[0, 0]
    for b, (name, color) in enumerate(zip(BAND_NAMES, BAND_COLORS)):
        m = (res.electrode_band == b) & working
        ax.scatter(arr.x_deg[m], arr.y_deg[m], color=color, s=40, label=f"driven by {name}")
    ax.scatter(arr.x_deg[~working], arr.y_deg[~working], color="#9ca3af", marker="x",
               label="not working")
    ax.set(xlabel="Horizontal position (deg; negative = left)", ylabel="Vertical position (deg)",
           title="Phosphene locations of a 10 x 10 V1 array (retinotopic map)", aspect="equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    im = ax.imshow(np.where(working, res.thresholds_uA, np.nan).reshape(rows, cols),
                   cmap="viridis")
    ax.set(xlabel="Column (towards the periphery)", ylabel="Row",
           title="Phosphene threshold per electrode (uA; blank = not working)")
    plt.colorbar(im, ax=ax, label="uA")

    ax = axes[1, 0]
    schedule = NeuroplasticityController.default_schedule(14)
    ax.plot(list(schedule), list(schedule.values()), "o-", color="#10B981", lw=2)
    ax.set(xlabel="Ramp day", ylabel="Share of current range above threshold", ylim=(0, 1.1),
           title="Ramp of the usable current range (design placeholder, no source)")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    months = np.linspace(0, 12, 200)
    for points, label, color in [(CI_WORD_SCORES_SLADEN_2017, "Sladen 2017", "#6366F1"),
                                 (CI_WORD_SCORES_CHANG_2010, "Chang 2010", "#F59E0B")]:
        t, y = np.array(points).T
        start, plateau, tau = fit_saturating_curve(points)
        ax.plot(t, y, "o", color=color, label=f"{label} (cochlear implant)")
        ax.plot(months, saturating_curve(months, start, plateau, tau), ":", color=color,
                label=f"fit, tau = {tau:.2f} months")
    ax.set(xlabel="Months since activation", ylabel="CNC words correct (%)",
           title="Source of the learning time scale: cochlear-implant word scores")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def main(output_dir: str | Path = ".") -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sandbox = SimulationSandbox(seed=42)
    audio = demo_audio()
    results = {day: sandbox.run(audio, onboarding_day=day) for day in [1, 7, 14]}
    paths = []
    for i, make in enumerate([figure_stimulation, figure_array], start=1):
        fig = make(results, sandbox)
        path = out / f"sandbox_results_{i}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
        print(f"Saved: {path}")
    return paths


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
