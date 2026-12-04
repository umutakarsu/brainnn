"""Positive control for ``run_pupil_film_ablation.py``: can it see a state effect at all?

A null on real data only means something if the same pipeline finds an effect
that is known to be there. This script writes synthetic "subjects" in the
prepared-file format and runs the unchanged ablation on them. The synthetic
state acts on the class signal in the two ways an arousal signal plausibly
could:

    nuisance  10 Hz power follows the state strongly and the class weakly, so
              knowing the state lets the decoder subtract state-driven variance
    gain      the 20 Hz class difference is larger when the state is high

The state itself carries no class information (pupil-only accuracy is chance),
so the expected pattern is true > shuf = class_shuf = const = none, and the
``true`` model should collapse when its test states are shuffled.

    python scripts/pupil_film_positive_control.py --strength 1.0
    python scripts/pupil_film_positive_control.py --strength 0.0   # negative control
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = ["Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1",
            "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2"]


def write_subject(path: Path, seed: int, strength: float) -> None:
    rng = np.random.default_rng(seed)
    n_seq, n_ch, n_t = 162, len(CHANNELS), 250
    t = np.arange(n_t) / 125.0
    task = np.tile(np.r_[np.zeros(3), np.ones(12), np.zeros(3)], 9).astype(np.int64)   # block layout of ds003838
    z = rng.standard_normal(n_seq)
    # sources mix into channels the same way in everyone, up to a small individual perturbation
    mix = (np.random.default_rng(999).standard_normal((n_ch, n_ch)) * 0.3 + np.eye(n_ch)
           + 0.05 * rng.standard_normal((n_ch, n_ch)))
    X, seq = [], []
    for i in range(n_seq):
        sign = 1.0 if task[i] else -1.0
        g = np.tanh(z[i]) * strength
        for _ in range(2):
            src = rng.standard_normal((n_ch, n_t))
            src[2] += (1.0 + 0.6 * g + 0.12 * sign) * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))
            src[0] += (1.0 + 0.08 * sign * (1 + 0.8 * g)) * np.sin(2 * np.pi * 20 * t + rng.uniform(0, 2 * np.pi))
            X.append((mix @ src).astype(np.float32))
            seq.append(i)
    level = np.stack([40 + 3 * z, 41 + 3 * z], 1)[:, :, None].repeat(2, 2) + rng.normal(0, 0.1, (n_seq, 2, 2))
    level[rng.random(n_seq) < 0.03] = np.nan                # a few sequences without usable pupil data
    power = {f"base_{k}": (rng.random((n_seq, n_ch)) + 0.1).astype(np.float32) for k in ("alpha", "theta", "broad")}
    np.savez_compressed(
        path, X=np.stack(X), seq_of_epoch=np.array(seq), digit_of_epoch=np.tile([4, 5], n_seq),
        task=task, length=rng.choice([5, 9, 13], n_seq), n_correct=np.zeros(n_seq, np.int64),
        seq_onset_s=np.arange(n_seq) * 30.0, pupil_level=level, pupil_valid=np.ones((n_seq, 2, 2)),
        channels=np.array(CHANNELS), sfreq=125.0, **power)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--strength", type=float, default=1.0, help="0 removes the state dependence")
    ap.add_argument("--subjects", type=int, default=30)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "pupil_film_positive_control.json")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        for s in range(args.subjects):
            write_subject(Path(tmp) / f"sub-{s:03d}.npz", s, args.strength)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_pupil_film_ablation.py"),
                        "--data", tmp, "--folds", str(args.folds), "--val-subjects", "4",
                        "--epochs", str(args.epochs), "--seeds", str(args.seeds),
                        "--workers", str(args.workers), "--out", str(args.out)], check=True)


if __name__ == "__main__":
    main()
