"""EEGNet leave-one-subject-out baseline, with and without Euclidean alignment.

A reference point for the cross-subject transformer in ``run_full_loso.py``:
a compact CNN (Lawhern et al. 2018) under a stricter protocol.

Protocol
    - Validation is subject-held-out: one training subject is set aside per
      fold and used only to pick the epoch to evaluate. No test labels are
      used for model selection.
    - Euclidean alignment (He & Wu 2020) whitens each subject's trials by the
      inverse square root of that subject's mean spatial covariance. It needs
      no labels, but for the held-out subject it uses that subject's own
      unlabelled trials, so the EA rows are transductive, not strictly
      zero-shot. That is the usual convention and is stated here on purpose.

    - Epochs are decimated 250 -> 125 Hz (the data is already band-limited to
      4-40 Hz) to keep the run practical on CPU.

Writes checkpoints/eegnet_loso.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from brainnn.bci.datasets import load_all_bnci_subjects
from brainnn.decoder.eegnet import EEGNet


def euclidean_align(X: np.ndarray) -> np.ndarray:
    """Whiten one subject's trials (n, channels, time) by their mean covariance."""
    X = X.astype(np.float64)
    R = np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])
    w, V = np.linalg.eigh(R)
    R_inv_sqrt = (V / np.sqrt(np.maximum(w, 1e-12))) @ V.T
    return np.einsum("cd,ndt->nct", R_inv_sqrt, X).astype(np.float32)


def accuracy(model, X: torch.Tensor, y: torch.Tensor, batch: int = 512) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            correct += (model(X[i:i + batch]).argmax(-1) == y[i:i + batch]).sum().item()
    return correct / len(X)


def run_fold(data: dict, held_out: int, val_subject: int, epochs: int, seed: int) -> dict:
    torch.manual_seed(seed)
    train_ids = [s for s in data if s not in (held_out, val_subject)]
    Xtr = torch.from_numpy(np.concatenate([data[s][0] for s in train_ids]))
    ytr = torch.from_numpy(np.concatenate([data[s][1] for s in train_ids]))
    Xva, yva = (torch.from_numpy(a) for a in data[val_subject])
    Xte, yte = (torch.from_numpy(a) for a in data[held_out])

    model = EEGNet(n_channels=Xtr.shape[1], n_classes=int(ytr.max()) + 1,
                   n_samples=Xtr.shape[2], dropout=0.5, kernel_length=64)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    g = torch.Generator().manual_seed(seed)

    best = {"val": -1.0, "test": 0.0, "epoch": 0}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            optim.zero_grad()
            loss.backward()
            optim.step()
        sched.step()
        val = accuracy(model, Xva, yva)
        if val > best["val"]:  # test accuracy is recorded, never selected on
            best = {"val": val, "test": accuracy(model, Xte, yte), "epoch": epoch + 1}
    return best


def run_held_out(job: tuple) -> dict:
    """One held-out subject, both conditions. Runs in a worker process."""
    raw, aligned, held_out, val_subject, epochs, seeds = job
    torch.set_num_threads(2)
    row = {"subject": held_out, "val_subject": val_subject}
    for name, data in (("no_ea", raw), ("ea", aligned)):
        runs = [run_fold(data, held_out, val_subject, epochs, seed) for seed in range(seeds)]
        row[name] = float(np.mean([r["test"] for r in runs]))
        row[name + "_epochs"] = [r["epoch"] for r in runs]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "eegnet_loso.json")
    args = ap.parse_args()

    recs = load_all_bnci_subjects(subject_ids=args.subjects, verbose=False)
    raw = {r.subject_id: (r.X[:, :, ::2].astype(np.float32), r.y) for r in recs}
    aligned = {s: (euclidean_align(X), y) for s, (X, y) in raw.items()}
    ids = sorted(raw)

    t0 = time.time()
    jobs = [(raw, aligned, held_out, ids[(k + 1) % len(ids)], args.epochs, args.seeds)
            for k, held_out in enumerate(ids)]
    per_fold = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(run_held_out, jobs):
            per_fold.append(row)
            print(f"subject {row['subject']}: no_ea={row['no_ea']:.3f}  ea={row['ea']:.3f}  "
                  f"(val subject {row['val_subject']}, "
                  f"epochs {row['no_ea_epochs']} / {row['ea_epochs']})", flush=True)

    summary = {
        "dataset": "BNCI2014_001", "model": "EEGNet-8,2 (125 Hz input, kernel 64, dropout 0.5)",
        "protocol": "LOSO; one training subject held out for epoch selection; "
                    "EA uses the held-out subject's unlabelled trials",
        "epochs": args.epochs, "seeds": args.seeds,
        "mean": {n: float(np.mean([f[n] for f in per_fold])) for n in ("no_ea", "ea")},
        "std": {n: float(np.std([f[n] for f in per_fold])) for n in ("no_ea", "ea")},
        "per_fold": per_fold, "total_time_s": time.time() - t0,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"\nmean: no_ea={summary['mean']['no_ea']:.3f}  ea={summary['mean']['ea']:.3f}  "
          f"({summary['total_time_s'] / 60:.1f} min) -> {args.out}")


if __name__ == "__main__":
    main()
