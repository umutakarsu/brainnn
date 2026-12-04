"""True-vs-shuffled FiLM ablation under leave-one-subject-out.

The claim under test: conditioning the decoder on a per-trial neuromodulator
estimate carries information, rather than just adding capacity.

For each held-out subject the base transformer is trained exactly as in
``run_full_loso.py`` and then frozen. A FiLM head is fitted on its cached CLS
features under several conditions, each evaluated zero-shot on the held-out
subject:

    base        base model's own head, no conditioning
    head_only   FiLM head fitted with a constant neutral state
                (controls for simply retraining the head)
    true        fitted and evaluated with each trial's own state
    true>shuf   fitted with true states, evaluated with states permuted
                across trials (how much the fitted model relies on the pairing)
    shuf        fitted and evaluated with permuted states
                (same capacity, same state distribution, pairing broken)
    class_shuf  fitted and evaluated with states permuted *within class*
                (keeps any class information the state carries, breaks the
                trial-specific pairing)

Reading the result:
    true > shuf                the state carries usable information
    true ~ class_shuf > shuf   that information is class leakage: the estimator
                               is computed from the same epoch, and band power
                               differs between motor-imagery classes
    true > class_shuf          trial-specific state helps beyond class leakage

Writes checkpoints/film_ablation.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from brainnn.bci.datasets import load_all_bnci_subjects, stack_subjects
from brainnn.bci.models import EEGTransformer, EEGTransformerConfig
from brainnn.bci.neuromod_decoder import (
    NeuromodConditionedDecoder,
    fit_film_head,
    neuromod_features,
)
from brainnn.bci.training import TrainConfig, train_cross_subject

CONDITIONS = ["base", "head_only", "true", "true>shuf", "shuf", "class_shuf"]


def cls_features(model, X: np.ndarray, sids: np.ndarray | None, batch: int = 256) -> torch.Tensor:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i:i + batch]).float()
            sid = None if sids is None else torch.from_numpy(sids[i:i + batch]).long()
            out.append(model(x, subject_id=sid, return_features=True)[1])
    return torch.cat(out)


def permute(nm: torch.Tensor, rng: np.random.Generator, y: torch.Tensor | None = None) -> torch.Tensor:
    """Permute states across trials; within class if labels are given."""
    if y is None:
        return nm[torch.from_numpy(rng.permutation(len(nm)))]
    out = nm.clone()
    for c in y.unique():
        idx = (y == c).nonzero().squeeze(1)
        out[idx] = nm[idx[torch.from_numpy(rng.permutation(len(idx)))]]
    return out


def accuracy(decoder, feat, nm, y) -> float:
    with torch.no_grad():
        return float((decoder.condition(feat, nm)[0].argmax(-1) == y).float().mean())


def run_fold(recordings, held_out, train_cfg: TrainConfig, n_seeds: int, film_epochs: int) -> dict:
    train_recs = [r for r in recordings if r.subject_id != held_out.subject_id]
    train_X, train_y, train_sids = stack_subjects(train_recs)
    remap = {s: i for i, s in enumerate(sorted(set(train_sids.tolist())))}
    train_sids = np.array([remap[s] for s in train_sids], dtype=np.int64)

    base = EEGTransformer(EEGTransformerConfig(
        n_channels=train_X.shape[1], n_timepoints=train_X.shape[2],
        n_classes=int(train_y.max() + 1), n_subjects=len(remap),
    ))
    train_cross_subject(train_X, train_y, train_sids, held_out.X, held_out.y,
                        base, train_cfg, verbose=False)
    base.eval()

    feat_tr = cls_features(base, train_X, train_sids)
    feat_te = cls_features(base, held_out.X, None)  # zero-shot: no subject ID
    y_tr = torch.from_numpy(train_y).long()
    y_te = torch.from_numpy(held_out.y).long()
    nm_tr = neuromod_features(train_X)
    nm_te = neuromod_features(held_out.X)
    neutral_tr = torch.full_like(nm_tr, 0.5)
    neutral_te = torch.full_like(nm_te, 0.5)

    with torch.no_grad():
        base_acc = float((base.head(feat_te).argmax(-1) == y_te).float().mean())

    accs = {c: [] for c in CONDITIONS}
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 * held_out.subject_id + seed)

        def fitted(nm):
            torch.manual_seed(seed)
            dec = NeuromodConditionedDecoder(base)
            fit_film_head(dec, feat_tr, nm, y_tr, n_epochs=film_epochs, seed=seed)
            return dec

        accs["base"].append(base_acc)
        accs["head_only"].append(accuracy(fitted(neutral_tr), feat_te, neutral_te, y_te))

        dec_true = fitted(nm_tr)
        accs["true"].append(accuracy(dec_true, feat_te, nm_te, y_te))
        accs["true>shuf"].append(float(np.mean(
            [accuracy(dec_true, feat_te, permute(nm_te, rng), y_te) for _ in range(5)]
        )))

        dec_shuf = fitted(permute(nm_tr, rng))
        accs["shuf"].append(float(np.mean(
            [accuracy(dec_shuf, feat_te, permute(nm_te, rng), y_te) for _ in range(5)]
        )))

        dec_cls = fitted(permute(nm_tr, rng, y_tr))
        accs["class_shuf"].append(float(np.mean(
            [accuracy(dec_cls, feat_te, permute(nm_te, rng, y_te), y_te) for _ in range(5)]
        )))

    return {
        "subject": held_out.subject_id,
        "acc": {c: float(np.mean(v)) for c, v in accs.items()},
        "state_std_test": nm_te.std(0).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--epochs", type=int, default=12, help="base-model epochs (run_full_loso uses 12)")
    ap.add_argument("--film-epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "film_ablation.json")
    args = ap.parse_args()

    recordings = load_all_bnci_subjects(subject_ids=args.subjects, verbose=False)
    train_cfg = TrainConfig(n_epochs=args.epochs, batch_size=64, lr=3e-4)

    t0 = time.time()
    folds = []
    for held_out in recordings:
        fold = run_fold(recordings, held_out, train_cfg, args.seeds, args.film_epochs)
        folds.append(fold)
        print(f"subject {fold['subject']}: " +
              "  ".join(f"{c}={fold['acc'][c]:.3f}" for c in CONDITIONS), flush=True)

    mean = {c: float(np.mean([f["acc"][c] for f in folds])) for c in CONDITIONS}

    def paired(a: str, b: str) -> dict:
        d = np.array([f["acc"][a] - f["acc"][b] for f in folds])
        return {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                "folds_positive": int((d > 0).sum()), "n_folds": len(d)}

    summary = {
        "dataset": "BNCI2014_001",
        "protocol": "LOSO, frozen base transformer, FiLM head fitted on cached CLS features",
        "base_epochs": args.epochs, "film_epochs": args.film_epochs, "film_seeds": args.seeds,
        "state_features": ["ACh(1-var/2)", "NE(1-relative alpha)", "DA(const 0.5)",
                           "precision", "value_gate(const)"],
        "mean_acc": mean,
        "contrasts": {
            "true_vs_shuf": paired("true", "shuf"),
            "true_vs_class_shuf": paired("true", "class_shuf"),
            "class_shuf_vs_shuf": paired("class_shuf", "shuf"),
            "true_vs_head_only": paired("true", "head_only"),
        },
        "per_fold": folds,
        "total_time_s": time.time() - t0,
    }
    args.out.write_text(json.dumps(summary, indent=2))

    print("\nmean: " + "  ".join(f"{c}={mean[c]:.3f}" for c in CONDITIONS))
    for name, c in summary["contrasts"].items():
        print(f"{name}: {c['mean_diff']:+.3f} (sd {c['sd_diff']:.3f}, "
              f"{c['folds_positive']}/{c['n_folds']} folds positive)")
    print(f"saved {args.out}  ({summary['total_time_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
