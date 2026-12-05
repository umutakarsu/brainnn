"""State-conditioned decoding on the forward-model simulator.

Question: when a latent state really does modulate the EEG, does FiLM
conditioning on that state improve cross-subject decoding, how accurate must
the state estimate be, and would the repo's EEG-derived proxies
(``brainnn.bci.neuromod_decoder.neuromod_features``) have been enough?

This is a simulation of an assumption. The simulator's state effects are
modelling choices (see ``brainnn.eeg.forward_sim.StateEffects``); the result
says what follows if EEG behaved this way, not that it does.

Design
    For every (seed, state_effect) a fresh population of simulated subjects
    is split into training, validation (epoch selection only) and test
    subjects. The same seed gives the same subjects, labels, arousal
    trajectories and noise draws at every effect size, so effect sizes are
    compared on paired data. state_effect = 0 is the negative control: the
    arousal variable exists but changes nothing in the signal.

Conditions (each trains an EEGNet from scratch, jointly with its FiLM layers)
    none        plain EEGNet
    true        FiLM on the true arousal
    shuffled    FiLM on arousal permuted across trials (train and test):
                same capacity and input distribution, pairing broken
    noisy_r     FiLM on  r * arousal + sqrt(1 - r^2) * noise  (unit variance),
                i.e. an estimate whose correlation with the truth is r
    proxy       FiLM on the 5-dim output of neuromod_features (computed on
                the 250 Hz epochs exactly as on real data)
    true>shuf   the ``true`` model evaluated with permuted test states
                (no extra training)

Positive control (``--positive-control``): whenever arousal < 0 every label
is replaced by ``(label + 2) mod 4``. A state-blind model then cannot tell a
class from its partner, so its accuracy must fall; a model that reads the
state can undo the relabelling. It checks that the FiLM pathway can use a
state signal at all. It is artificial. (A first version swapped only the two
hand classes; that was uninformative because left vs right hand is barely
separable across simulated subjects to begin with.)

Writes checkpoints/synthetic_state_testbed.json.

Usage:
    python scripts/run_state_testbed.py --seeds 8 --effects 0 0.5 1 2 4
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from brainnn.decoder.eegnet import EEGNet
from brainnn.eeg.forward_sim import ForwardSimConfig, StateEffects, simulate_decoding_dataset

NOISE_LEVELS = (0.9, 0.7, 0.4)


class FiLMEEGNet(nn.Module):
    """EEGNet with FiLM layers after each block's batch norm.

    ``features * (1 + gamma(state)) + beta(state)`` per feature map; the last
    layer of each generator is zero-initialised, so the network starts as a
    plain EEGNet. With ``state_dim = 0`` it *is* a plain EEGNet.
    """

    def __init__(self, n_channels: int, n_classes: int, n_samples: int, state_dim: int = 0,
                 hidden: int = 32, dropout: float = 0.5, kernel_length: int = 64) -> None:
        super().__init__()
        self.net = EEGNet(n_channels=n_channels, n_classes=n_classes, n_samples=n_samples,
                          dropout=dropout, kernel_length=kernel_length)
        self.state_dim = state_dim
        if state_dim:
            c1 = self.net.bn2.num_features
            c2 = self.net.bn3.num_features
            self.film = nn.Sequential(nn.Linear(state_dim, hidden), nn.ELU(),
                                      nn.Linear(hidden, hidden), nn.ELU(),
                                      nn.Linear(hidden, 2 * (c1 + c2)))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
            self._split = (c1, c1, c2, c2)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        n = self.net
        x = x.unsqueeze(1)
        x = n.bn2(n.depthwise_conv(n.bn1(n.temporal_conv(x))))
        if self.state_dim:
            g1, b1, g2, b2 = (p[:, :, None, None] for p in self.film(state).split(self._split, dim=-1))
            x = x * (1 + g1) + b1
        x = n.drop1(n.pool1(F.elu(x)))
        x = n.bn3(n.sep_pointwise(n.sep_depthwise(x)))
        if self.state_dim:
            x = x * (1 + g2) + b2
        x = n.drop2(n.pool2(F.elu(x)))
        return n.fc(x.flatten(1))


def predict(model, X, s=None, batch: int = 512) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + batch], None if s is None else s[i:i + batch]).argmax(-1)
                          for i in range(0, len(X), batch)])


def accuracy(model, X, y, s=None) -> float:
    return float((predict(model, X, s) == y).float().mean())


def train(split: dict, states: dict | None, epochs: int, seed: int, extra_eval: dict | None = None) -> dict:
    """Train one model; pick the epoch on validation subjects; report test."""
    torch.manual_seed(seed)
    Xtr, ytr = split["train"]
    Xva, yva = split["val"]
    Xte, yte = split["test"]
    dim = 0 if states is None else states["train"].shape[1]
    model = FiLMEEGNet(Xtr.shape[1], int(ytr.max()) + 1, Xtr.shape[2], state_dim=dim)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    g = torch.Generator().manual_seed(seed)
    st = (lambda k: None) if states is None else (lambda k: states[k])
    best = {"val": -1.0}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = F.cross_entropy(model(Xtr[idx], None if states is None else states["train"][idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        val = accuracy(model, Xva, yva, st("val"))
        if val > best["val"]:   # test accuracy is recorded, never selected on
            hit = predict(model, Xte, st("test")) == yte
            best = {"val": val, "test": float(hit.float().mean()), "epoch": epoch + 1,
                    "hit": hit.numpy()}
            for name, s_alt in (extra_eval or {}).items():
                best[name] = accuracy(model, Xte, yte, s_alt)
    return best


def band_features(X: np.ndarray, sfreq: float) -> np.ndarray:
    """log band power per channel in five bands, (n, 22 * 5)."""
    P = np.abs(np.fft.rfft(X, axis=-1)) ** 2
    f = np.fft.rfftfreq(X.shape[-1], 1.0 / sfreq)
    bands = ((4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
    return np.log(np.stack([P[..., (f >= lo) & (f < hi)].mean(-1) for lo, hi in bands], -1) + 1e-12).reshape(len(X), -1)


def ridge_r2(Ftr, ttr, Fte, tte, lam: float = 10.0) -> float:
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
    A, B = (Ftr - mu) / sd, (Fte - mu) / sd
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ttr - ttr.mean()))
    pred = B @ w + ttr.mean()
    return float(1.0 - ((tte - pred) ** 2).sum() / ((tte - tte.mean()) ** 2).sum())


def run_job(job: dict) -> dict:
    from brainnn.bci.neuromod_decoder import neuromod_features

    torch.set_num_threads(job["threads"])
    seed, effect = job["seed"], job["effect"]
    n_tr, n_va, n_te = job["n_train"], job["n_val"], job["n_test"]
    t0 = time.time()
    cfg = ForwardSimConfig(seed=1000 + seed, state_effect=effect)
    data = simulate_decoding_dataset(cfg, subjects=n_tr + n_va + n_te, n_sessions=2,
                                     n_trials=job["trials"])
    ids = np.unique(data.subject)
    groups = {"train": ids[:n_tr], "val": ids[n_tr:n_tr + n_va], "test": ids[n_tr + n_va:]}
    mask = {k: np.isin(data.subject, v) for k, v in groups.items()}

    y = data.y.copy()
    if job["positive_control"]:
        # artificial: every label is relabelled (c -> c + 2 mod 4) when arousal < 0
        flip = data.state < 0
        y[flip] = (data.y[flip] + 2) % 4

    X125 = data.X[:, :, ::2]
    split = {k: (torch.from_numpy(X125[m].copy()), torch.from_numpy(y[m])) for k, m in mask.items()}

    rng = np.random.default_rng(5000 + seed)
    a_mu, a_sd = data.state[mask["train"]].mean(), data.state[mask["train"]].std()
    a = (data.state - a_mu) / a_sd                     # standardised with training statistics

    def as_states(v: np.ndarray) -> dict:
        v = v.reshape(len(v), -1).astype(np.float32)
        return {k: torch.from_numpy(v[m]) for k, m in mask.items()}

    def permuted(v: np.ndarray) -> np.ndarray:
        out = v.copy()
        for m in mask.values():
            idx = np.flatnonzero(m)
            out[idx] = v[rng.permutation(idx)]
        return out

    prox = neuromod_features(data.X).numpy()           # (n, 5) on the 250 Hz epochs
    p_mu, p_sd = prox[mask["train"]].mean(0), prox[mask["train"]].std(0)
    prox_z = (prox - p_mu) / np.where(p_sd > 1e-8, p_sd, 1.0)

    conditions: dict[str, dict | None] = {"none": None, "true": as_states(a),
                                          "shuffled": as_states(permuted(a))}
    for r in NOISE_LEVELS:
        conditions[f"noisy_{r}"] = as_states(r * a + np.sqrt(1 - r ** 2) * rng.standard_normal(len(a)))
    conditions["proxy"] = as_states(prox_z)
    if job["conditions"]:
        conditions = {k: v for k, v in conditions.items() if k in job["conditions"]}

    res = {"seed": seed, "effect": effect, "positive_control": job["positive_control"], "acc": {}, "epoch": {},
           "by_state": {}}
    for name, states in conditions.items():
        extra = {"true>shuf": as_states(permuted(a))["test"]} if name == "true" else None
        out = train(split, states, job["epochs"], seed, extra)
        res["acc"][name] = out["test"]
        res["epoch"][name] = out["epoch"]
        if name in ("none", "true"):
            # accuracy in the lowest and highest third of true test-set arousal
            a_te = data.state[mask["test"]]
            lo, hi = np.quantile(a_te, [1 / 3, 2 / 3])
            res["by_state"][name] = {"low": float(out["hit"][a_te <= lo].mean()),
                                     "high": float(out["hit"][a_te >= hi].mean())}
        if extra:
            res["acc"]["true>shuf"] = out["true>shuf"]

    # --- how visible is the state? ------------------------------------
    te, tr = mask["test"], mask["train"]
    diag = {}
    for i, nm in enumerate(("ach_var", "ne_alpha", "da_const", "precision", "value_gate")):
        diag[f"corr_{nm}"] = (float(np.corrcoef(prox[te, i], data.state[te])[0, 1])
                              if prox[te, i].std() > 1e-8 else 0.0)
    keep = p_sd > 1e-8
    diag["proxy_r2"] = ridge_r2(prox[tr][:, keep], data.state[tr], prox[te][:, keep], data.state[te], lam=1e-3)
    Fb = band_features(data.X, data.sfreq)
    diag["bandpower_r2"] = ridge_r2(Fb[tr], data.state[tr], Fb[te], data.state[te])
    # within-subject: is trial-to-trial state visible once subject means are removed?
    def demean(v):
        out = np.array(v, dtype=float)
        for s in ids:
            m = data.subject == s
            out[m] -= out[m].mean(0)
        return out
    diag["bandpower_r2_within_subject"] = ridge_r2(demean(Fb)[tr], demean(data.state)[tr],
                                                   demean(Fb)[te], demean(data.state)[te])
    diag["proxy_r2_within_subject"] = ridge_r2(demean(prox)[tr][:, keep], demean(data.state)[tr],
                                               demean(prox)[te][:, keep], demean(data.state)[te], lam=1e-3)
    res["diag"] = diag
    res["time_s"] = time.time() - t0
    return res


def ci95(x: np.ndarray) -> tuple[float, float, float]:
    """Mean and t-based 95% confidence interval across seeds."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    m = float(x.mean())
    if len(x) < 2:
        return m, float("nan"), float("nan")
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def summarise(rows: list[dict]) -> dict:
    out = {}
    for effect in sorted({r["effect"] for r in rows}):
        rs = sorted([r for r in rows if r["effect"] == effect], key=lambda r: r["seed"])
        block = {"n_seeds": len(rs), "accuracy": {}, "gain_over_none": {}, "diag": {}}
        base = np.array([r["acc"]["none"] for r in rs]) if "none" in rs[0]["acc"] else None
        for cond in rs[0]["acc"]:
            if any(cond not in r["acc"] for r in rs):
                continue
            v = np.array([r["acc"][cond] for r in rs])
            block["accuracy"][cond] = dict(zip(("mean", "lo", "hi"), ci95(v)))
            if base is not None and cond != "none":
                block["gain_over_none"][cond] = dict(zip(("mean", "lo", "hi"), ci95(v - base)))
        if "true" in rs[0]["acc"] and "shuffled" in rs[0]["acc"]:
            d = np.array([r["acc"]["true"] - r["acc"]["shuffled"] for r in rs])
            block["true_minus_shuffled"] = dict(zip(("mean", "lo", "hi"), ci95(d)))
        for k in rs[0]["diag"]:
            block["diag"][k] = float(np.mean([r["diag"][k] for r in rs]))
        block["accuracy_by_state_third"] = {
            c: {t: float(np.mean([r["by_state"][c][t] for r in rs])) for t in ("low", "high")}
            for c in rs[0].get("by_state", {}) if all(c in r.get("by_state", {}) for r in rs)}
        out[str(effect)] = block
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--effects", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--trials", type=int, default=100, help="trials per session")
    ap.add_argument("--n-train", type=int, default=8)
    ap.add_argument("--n-val", type=int, default=2)
    ap.add_argument("--n-test", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--positive-control", action="store_true")
    ap.add_argument("--merge", action="store_true",
                    help="add the requested conditions to runs already in --out")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "synthetic_state_testbed.json")
    args = ap.parse_args()

    jobs = [dict(seed=s, effect=e, epochs=args.epochs, trials=args.trials, n_train=args.n_train,
                 n_val=args.n_val, n_test=args.n_test, threads=args.threads,
                 conditions=args.conditions, positive_control=args.positive_control)
            for s in range(args.seeds) for e in args.effects]
    t0 = time.time()
    # Finished jobs are appended to a .partial file so an interrupted run can
    # be resumed with the same arguments.
    partial = args.out.with_suffix(".partial.jsonl")
    tag = json.dumps([args.epochs, args.trials, args.n_train, args.n_val, args.n_test,
                      args.conditions, args.positive_control])
    rows = []
    if partial.exists():
        rows = [r for r in map(json.loads, partial.read_text().splitlines()) if r.pop("_tag") == tag]
        done = {(r["seed"], r["effect"]) for r in rows}
        jobs = [j for j in jobs if (j["seed"], j["effect"]) not in done]
        print(f"resuming: {len(rows)} jobs on file, {len(jobs)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run_job, jobs):
            rows.append(r)
            with partial.open("a") as fh:
                fh.write(json.dumps({**r, "_tag": tag}) + "\n")
            print(f"seed {r['seed']} effect {r['effect']:<4} "
                  + " ".join(f"{k}={v:.3f}" for k, v in r["acc"].items())
                  + f"  ({r['time_s']:.0f}s)", flush=True)

    key = "positive_control" if args.positive_control else "sweep"
    result = json.loads(args.out.read_text()) if args.out.exists() else {}
    if args.merge and key in result:
        # add conditions to runs already on file (same seed and effect size =>
        # same simulated data, so the stored baselines stay valid)
        new = {(r["seed"], r["effect"]): r for r in rows}
        rows = result[key]["runs"]
        for r in rows:
            extra = new.pop((r["seed"], r["effect"]), None)
            if extra:
                r["acc"].update(extra["acc"])
                r["epoch"].update(extra["epoch"])
                r.setdefault("by_state", {}).update(extra["by_state"])
        assert not new, f"--merge: no stored run for {sorted(new)}"
    result[key] = {
        "summary": summarise(rows), "runs": rows,
        "protocol": {
            "seeds": args.seeds, "epochs": args.epochs, "trials_per_session": args.trials,
            "subjects": {"train": args.n_train, "val": args.n_val, "test": args.n_test},
            "model": "EEGNet-8,2 (125 Hz, kernel 64, dropout 0.5) + FiLM after both blocks",
            "state_effects_at_1": asdict(StateEffects()),
            "ci": "t-based 95% across seeds; gains are paired within seed",
        },
        "total_time_s": time.time() - t0,
    }
    result["caveat"] = ("Simulation of an assumption: the state effects are modelling choices, "
                        "not measurements. Results hold for this simulator, not for the brain.")
    args.out.write_text(json.dumps(result, indent=2))
    partial.unlink(missing_ok=True)

    print(f"\n[{key}] accuracy, mean over {args.seeds} seeds [95% CI]; gain = paired difference vs none")
    for effect, b in result[key]["summary"].items():
        print(f"\nstate_effect = {effect}   (bandpower R2 {b['diag']['bandpower_r2']:.2f}, "
              f"proxy R2 {b['diag']['proxy_r2']:.2f})")
        for cond, a in b["accuracy"].items():
            gain = b["gain_over_none"].get(cond)
            gtxt = f"   gain {100 * gain['mean']:+5.1f} [{100 * gain['lo']:+5.1f}, {100 * gain['hi']:+5.1f}]" if gain else ""
            print(f"  {cond:10s} {100 * a['mean']:5.1f} [{100 * a['lo']:5.1f}, {100 * a['hi']:5.1f}]{gtxt}")
    print(f"\n({(time.time() - t0) / 60:.1f} min) -> {args.out}")


if __name__ == "__main__":
    main()
