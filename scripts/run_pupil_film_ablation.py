"""Does conditioning an EEG decoder on measured arousal (pupil size) help?

The first conditioning ablation (``run_film_ablation.py``) was a null that did
not test the idea: the "state" was computed from the same EEG epoch the
decoder saw, the backbone was frozen, and the dataset had no measured state.
This script removes all three limits on OpenNeuro ds003838 (Pavlov et al.
2022; prepared by ``prepare_ds003838.py``):

    task     memory vs passive listening (same spoken digits), decoded from 2 s
             EEG epochs locked to digits 4 and 5 of each sequence
    state    tonic pupil diameter in the 2 s before the first digit, z-scored
             within subject, plus a missing-data flag. It is measured by a
             separate device and ends 6 s before the decoded EEG starts.
    model    EEGNet with a FiLM layer on its block-2 feature maps, trained
             end to end (``brainnn.bci.film_eegnet``)
    protocol k-fold over subjects; a fixed set of training subjects is held
             out to choose the stopping epoch; test labels are never used for
             selection. EEG is Euclidean-aligned per subject (transductive,
             label-free), and the pupil z-score uses the same convention.

Conditions (each one trained from the same initialisation):

    none        plain EEGNet
    const       FiLM with a constant state (capacity / retraining control)
    true        FiLM with each sequence's own pupil state
    true>shuf   the ``true`` model evaluated with test states permuted
    shuf        FiLM trained and evaluated with states permuted across
                sequences within subject (pairing broken, marginals kept)
    class_shuf  FiLM trained and evaluated with states permuted within subject
                AND within class (keeps whatever class information the pupil
                carries, breaks the sequence-specific pairing)
    concat      state appended to the classifier input instead of FiLM

Leakage. Memory and control sequences are blocked and announced before the
baseline, so pre-trial pupil can differ between classes through anticipation.
That is measured directly (pupil-only classifier, per-subject AUC) and is what
``class_shuf`` controls for:

    true > shuf                the pupil state carries usable information
    true ~ class_shuf > shuf   that information is the class label leaking
    true > class_shuf          sequence-specific state helps beyond the label

Writes checkpoints/pupil_film_ablation.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from brainnn.bci.ds003838 import band_power
from brainnn.bci.film_eegnet import FiLMEEGNet
from brainnn.bci.pupil import permute_states, state_vector, zscore_within_subject

warnings.filterwarnings("ignore", message="Using padding='same'")

TRAINED = ["none", "const", "true", "shuf", "class_shuf", "concat"]
CONDITIONS = ["none", "const", "true", "true>shuf", "shuf", "class_shuf", "concat"]
CONTRASTS = [("true", "shuf"), ("true", "class_shuf"), ("class_shuf", "shuf"), ("true", "const"),
             ("true", "none"), ("const", "none"), ("concat", "none"), ("true", "true>shuf")]
POSTERIOR = ["O1", "Oz", "O2", "PO3", "POz", "PO4", "PO7", "PO8", "P3", "Pz", "P4", "P1", "P2"]
FRONTAL = ["Fz", "F1", "F2", "AFz", "FC1", "FC2"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def robust_euclidean_align(X: np.ndarray, clip: float = 8.0, trim: float = 0.1) -> np.ndarray:
    """Euclidean alignment (He & Wu 2020) that tolerates artefacts and bad channels.

    The data are not artefact-cleaned, so the reference covariance is estimated
    from the (1 - trim) fraction of epochs with the smallest peak amplitude,
    near-null directions are dropped instead of amplified, and the whitened
    signal is clipped at +-``clip`` standard deviations.
    """
    X = X.astype(np.float64)
    amp = np.abs(X).max(axis=(1, 2))
    keep = amp <= np.quantile(amp, 1.0 - trim)
    R = np.einsum("nct,ndt->cd", X[keep], X[keep]) / (keep.sum() * X.shape[2])
    w, V = np.linalg.eigh(R)
    inv = np.where(w > 1e-6 * w.max(), 1.0 / np.sqrt(np.maximum(w, 1e-300)), 0.0)
    W = (V * inv) @ V.T
    return np.clip(np.einsum("cd,ndt->nct", W, X), -clip, clip).astype(np.float32)


def pupil_z(level: np.ndarray, detector: int = 0, outlier_z: float = 5.0) -> np.ndarray:
    """Per-sequence tonic pupil z-score from the [sequence, eye, detector] levels.

    Each eye is standardised on its own (robustly, then values beyond
    ``outlier_z`` are discarded as tracking failures), the available eyes are
    averaged, and the result is standardised again.
    """
    eyes = []
    for eye in range(level.shape[1]):
        z = zscore_within_subject(level[:, eye, detector], robust=True)
        z[np.abs(z) > outlier_z] = np.nan
        eyes.append(zscore_within_subject(np.where(np.isfinite(z), level[:, eye, detector], np.nan)))
    eyes = np.stack(eyes, axis=1)
    both_missing = ~np.isfinite(eyes).any(axis=1)
    mean = np.where(both_missing, np.nan, np.nanmean(np.where(both_missing[:, None], 0.0, eyes), axis=1))
    return zscore_within_subject(mean)


def load_subject(path: Path, n_channels: int, join_epochs: bool = False) -> tuple[np.ndarray, dict]:
    d = np.load(path, allow_pickle=False)
    seq = d["seq_of_epoch"]
    X = d["X"][:, :n_channels]
    if join_epochs:
        # one 4 s input per sequence: the digit-4 and digit-5 epochs side by side
        X = np.stack([np.concatenate(list(X[seq == i]), axis=1) for i in range(len(d["task"]))])
    z = pupil_z(d["pupil_level"])
    seq = d["seq_of_epoch"]
    channels = [str(c) for c in d["channels"]]
    # posterior alpha power of the decoded epochs themselves (average reference), per sequence
    raw = d["X"] - d["X"].mean(axis=1, keepdims=True)
    post = [channels.index(c) for c in POSTERIOR if c in channels]
    ep_alpha = np.array([np.log(band_power(x[post], float(d["sfreq"]), (8.0, 12.0))).mean() for x in raw])
    ep_alpha = np.array([ep_alpha[seq == i].mean() for i in range(len(d["task"]))])
    # the first 32 channels of this cap are the standard 32-channel 10-20 layout
    return robust_euclidean_align(X), {
        "epoch_alpha": ep_alpha,
        "y": (d["task"] if join_epochs else d["task"][seq]).astype(np.int64),
        "seq": np.arange(len(d["task"])) if join_epochs else seq,
        "task": d["task"].astype(np.int64),
        "length": d["length"],
        "z": z,
        "state_seq": state_vector(z),
        "n_correct": d["n_correct"].astype(float),
        "base_alpha": d["base_alpha"], "base_theta": d["base_theta"], "base_broad": d["base_broad"],
        "channels": channels,
        "seq_onset_s": d["seq_onset_s"],
    }


_CACHE: dict = {}


def load_all(data_dir: Path, subjects: list[str], n_channels: int, join_epochs: bool = False) -> tuple[dict, np.ndarray]:
    """Per-subject metadata and one memory-mapped array holding every aligned epoch.

    The aligned EEG is written once to ``<data_dir>/_cache_*/X.npy`` and opened
    read-only by every worker, so the workers share one copy through the page
    cache instead of each holding (and copying) the whole dataset in RAM.
    ``meta[s]["rows"]`` is the (start, stop) row range of subject ``s``.
    """
    tag = hashlib.sha1(" ".join(subjects).encode()).hexdigest()[:10]
    cache = data_dir / f"_cache_{n_channels}ch{'_join' if join_epochs else ''}_{tag}"
    key = str(cache)
    if key in _CACHE:
        return _CACHE[key]
    if not (cache / "meta.pkl").exists():
        cache.mkdir(parents=True, exist_ok=True)
        meta, out, lo = {}, None, 0
        counts = {}
        for s in subjects:
            with np.load(data_dir / f"sub-{s}.npz") as d:
                counts[s] = len(d["task"]) if join_epochs else len(d["seq_of_epoch"])
        for s in subjects:
            X, meta[s] = load_subject(data_dir / f"sub-{s}.npz", n_channels, join_epochs)
            if out is None:
                out = np.lib.format.open_memmap(cache / "X.npy", mode="w+", dtype=np.float32,
                                                shape=(sum(counts.values()),) + X.shape[1:])
            out[lo:lo + len(X)] = X
            meta[s]["rows"] = (lo, lo + len(X))
            lo += len(X)
        out.flush()
        del out
        with (cache / "meta.pkl").open("wb") as fh:
            pickle.dump(meta, fh)
    with (cache / "meta.pkl").open("rb") as fh:
        meta = pickle.load(fh)
    _CACHE[key] = (meta, np.load(cache / "X.npy", mmap_mode="r"))
    return _CACHE[key]


class EpochRows:
    """A set of rows of the shared epoch array, materialised one batch at a time."""

    def __init__(self, array: np.ndarray, rows: np.ndarray) -> None:
        self.array, self.rows = array, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k) -> torch.Tensor:
        k = k.numpy() if isinstance(k, torch.Tensor) else k
        return torch.from_numpy(np.ascontiguousarray(self.array[self.rows[k]]))


def make_folds(subjects: list[str], k: int, n_val: int, seed: int = 0) -> list[dict]:
    """k folds over subjects; validation subjects come from the next fold."""
    order = list(np.random.default_rng(seed).permutation(subjects))
    parts = [order[i::k] for i in range(k)]
    folds = []
    for i in range(k):
        val = parts[(i + 1) % k][:n_val]
        train = [s for j, p in enumerate(parts) if j != i for s in p if s not in val]
        folds.append({"fold": i, "test": sorted(parts[i]), "val": sorted(val), "train": sorted(train)})
    return folds


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def balanced_accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]))


def stack(data: dict, subjects: list[str], state_of: dict, array: np.ndarray) -> tuple:
    X = EpochRows(array, np.concatenate([np.arange(*data[s]["rows"]) for s in subjects]))
    y = torch.from_numpy(np.concatenate([data[s]["y"] for s in subjects]))
    S = torch.from_numpy(np.concatenate([state_of[s][data[s]["seq"]] for s in subjects]))
    sid = np.concatenate([np.full(len(data[s]["y"]), i) for i, s in enumerate(subjects)])
    return X, y, S, sid


def predict(model, X, S, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(X[i:i + batch], S[i:i + batch]).argmax(-1))
    return torch.cat(out).numpy()


def per_subject_bacc(model, X, y, S, sid) -> np.ndarray:
    pred, yy = predict(model, X, S), y.numpy()
    return np.array([balanced_accuracy(pred[sid == i], yy[sid == i]) for i in np.unique(sid)])


def shuffled_states(data: dict, subjects: list[str], rng, within_class: bool) -> dict:
    """Permute sequence-level states within each subject (optionally within class)."""
    return {s: permute_states(data[s]["state_seq"], rng,
                              labels=data[s]["task"] if within_class else None) for s in subjects}


def train_one(mode: str, train, val, n_ch: int, n_t: int, epochs: int, seed: int) -> tuple:
    """Train one model; return (best state dict, best val balanced acc, best epoch)."""
    Xtr, ytr, Str, _ = train
    Xva, yva, Sva, sva = val
    torch.manual_seed(seed)
    model = FiLMEEGNet(n_ch, 2, n_t, state_dim=Str.shape[1], mode=mode, dropout=0.5, kernel_length=64)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    counts = torch.bincount(ytr, minlength=2).float()
    weight = counts.sum() / (2 * counts)          # classes are 2:1, weight them equally
    g = torch.Generator().manual_seed(seed)
    best = (None, -1.0, 0)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = F.cross_entropy(model(Xtr[idx], Str[idx]), ytr[idx], weight=weight)
            optim.zero_grad()
            loss.backward()
            optim.step()
        sched.step()
        v = float(per_subject_bacc(model, Xva, yva, Sva, sva).mean())
        if v > best[1]:
            best = (copy.deepcopy(model.state_dict()), v, epoch + 1)
    model.load_state_dict(best[0])
    return model, best[1], best[2]


def run_job(job: tuple) -> dict:
    """One (fold, seed, condition): train one model. Runs in a worker process."""
    data_dir, subjects, fold, seed, cond, epochs, threads, n_eval_perm, n_channels, join = job
    torch.set_num_threads(threads)
    data, array = load_all(Path(data_dir), subjects, n_channels, join)
    tr, va, te = fold["train"], fold["val"], fold["test"]
    every = tr + va + te
    n_ch, n_t = array.shape[1:]
    rng = np.random.default_rng([fold["fold"], seed, TRAINED.index(cond)])

    if cond == "const":
        st = {s: np.zeros_like(data[s]["state_seq"]) for s in every}
    elif cond in ("shuf", "class_shuf"):
        st = shuffled_states(data, every, rng, within_class=(cond == "class_shuf"))
    else:
        st = {s: data[s]["state_seq"] for s in every}
    mode = {"none": "none", "concat": "concat"}.get(cond, "film")

    t0 = time.time()
    model, v, ep = train_one(mode, stack(data, tr, st, array), stack(data, va, st, array), n_ch, n_t, epochs, seed)
    out = {"fold": fold["fold"], "seed": seed, "cond": cond, "test_subjects": te, "acc": {}, "val": v, "epoch": ep}

    def permuted_test_acc(within_class: bool) -> list:
        """Average over fresh permutations of the test subjects' states."""
        accs = [per_subject_bacc(model, *stack(data, te, shuffled_states(data, te, rng, within_class), array))
                for _ in range(n_eval_perm)]
        return np.mean(accs, axis=0).tolist()

    if cond in ("shuf", "class_shuf"):
        out["acc"][cond] = permuted_test_acc(cond == "class_shuf")
    else:
        Xte, yte, Ste, ste = stack(data, te, st, array)
        out["acc"][cond] = per_subject_bacc(model, Xte, yte, Ste, ste).tolist()
    if cond == "true":
        out["acc"]["true>shuf"] = permuted_test_acc(False)
        with torch.no_grad():
            gamma, beta = model.film_params(Ste)
        # how much the fitted FiLM actually varies with the state
        out["film_gamma_sd"] = float(gamma.std(0).mean())
        out["film_beta_sd"] = float(beta.std(0).mean())
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------
# Leakage and sanity analyses (no neural network involved)
# ---------------------------------------------------------------------------

def auc(score: np.ndarray, label: np.ndarray) -> float:
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = int((label == 1).sum()), int((label == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((stats.rankdata(score)[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mean_ci(x, level: float = 0.95) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], dtype=float)
    n = len(x)
    if n < 2:
        return {"mean": float(x.mean()) if n else float("nan"), "n": n}
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    t = x.mean() / se if se > 0 else float("nan")
    return {"mean": float(x.mean()), "ci_low": float(x.mean() - h), "ci_high": float(x.mean() + h),
            "sd": float(x.std(ddof=1)), "n": n, "t": float(t),
            "p": float(2 * stats.t.sf(abs(t), n - 1)) if np.isfinite(t) else float("nan"),
            # smallest true mean difference detectable with 80 % power, two-sided alpha .05
            "mde_80": float((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.8, n - 1)) * se)}


def logistic_fit(X: np.ndarray, y: np.ndarray, steps: int = 500) -> np.ndarray:
    """Class-balanced logistic regression by Newton steps (tiny, no sklearn needed)."""
    A = np.c_[X, np.ones(len(X))]
    w_s = np.where(y == 1, 0.5 / max((y == 1).mean(), 1e-9), 0.5 / max((y == 0).mean(), 1e-9))
    w = np.zeros(A.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ w))
        grad = A.T @ (w_s * (p - y)) / len(y)
        H = (A * (w_s * p * (1 - p))[:, None]).T @ A / len(y) + 1e-6 * np.eye(A.shape[1])
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def pupil_features(d: dict, kind: str) -> np.ndarray:
    """Pupil-only classifier inputs: the state as given, or simple nonlinear expansions of it."""
    z, m = d["state_seq"][:, 0].astype(float), d["state_seq"][:, 1].astype(float)
    if kind == "linear":
        return np.c_[z, m]
    if kind == "quadratic":
        return np.c_[z, z ** 2, m]
    edges = [-1.5, -0.75, -0.25, 0.25, 0.75, 1.5]                 # "binned"
    return np.c_[np.eye(len(edges) + 1)[np.digitize(z, edges)][:, 1:], m]


def pupil_only(data: dict, folds: list[dict]) -> dict:
    """How well does the pre-trial pupil state alone predict the class label?

    A linear read-out can miss a leak that a FiLM generator (an MLP) can use,
    so the same cross-subject test is repeated with quadratic and binned
    versions of the state. The class-conditional spread of the state is
    reported as well, because a difference in spread is exactly what a
    quadratic read-out picks up.
    """
    out = {}
    for kind in ("linear", "quadratic", "binned"):
        per_subject = {}
        for f in folds:
            tr = f["train"] + f["val"]
            w = logistic_fit(np.concatenate([pupil_features(data[s], kind) for s in tr]),
                             np.concatenate([data[s]["task"] for s in tr]).astype(float))
            for s in f["test"]:
                A = np.c_[pupil_features(data[s], kind), np.ones(len(data[s]["task"]))]
                per_subject[s] = balanced_accuracy((A @ w > 0).astype(int), data[s]["task"])
        vals = np.array(list(per_subject.values()))
        out[f"cross_subject_balanced_accuracy_{kind}"] = {
            **mean_ci(vals), "p_vs_chance": float(stats.ttest_1samp(vals, 0.5).pvalue)}
        if kind == "linear":
            out["per_subject_balanced_accuracy"] = per_subject
    aucs = {s: auc(d["z"], d["task"]) for s, d in data.items()}
    # same question for the label that is NOT announced in advance (sequence length)
    len_r = {s: float(stats.spearmanr(d["z"][np.isfinite(d["z"])], d["length"][np.isfinite(d["z"])])[0])
             for s, d in data.items()}
    out.update({
        "cross_subject_balanced_accuracy": out["cross_subject_balanced_accuracy_linear"],
        "within_subject_auc_memory_vs_control": mean_ci(list(aucs.values())),
        "within_subject_abs_auc_minus_half": float(np.nanmean(np.abs(np.array(list(aucs.values())) - 0.5))),
        "state_variance_memory": float(np.mean([np.nanvar(d["z"][d["task"] == 1]) for d in data.values()])),
        "state_variance_control": float(np.mean([np.nanvar(d["z"][d["task"] == 0]) for d in data.values()])),
        "state_missing_memory": float(np.mean([np.mean(~np.isfinite(d["z"][d["task"] == 1])) for d in data.values()])),
        "state_missing_control": float(np.mean([np.mean(~np.isfinite(d["z"][d["task"] == 0])) for d in data.values()])),
        "spearman_pupil_vs_sequence_length": mean_ci(list(len_r.values())),
        "per_subject_auc": aucs,
    })
    return out


def sanity(data: dict) -> dict:
    """Does tonic pupil relate to EEG the way arousal should?

    Within-subject Spearman correlations across sequences, then a t-test of
    the per-subject coefficients against zero. "pre" measures use EEG from the
    same 2 s window as the pupil (only subjects for which that window was
    fetched); "task" uses posterior alpha of the decoded epochs, 6-10 s later.
    """
    keys = ("pre_alpha_posterior", "pre_alpha_posterior_within_class", "pre_alpha_posterior_detrended",
            "pre_theta_frontal", "pre_broadband", "task_alpha_posterior", "task_alpha_posterior_detrended",
            "time_on_task", "lag1_autocorrelation", "recall_fraction_memory_trials",
            "pre_alpha_vs_time_on_task_NOT_PUPIL")
    rows = {k: [] for k in keys}

    def resid(v, D):
        return v - D @ np.linalg.lstsq(D, v, rcond=None)[0]

    for d in data.values():
        ch = d["channels"]
        z = d["z"]
        ok = np.isfinite(z)
        if ok.sum() < 30:
            continue
        order = np.argsort(np.argsort(d["seq_onset_s"])).astype(float)
        # nuisance design: class and a quadratic time-on-task trend
        D = np.c_[np.ones(ok.sum()), d["task"][ok], order[ok], order[ok] ** 2]
        rows["time_on_task"].append(stats.spearmanr(z[ok], order[ok])[0])
        # is the state slow (correlated between consecutive sequences), as tonic arousal should be?
        zs = z[np.argsort(d["seq_onset_s"])]
        both = np.isfinite(zs[:-1]) & np.isfinite(zs[1:])
        rows["lag1_autocorrelation"].append(stats.spearmanr(zs[:-1][both], zs[1:][both])[0])
        # does it relate to behaviour? fraction of digits recalled, memory trials, length partialled out
        mem = ok & (d["task"] == 1)
        L = np.c_[np.ones(mem.sum()), d["length"][mem] == 9, d["length"][mem] == 13].astype(float)
        rows["recall_fraction_memory_trials"].append(
            stats.spearmanr(resid(z[mem], L), resid(d["n_correct"][mem] / d["length"][mem], L))[0])
        rows["task_alpha_posterior"].append(stats.spearmanr(z[ok], d["epoch_alpha"][ok])[0])
        rows["task_alpha_posterior_detrended"].append(
            stats.spearmanr(resid(z[ok], D), resid(d["epoch_alpha"][ok], D))[0])
        if not np.isfinite(d["base_alpha"]).all():
            continue
        post = [ch.index(c) for c in POSTERIOR if c in ch]
        front = [ch.index(c) for c in FRONTAL if c in ch]
        alpha = np.log(d["base_alpha"][:, post]).mean(1)
        theta = np.log(d["base_theta"][:, front]).mean(1)
        broad = np.log(d["base_broad"]).mean(1)
        rows["pre_alpha_posterior"].append(stats.spearmanr(z[ok], alpha[ok])[0])
        rows["pre_theta_frontal"].append(stats.spearmanr(z[ok], theta[ok])[0])
        rows["pre_broadband"].append(stats.spearmanr(z[ok], broad[ok])[0])
        rows["pre_alpha_vs_time_on_task_NOT_PUPIL"].append(stats.spearmanr(alpha, order)[0])
        r = [stats.spearmanr(z[ok & (d["task"] == c)], alpha[ok & (d["task"] == c)])[0] for c in (0, 1)]
        rows["pre_alpha_posterior_within_class"].append(float(np.mean(r)))
        rows["pre_alpha_posterior_detrended"].append(stats.spearmanr(resid(z[ok], D), resid(alpha[ok], D))[0])
    return {"spearman_r_across_sequences_within_subject": {k: mean_ci(v) for k, v in rows.items()},
            "pre_window": "2 s before the first digit, same window as the pupil state",
            "posterior_channels": POSTERIOR, "frontal_channels": FRONTAL}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def summarise(jobs_out: list[dict], folds: list[dict]) -> dict:
    """Summarise every (fold, seed) cell in which all conditions were trained.

    Contrasts are always paired within a cell. A subject's accuracy is the
    mean over the seeds available for its fold, and a fold's accuracy the mean
    over its seeds, so an interrupted run (some folds with fewer seeds) is
    summarised without mixing unpaired numbers.
    """
    cells = sorted({(j["fold"], j["seed"]) for j in jobs_out})
    cells = [c for c in cells if {j["cond"] for j in jobs_out if (j["fold"], j["seed"]) == c} == set(TRAINED)]
    jobs_out = [j for j in jobs_out if (j["fold"], j["seed"]) in cells]
    seeds = sorted({sd for _, sd in cells})
    fold_ids = sorted({f for f, _ in cells})
    subj = {c: {} for c in CONDITIONS}
    cell_acc = {c: {} for c in CONDITIONS}
    for j in jobs_out:
        for c, acc in j["acc"].items():
            cell_acc[c][(j["fold"], j["seed"])] = float(np.mean(acc))
            for s, a in zip(j["test_subjects"], acc):
                subj[c].setdefault(s, []).append(a)
    subj_mean = {c: {s: float(np.mean(v)) for s, v in subj[c].items()} for c in CONDITIONS}
    order = sorted(subj_mean["none"])
    full_seeds = [sd for sd in seeds if all((f, sd) in cells for f in range(len(folds)))]

    def seed_means(c: str) -> list:
        return [float(np.mean([cell_acc[c][(f, sd)] for f in range(len(folds))])) for sd in full_seeds]

    def contrast(a: str, b: str) -> dict:
        ds_ = np.array([subj_mean[a][s] - subj_mean[b][s] for s in order])
        df = np.array([np.mean([cell_acc[a][c] - cell_acc[b][c] for c in cells if c[0] == f]) for f in fold_ids])
        return {"by_subject": {**mean_ci(ds_), "n_positive": int((ds_ > 0).sum())},
                "by_fold": {**mean_ci(df), "n_positive": int((df > 0).sum())},
                "per_seed_mean_diff": (np.array(seed_means(a)) - np.array(seed_means(b))).tolist()}

    return {
        "cells_summarised_fold_seed": [list(c) for c in cells],
        "complete_seeds": full_seeds,
        "n_subjects_summarised": len(order),
        "mean_balanced_accuracy": {c: mean_ci([subj_mean[c][s] for s in order]) for c in CONDITIONS},
        "seed_sd_of_mean": {c: float(np.std(seed_means(c), ddof=1)) if len(full_seeds) > 1 else 0.0
                            for c in CONDITIONS},
        "contrasts": {f"{a}_minus_{b}": contrast(a, b) for a, b in CONTRASTS},
        "per_fold_seed": {c: {f"{f},{sd}": v for (f, sd), v in cell_acc[c].items()} for c in CONDITIONS},
        "per_subject": subj_mean,
        "stopping_epoch_mean": {c: float(np.mean([j["epoch"] for j in jobs_out if j["cond"] == c]))
                                for c in TRAINED},
        "val_balanced_accuracy_mean": {c: float(np.mean([j["val"] for j in jobs_out if j["cond"] == c]))
                                       for c in TRAINED},
        "film_gamma_sd_mean": float(np.mean([j["film_gamma_sd"] for j in jobs_out if j["cond"] == "true"])),
        "film_beta_sd_mean": float(np.mean([j["film_beta_sd"] for j in jobs_out if j["cond"] == "true"])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "ds003838")
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-subjects", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--channels", type=int, default=32,
                    help="use the first N EEG channels (32 = standard 10-20 subset; 63 = all)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=1,
                    help="torch threads per worker (1 is fastest for this small model)")
    ap.add_argument("--eval-perms", type=int, default=5)
    ap.add_argument("--max-pupil-missing", type=float, default=0.3,
                    help="exclude subjects with more than this fraction of sequences lacking a pupil state")
    ap.add_argument("--join-epochs", action="store_true",
                    help="decode one 4 s input per sequence (digits 4+5 joined) instead of two 2 s epochs")
    ap.add_argument("--baseline-only", action="store_true",
                    help="train only the unconditioned EEGNet (to check the task is decodable at all)")
    ap.add_argument("--analysis-only", action="store_true", help="skip network training")
    ap.add_argument("--summarise-only", action="store_true",
                    help="train nothing; summarise the complete (fold, seed) cells in <out>.jobs.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "pupil_film_ablation.json")
    args = ap.parse_args()

    available = args.subjects or sorted(p.stem.replace("sub-", "") for p in args.data.glob("sub-*.npz"))
    # inclusion is decided on pupil data quality alone, before any model is trained
    missing = {s: float(np.mean(~np.isfinite(pupil_z(np.load(args.data / f"sub-{s}.npz")["pupil_level"]))))
               for s in available}
    subjects = [s for s in available if missing[s] <= args.max_pupil_missing]
    excluded = {s: round(m, 3) for s, m in missing.items() if s not in subjects}
    if excluded:
        print(f"excluded for missing pupil data (> {args.max_pupil_missing:.0%} of sequences): {excluded}")
    data, _ = load_all(args.data, subjects, args.channels, args.join_epochs)
    folds = make_folds(subjects, args.folds, args.val_subjects)
    n_seq = [len(d["task"]) for d in data.values()]
    summary = {
        "dataset": "OpenNeuro ds003838 (Pavlov et al. 2022), partial read",
        "subjects": subjects, "n_subjects": len(subjects),
        "excluded_for_missing_pupil": excluded, "max_pupil_missing": args.max_pupil_missing,
        "pupil_missing_by_subject": {s: round(missing[s], 3) for s in subjects},
        "task": "memory vs control (passive listening), 2 s EEG epochs at digits 4 and 5",
        "state": "pupil diameter (2D detector), mean of 2 s before digit 1, z-scored within subject, + missing flag",
        "model": f"EEGNet-8,2 ({args.channels} ch, 125 Hz, kernel 64, dropout 0.5) + FiLM on block-2 "
                 "feature maps, trained jointly",
        "protocol": f"{args.folds}-fold over subjects, {args.val_subjects} training subjects held out for "
                    "epoch selection, balanced accuracy per held-out subject, class-weighted loss",
        "epochs": args.epochs, "seeds": args.seeds, "folds": folds,
        "sequences_per_subject": {"min": int(min(n_seq)), "max": int(max(n_seq)), "mean": float(np.mean(n_seq))},
        "epochs_per_subject_mean": float(np.mean([len(d["y"]) for d in data.values()])),
        "class_balance_memory_fraction": float(np.mean(np.concatenate([d["task"] for d in data.values()]))),
        "pupil_missing_fraction": float(np.mean(np.concatenate([~np.isfinite(d["z"]) for d in data.values()]))),
        "pupil_only": pupil_only(data, folds),
        "pupil_eeg_sanity": sanity(data),
    }
    po = summary["pupil_only"]
    print(f"{len(subjects)} subjects, {int(np.sum(n_seq))} sequences, "
          f"pupil missing {summary['pupil_missing_fraction']:.1%}")
    print("pupil-only balanced acc: " + ", ".join(
        f"{k} {po['cross_subject_balanced_accuracy_' + k]['mean']:.3f}" for k in ("linear", "quadratic", "binned"))
          + f"; within-subject AUC {po['within_subject_auc_memory_vs_control']['mean']:.3f}; state variance "
          f"memory {po['state_variance_memory']:.2f} vs control {po['state_variance_control']:.2f}")
    for k, v in summary["pupil_eeg_sanity"]["spearman_r_across_sequences_within_subject"].items():
        if v["n"] > 1:
            print(f"  {'' if 'NOT_PUPIL' in k else 'pupil vs '}{k}: r={v['mean']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}] "
                  f"p={v['p']:.2g} (n={v['n']})")

    if not args.analysis_only:
        t0 = time.time()
        jobs = [(str(args.data), subjects, f, seed, cond, args.epochs, args.threads, args.eval_perms, args.channels,
                 args.join_epochs)
                for seed in range(args.seeds) for f in folds
                for cond in (["none"] if args.baseline_only else TRAINED)]
        # finished jobs are appended to a sidecar file so an interrupted run can be resumed
        done_path = args.out.with_suffix(".jobs.jsonl")
        results = [json.loads(ln) for ln in done_path.read_text().splitlines()] if done_path.exists() else []
        have = {(r["fold"], r["seed"], r["cond"]) for r in results}
        jobs = [j for j in jobs if (j[2]["fold"], j[3], j[4]) not in have]
        if args.summarise_only:
            jobs = []
            print(f"summarising {len(results)} finished jobs without training")
        if have:
            print(f"resuming: {len(have)} jobs already done, {len(jobs)} to run")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for r in pool.map(run_job, jobs):
                results.append(r)
                with done_path.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(f"fold {r['fold']} seed {r['seed']} {r['cond']:10s} ({r['seconds'] / 60:.1f} min, "
                      f"epoch {r['epoch']}, val {r['val']:.3f}): " +
                      "  ".join(f"{c}={np.mean(a):.3f}" for c, a in r["acc"].items()), flush=True)
        if args.baseline_only:
            print(f"baseline mean balanced accuracy: {np.mean([np.mean(r['acc']['none']) for r in results]):.3f}")
            return
        summary.update(summarise(results, folds))
        summary["total_time_s"] = time.time() - t0
        print("\nmean balanced accuracy over held-out subjects:")
        for c in CONDITIONS:
            m = summary["mean_balanced_accuracy"][c]
            print(f"  {c:11s} {m['mean']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]")
        for name, c in summary["contrasts"].items():
            s = c["by_subject"]
            print(f"  {name}: {s['mean']:+.4f} [{s['ci_low']:+.4f}, {s['ci_high']:+.4f}] "
                  f"p={s['p']:.3f}  MDE80={s['mde_80']:.4f}  ({s['n_positive']}/{s['n']} subjects positive); "
                  f"by fold {c['by_fold']['mean']:+.4f} [{c['by_fold']['ci_low']:+.4f}, "
                  f"{c['by_fold']['ci_high']:+.4f}] ({c['by_fold']['n_positive']}/{c['by_fold']['n']})")

    args.out.write_text(json.dumps(summary, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
