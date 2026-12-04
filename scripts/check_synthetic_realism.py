"""Compare the forward-model simulator against real BNCI2014_001 recordings.

Every statistic is computed by the same function on real and simulated
epochs. Wide-band epochs (1-45 Hz, -2..4 s around the cue) are used for
spectra and ERD; decoding uses the repo's standard preprocessing (4-40 Hz,
0.5-3.5 s, per-subject channel z-score).

Statistics
    spectrum   4-40 Hz RMS; aperiodic exponent and alpha/mu peak (FOOOF,
               2-40 Hz, pre-cue baseline) at C3, C4, Cz, POz
    ERD        mu (8-13 Hz) and beta (16-26 Hz) power change, imagery window
               vs pre-cue baseline, per class and channel; lateralisation;
               spatial correlation of the group ERD maps (real vs simulated)
    covariance eigenvalues of the 22-channel correlation matrix
    decoding   CSP+LDA and EEGNet, within subject (session 1 -> session 2)
               and leave-one-subject-out

Writes checkpoints/synthetic_realism.json. ``--part real`` and
``--part synthetic`` update their half of the file independently.

Usage:
    python scripts/check_synthetic_realism.py --part both
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt, welch

from brainnn.decoder.csp_lda import CSPLDADecoder
from brainnn.decoder.eegnet import EEGNet
from brainnn.eeg.forward_sim import (
    BNCI_CH_NAMES, CLASS_NAMES, ForwardEEGSimulator, ForwardSimConfig, concatenate,
    to_decoding_epochs,
)

CH = list(BNCI_CH_NAMES)
SFREQ = 250.0
T0 = -2.0  # wide epochs start here


# ---------------------------------------------------------------------------
# Data: {subject: dict(wide=(n,22,1500) uV, y, session)}
# ---------------------------------------------------------------------------

def load_real(subjects: list[int]) -> dict:
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    ds = BNCI2014_001()
    names = [n for n, t in zip(*_raw_names(ds)) if t == "eeg"]
    assert names == CH, names
    par = MotorImagery(n_classes=4, fmin=1.0, fmax=45.0, tmin=T0, tmax=4.0, resample=250)
    out = {}
    for s in subjects:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X, ystr, meta = par.get_data(dataset=ds, subjects=[s])
        y = np.array([CLASS_NAMES.index(c) for c in ystr])
        sess = (meta.session.values == sorted(meta.session.unique())[1]).astype(int)
        out[s] = {"wide": X[:, :, :1500].astype(np.float32), "y": y, "session": sess}
    return out


def _raw_names(ds):
    data = ds.get_data(subjects=[1])
    raw = next(iter(next(iter(data[1].values())).values()))
    return raw.ch_names, raw.get_channel_types()


def load_synthetic(n_subjects: int, cfg: ForwardSimConfig) -> dict:
    sim = ForwardEEGSimulator(cfg)
    out = {}
    for s in range(1, n_subjects + 1):
        sp = sim.sample_subject(s)
        full = concatenate([sim.simulate_session(sp, k, 288) for k in (0, 1)])
        wide = to_decoding_epochs(full, window=(T0, 4.0 - 1 / SFREQ), bandpass=(1.0, 45.0), zscore=False)
        out[s] = {"wide": wide.X, "y": full.y, "session": full.session, "state": full.state}
    return out


def decoding_view(rec: dict) -> np.ndarray:
    """4-40 Hz, 0.5-3.5 s, per-subject channel z-score (as load_bnci_subject)."""
    sos = butter(4, (4.0, 40.0), btype="band", fs=SFREQ, output="sos")
    X = sosfiltfilt(sos, rec["wide"].astype(np.float64), axis=-1)
    i0 = int(round((0.5 - T0) * SFREQ))
    X = X[:, :, i0:i0 + 751]
    X = (X - X.mean(axis=(0, 2), keepdims=True)) / (X.std(axis=(0, 2), keepdims=True) + 1e-6)
    return X.astype(np.float32)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _sl(t0: float, t1: float) -> slice:
    return slice(int(round((t0 - T0) * SFREQ)), int(round((t1 - T0) * SFREQ)))


def spectrum_stats(rec: dict) -> dict:
    from fooof import FOOOF

    base = rec["wide"][:, :, _sl(-2.0, 0.0)].astype(np.float64)
    f, P = welch(base, SFREQ, nperseg=500, axis=-1)
    P = P.mean(0)                                                    # (22, nf)
    sos = butter(4, (4.0, 40.0), btype="band", fs=SFREQ, output="sos")
    rms = sosfiltfilt(sos, rec["wide"].astype(np.float64), axis=-1)[:, :, 250:-250].std(axis=(0, 2))
    out = {"rms_4_40_uV_median": float(np.median(rms)),
           "psd_10hz_over_20hz_C3": float(P[CH.index("C3"), f == 10][0] / P[CH.index("C3"), f == 20][0])}
    exps = []
    for name in ("C3", "C4", "Cz", "POz"):
        fm = FOOOF(peak_width_limits=(1.0, 8.0), max_n_peaks=4, min_peak_height=0.05, verbose=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fm.fit(f, P[CH.index(name)], [2.0, 40.0])
        exps.append(float(fm.aperiodic_params_[1]))
        peaks = [p for p in fm.peak_params_ if 7.0 <= p[0] <= 14.0]
        best = max(peaks, key=lambda p: p[1]) if peaks else None
        out[f"alpha_peak_height_{name}"] = float(best[1]) if best is not None else 0.0
        out[f"alpha_peak_freq_{name}"] = float(best[0]) if best is not None else float("nan")
        peaks = [p for p in fm.peak_params_ if 15.0 <= p[0] <= 30.0]
        out[f"beta_peak_height_{name}"] = float(max(p[1] for p in peaks)) if peaks else 0.0
    out["aperiodic_exponent"] = float(np.mean(exps))
    # burstiness of mu at C3: coefficient of variation of the 8-13 Hz envelope
    from scipy.signal import hilbert
    sos = butter(4, (8.0, 13.0), btype="band", fs=SFREQ, output="sos")
    env = np.abs(hilbert(sosfiltfilt(sos, rec["wide"][:, CH.index("C3")].astype(np.float64), axis=-1), axis=-1))
    env = env[:, 125:500]
    out["mu_envelope_cv_C3"] = float(env.std() / env.mean())
    out["_psd"] = {"freqs": f[(f >= 1) & (f <= 45)].tolist(),
                   "C3": P[CH.index("C3")][(f >= 1) & (f <= 45)].tolist(),
                   "POz": P[CH.index("POz")][(f >= 1) & (f <= 45)].tolist()}
    return out


def erd_maps(rec: dict) -> dict[str, np.ndarray]:
    """ERD in percent, (band) -> (4 classes, 22 channels)."""
    out = {}
    for band, (lo, hi) in {"mu": (8.0, 13.0), "beta": (16.0, 26.0)}.items():
        sos = butter(4, (lo, hi), btype="band", fs=SFREQ, output="sos")
        p = sosfiltfilt(sos, rec["wide"].astype(np.float64), axis=-1) ** 2
        base = p[:, :, _sl(-1.5, -0.25)].mean(-1)
        task = p[:, :, _sl(0.75, 3.5)].mean(-1)
        out[band] = np.stack([100.0 * (task[rec["y"] == c].mean(0) / base[rec["y"] == c].mean(0) - 1.0)
                              for c in range(4)])
    return out


def erd_stats(maps: dict[str, np.ndarray]) -> dict:
    c = {n: CH.index(n) for n in ("C3", "C4", "Cz")}
    L, R, FEET, TONGUE = (CLASS_NAMES.index(n) for n in ("left_hand", "right_hand", "feet", "tongue"))
    out = {}
    for band, m in maps.items():
        out[f"{band}_left_hand_C4"] = float(m[L, c["C4"]])
        out[f"{band}_left_hand_C3"] = float(m[L, c["C3"]])
        out[f"{band}_right_hand_C3"] = float(m[R, c["C3"]])
        out[f"{band}_right_hand_C4"] = float(m[R, c["C4"]])
        out[f"{band}_feet_Cz"] = float(m[FEET, c["Cz"]])
        out[f"{band}_tongue_C3C4"] = float(m[TONGUE, [c["C3"], c["C4"]]].mean())
        # positive = contralateral ERD deeper than ipsilateral, averaged over both hands
        out[f"{band}_lateralisation"] = float(
            0.5 * ((m[L, c["C3"]] - m[L, c["C4"]]) + (m[R, c["C4"]] - m[R, c["C3"]])))
    return out


def covariance_stats(Xdec: np.ndarray) -> dict:
    C = np.einsum("nct,ndt->cd", Xdec, Xdec, dtype=np.float64) / (Xdec.shape[0] * Xdec.shape[2])
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    ev = ev / ev.sum()
    return {"eig_top1": float(ev[0]), "eig_top3": float(ev[:3].sum()),
            "participation_ratio": float(1.0 / (ev ** 2).sum()),
            "eig_smallest_log10": float(np.log10(ev[-1])),
            "mean_offdiag_corr": float(C[~np.eye(22, dtype=bool)].mean()),
            "_eigs": ev.tolist()}


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def csp_within(X, y, sess) -> float:
    d = CSPLDADecoder(n_components=4).fit(X[sess == 0], y[sess == 0])
    return float(d.score(X[sess == 1], y[sess == 1]))


def csp_loso(dec: dict, held: int) -> float:
    tr = [s for s in dec if s != held]
    d = CSPLDADecoder(n_components=4).fit(np.concatenate([dec[s][0] for s in tr]),
                                          np.concatenate([dec[s][1] for s in tr]))
    return float(d.score(*dec[held][:2]))


def eegnet_within(job) -> float:
    """Train on session 1, test on session 2; fixed epoch budget, no selection."""
    X, y, sess, epochs, seed = job
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    X = torch.from_numpy(X[:, :, ::2].copy())
    y = torch.from_numpy(y)
    tr, te = torch.from_numpy(sess == 0), torch.from_numpy(sess == 1)
    Xtr, ytr = X[tr], y[tr]
    model = EEGNet(n_channels=22, n_classes=4, n_samples=X.shape[2], dropout=0.5, kernel_length=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 32):
            idx = perm[i:i + 32]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return float((model(X[te]).argmax(-1) == y[te]).float().mean())


def eegnet_loso_job(job) -> float:
    from run_eegnet_loso import run_fold
    data, held, val, epochs = job
    torch.set_num_threads(2)
    return float(run_fold(data, held, val, epochs, seed=0)["test"])


def analyse(data: dict, workers: int, eegnet_epochs: int, loso_epochs: int, skip_loso_eegnet: bool) -> dict:
    ids = sorted(data)
    per = {s: {} for s in ids}
    maps = {}
    dec = {}
    for s in ids:
        per[s].update(spectrum_stats(data[s]))
        maps[s] = erd_maps(data[s])
        per[s].update(erd_stats(maps[s]))
        Xd = decoding_view(data[s])
        dec[s] = (Xd, data[s]["y"], data[s]["session"])
        per[s].update(covariance_stats(Xd))
        per[s]["csp_within"] = csp_within(*dec[s])
    for s in ids:
        per[s]["csp_loso"] = csp_loso(dec, s)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, acc in zip(ids, pool.map(eegnet_within, [(*dec[s], eegnet_epochs, 0) for s in ids])):
            per[s]["eegnet_within"] = acc
        if not skip_loso_eegnet:
            small = {s: (dec[s][0][:, :, ::2].copy(), dec[s][1]) for s in ids}
            jobs = [(small, h, ids[(k + 1) % len(ids)], loso_epochs) for k, h in enumerate(ids)]
            for s, acc in zip(ids, pool.map(eegnet_loso_job, jobs)):
                per[s]["eegnet_loso"] = acc

    keys = [k for k in per[ids[0]] if not k.startswith("_")]
    summary = {k: {"mean": float(np.nanmean([per[s][k] for s in ids])),
                   "sd": float(np.nanstd([per[s][k] for s in ids])),
                   "min": float(np.nanmin([per[s][k] for s in ids])),
                   "max": float(np.nanmax([per[s][k] for s in ids]))} for k in keys if k in per[ids[-1]]}
    group = {b: np.mean([maps[s][b] for s in ids], axis=0).tolist() for b in ("mu", "beta")}
    return {"n_subjects": len(ids), "summary": summary, "group_erd_maps": group,
            "per_subject": {str(s): per[s] for s in ids}}


def map_similarity(real: dict, syn: dict) -> dict:
    out = {}
    for band in ("mu", "beta"):
        r = np.array(real["group_erd_maps"][band])
        L, R = CLASS_NAMES.index("left_hand"), CLASS_NAMES.index("right_hand")
        for tag, key in (("9subj", "group_erd_maps"), ("population", "population_erd_maps")):
            s = np.array(syn[key][band])
            for c, name in enumerate(CLASS_NAMES):
                out[f"{band}_{name}_map_corr_{tag}"] = float(np.corrcoef(r[c], s[c])[0, 1])
            out[f"{band}_left_minus_right_map_corr_{tag}"] = float(
                np.corrcoef(r[L] - r[R], s[L] - s[R])[0, 1])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["real", "synthetic", "both"], default="both")
    ap.add_argument("--subjects", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eegnet-epochs", type=int, default=150)
    ap.add_argument("--loso-epochs", type=int, default=60)
    ap.add_argument("--skip-loso-eegnet", action="store_true")
    ap.add_argument("--map-subjects", type=int, default=40)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "synthetic_realism.json")
    args = ap.parse_args()

    result = json.loads(args.out.read_text()) if args.out.exists() else {}
    t0 = time.time()
    if args.part in ("real", "both"):
        result["real"] = analyse(load_real(list(range(1, args.subjects + 1))), args.workers,
                                 args.eegnet_epochs, args.loso_epochs, args.skip_loso_eegnet)
    if args.part in ("synthetic", "both"):
        cfg = ForwardSimConfig(seed=args.seed)
        result["synthetic"] = analyse(load_synthetic(args.subjects, cfg), args.workers,
                                      args.eegnet_epochs, args.loso_epochs, args.skip_loso_eegnet)
        result["synthetic"]["config_seed"] = args.seed
        # Population ERD maps from more simulated subjects: nine subjects with
        # individual imagery patterns give a noisy group map (as do the nine real ones).
        sim = ForwardEEGSimulator(cfg)
        pop = []
        for s in range(101, 101 + args.map_subjects):
            sp = sim.sample_subject(s)
            full = concatenate([sim.simulate_session(sp, k, 144) for k in (0, 1)])
            wide = to_decoding_epochs(full, window=(T0, 4.0 - 1 / SFREQ), bandpass=(1.0, 45.0), zscore=False)
            pop.append(erd_maps({"wide": wide.X, "y": full.y}))
        result["synthetic"]["population_erd_maps"] = {
            b: np.mean([m[b] for m in pop], axis=0).tolist() for b in ("mu", "beta")}
        result["synthetic"]["population_erd_n"] = args.map_subjects
    if "real" in result and "synthetic" in result:
        result["erd_map_similarity"] = map_similarity(result["real"], result["synthetic"])
    result["protocol"] = {
        "wide_epochs": "1-45 Hz, -2..4 s", "decoding": "4-40 Hz, 0.5-3.5 s, per-subject z-score",
        "within": "train session 1, test session 2",
        "eegnet_within": f"{args.eegnet_epochs} epochs, no model selection",
        "eegnet_loso": f"scripts/run_eegnet_loso.run_fold, {args.loso_epochs} epochs, no EA",
        "note": "the simulator's amplitude, ERD-depth and noise defaults were hand-calibrated "
                "against these same real statistics; the comparison is a fit check, not a prediction",
    }
    args.out.write_text(json.dumps(result, indent=2))

    print(f"\n{'statistic':34s} " + "  ".join(f"{p:>22s}" for p in ("real", "synthetic") if p in result))
    keys = list(next(iter(result[p]["summary"] for p in ("real", "synthetic") if p in result)))
    for k in keys:
        row = [f"{result[p]['summary'][k]['mean']:9.3f} +- {result[p]['summary'][k]['sd']:8.3f}"
               if k in result[p]["summary"] else " " * 22 for p in ("real", "synthetic") if p in result]
        print(f"{k:34s} " + "  ".join(row))
    for k, v in result.get("erd_map_similarity", {}).items():
        print(f"{k:34s} {v:9.3f}")
    print(f"({(time.time() - t0) / 60:.1f} min) -> {args.out}")


if __name__ == "__main__":
    main()
