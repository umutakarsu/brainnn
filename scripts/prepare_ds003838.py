"""Build compact per-subject files from OpenNeuro ds003838 without downloading it.

ds003838 is about 270 GB (1.6 GB of EEG and 1.9 GB of pupil text per subject),
so this script reads only byte ranges over HTTP (see ``brainnn.bci.ds003838``)
and writes one small ``sub-XXX.npz`` per subject:

    EEG epochs      two 2 s epochs per sequence, locked to the onsets of digits
                    4 and 5 (positions that exist in every sequence length),
                    1-40 Hz, 125 Hz, 63 channels
    pre-trial EEG   alpha / theta / broadband power per channel in the 2 s
                    before the first digit (for the pupil-EEG sanity check)
    pre-trial pupil mean diameter in the 2 s before the first digit, per eye and per detector
                    (2D pixels, 3D model mm), with the valid-sample fraction

The 2 s before the first digit lie inside the 3 s baseline that follows the
memorise / listen instruction, so the pupil measure precedes the decoded EEG
by 6-10 s and never overlaps it.

Usage:
    python scripts/prepare_ds003838.py --out /path/to/data/ds003838 [--subjects 032 033 ...]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from brainnn.bci import ds003838 as ds
from brainnn.bci.pupil import clean_pupil_trace, window_pupil_level

EPOCH_DIGITS = (4, 5)     # 1-based positions; present in 5-, 9- and 13-digit sequences
EPOCH_S = 2.0
PAD_S = 0.5
DECIM = 8
PUPIL_WINDOW_S = 2.0
BASE_EEG_S = 2.0          # pre-trial EEG kept for the pupil-EEG sanity check
BANDS = {"theta": (4.0, 7.0), "alpha": (8.0, 12.0), "broad": (1.0, 40.0)}


def prepare_subject(sub: str, out_dir: str, threads: int, baseline_eeg: bool = True) -> dict:
    t_start = time.time()
    out = Path(out_dir) / f"sub-{sub}.npz"
    if out.exists():
        return {"subject": sub, "status": "exists"}
    urls = ds.subject_urls(sub)

    e_codes, e_times = ds.read_events_tsv(ds.http_get(urls["eeg_events"]).decode(), "onset", "value")
    p_codes, p_times = ds.read_events_tsv(ds.http_get(urls["pupil_events"]).decode(), "timestamp", "label")
    eeg_seqs = ds.parse_sequences(e_codes, e_times)
    pup_seqs = ds.parse_sequences(p_codes, p_times)
    channels = [ln.split("\t")[0] for ln in ds.http_get(urls["eeg_channels"]).decode().splitlines()[1:] if ln.strip()]

    # Pair the sequences of the two devices by time (one device can miss part of the session).
    n_eeg_all, n_pup_all = len(eeg_seqs), len(pup_seqs)
    eeg_seqs = [s for s in eeg_seqs if s.complete]
    pup_seqs = [s for s in pup_seqs if s.complete]
    pairs = ds.align_sequences(eeg_seqs, pup_seqs)
    if len(pairs) < 100:
        return {"subject": sub, "status": "too_few_matched_sequences", "n_matched": len(pairs),
                "n_eeg_sequences": n_eeg_all, "n_pupil_sequences": n_pup_all}
    eeg_seqs = [eeg_seqs[i] for i, _ in pairs]
    pup_seqs = [pup_seqs[j] for _, j in pairs]

    # Clock check: digit 1 -> digit 5 interval must agree between EEG and eye tracker.
    drift = np.array([(a.onsets[4] - a.onsets[0]) - (b.onsets[4] - b.onsets[0])
                      for a, b in zip(eeg_seqs, pup_seqs)])

    fs = ds.EEG_SFREQ
    pad, ep = int(PAD_S * fs), int(EPOCH_S * fs)
    first, last = EPOCH_DIGITS[0] - 1, EPOCH_DIGITS[-1] - 1
    task_windows, base_windows = [], []
    for s in eeg_seqs:
        a = int(round(s.onsets[first] * fs)) - pad
        b = int(round(s.onsets[last] * fs)) + ep + pad
        task_windows.append((a, b))
        o1 = int(round(s.onsets[0] * fs))
        base_windows.append((o1 - int(BASE_EEG_S * fs), o1))

    f_eeg = ds.RangeFile.from_url(urls["eeg"])
    if not baseline_eeg:
        base_windows = []
    segs = ds.read_eeg_windows(f_eeg, task_windows + base_windows, threads=threads)
    task_segs, base_segs = segs[:len(eeg_seqs)], segs[len(eeg_seqs):]
    t_eeg = time.time() - t_start

    X, seq_of_epoch, digit_of_epoch = [], [], []
    for i, (s, seg, (a, _)) in enumerate(zip(eeg_seqs, task_segs, task_windows)):
        filt = ds.filter_eeg(seg, fs)
        for d in EPOCH_DIGITS:
            o = int(round(s.onsets[d - 1] * fs)) - a
            X.append(filt[:, o:o + ep:DECIM].astype(np.float32))
            seq_of_epoch.append(i)
            digit_of_epoch.append(d)
    X = np.stack(X)

    # NaN when the pre-trial EEG was not fetched (--no-baseline-eeg)
    base_power = {k: [np.full(X.shape[1], np.nan)] * (0 if base_segs else len(eeg_seqs)) for k in BANDS}
    for seg in base_segs:
        seg = seg - seg.mean(axis=0, keepdims=True)       # average reference for band power
        for k, band in BANDS.items():
            base_power[k].append(ds.band_power(seg, fs, band))

    f_pup = ds.RangeFile.from_url(urls["pupil"])
    pwins = [(s.onsets[0] - PUPIL_WINDOW_S, s.onsets[0]) for s in pup_seqs]
    rows = ds.read_pupil_windows(f_pup, pwins, threads=threads)
    # [sequence, eye(0/1), detector(2d/3d)]
    level = np.full((len(pup_seqs), 2, 2), np.nan)
    valid = np.zeros((len(pup_seqs), 2, 2))
    for i, (r, (t0, t1)) in enumerate(zip(rows, pwins)):
        for eye in (0, 1):
            for j, (is3d, col) in enumerate(((False, "diameter"), (True, "diameter_3d"))):
                m = (r["eye"] == eye) & (r["is3d"] == is3d)
                if not m.any():
                    continue
                t, dia = r["t"][m], r[col][m]
                order = np.argsort(t)
                t, dia = t[order], dia[order]
                ok = clean_pupil_trace(t, dia, r["confidence"][m][order], r["blink"][m][order], mad_thresh=0.0)
                level[i, eye, j], valid[i, eye, j] = window_pupil_level(
                    t, dia, ok, t0, t1, expected_rate=ds.PUPIL_SFREQ)

    np.savez_compressed(
        out,
        X=X, seq_of_epoch=np.array(seq_of_epoch), digit_of_epoch=np.array(digit_of_epoch),
        task=np.array([s.task == "memory" for s in eeg_seqs], dtype=np.int64),
        length=np.array([s.length for s in eeg_seqs]),
        n_correct=np.array([sum(c for c in s.correct if c > 0) for s in eeg_seqs]),
        seq_onset_s=np.array([s.onsets[0] for s in eeg_seqs]),
        pupil_level=level, pupil_valid=valid,
        **{f"base_{k}": np.stack(v).astype(np.float32) for k, v in base_power.items()},
        channels=np.array(channels), sfreq=fs / DECIM,
    )
    return {
        "subject": sub, "status": "ok", "n_sequences": len(eeg_seqs),
        "n_eeg_sequences": n_eeg_all, "n_pupil_sequences": n_pup_all, "n_epochs": int(len(X)),
        "n_channels": int(X.shape[1]), "n_memory": int(sum(s.task == "memory" for s in eeg_seqs)),
        "pupil_valid_fraction_2d": float(np.isfinite(level[:, :, 0]).any(axis=1).mean()),
        "clock_drift_ms_max_abs": float(np.abs(drift).max() * 1000),
        "baseline_eeg": bool(base_segs), "eeg_mb_fetched": round(f_eeg.bytes_fetched / 1e6, 1), "eeg_seconds": round(t_eeg, 1),
        "seconds": round(time.time() - t_start, 1),
    }


def eligible_subjects() -> list[str]:
    """Subjects that have both EEG and pupil data, from participants.tsv."""
    lines = ds.http_get(f"{ds.BUCKET}/participants.tsv").decode().splitlines()
    head = lines[0].split("\t")
    ie, ip = head.index("EEG_excluded"), head.index("pupil_excluded")
    subs = []
    for ln in lines[1:]:
        p = ln.split("\t")
        if len(p) > max(ie, ip) and p[ie].strip() == "no" and p[ip].strip() == "no":
            subs.append(p[0].replace("sub-", ""))
    return subs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subjects", nargs="+", default=None, help="e.g. 032 033 (default: all with EEG and pupil)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=32, help="parallel HTTP requests per worker")
    ap.add_argument("--no-baseline-eeg", action="store_true",
                    help="skip the pre-trial EEG windows (a quarter fewer bytes; they are only "
                         "used for the pupil-EEG sanity check)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    subs = args.subjects or eligible_subjects()
    print(f"{len(subs)} subjects: {' '.join(subs)}", flush=True)
    log = args.out / "prepare_log.jsonl"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(prepare_subject, s, str(args.out), args.threads, not args.no_baseline_eeg): s
                for s in subs}
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001 - one bad subject must not stop the rest
                row = {"subject": futs[fut], "status": "error", "error": repr(e)}
            print(json.dumps(row), flush=True)
            with log.open("a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
