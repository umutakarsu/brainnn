"""Pupil-size preprocessing for use as an independent arousal / state signal.

The decoder-conditioning experiments need a state estimate that is *not*
computed from the EEG epoch being decoded. Tonic (pre-stimulus) pupil diameter
is the standard non-invasive index of locus-coeruleus / noradrenergic arousal
(Joshi & Gold 2020), so it is the natural candidate.

Everything here works on plain arrays so it can be tested without an eye
tracker:

    clean_pupil_trace     reject low-confidence / blink / implausible samples
    window_pupil_level    robust mean diameter in a window before an event
    zscore_within_subject standardise valid values, leave missing ones flagged
    state_vector          (n_trials, 2) conditioning input: [z, missing flag]
"""

from __future__ import annotations

import numpy as np


def clean_pupil_trace(
    t: np.ndarray,
    diameter: np.ndarray,
    confidence: np.ndarray | None = None,
    blink: np.ndarray | None = None,
    min_confidence: float = 0.6,
    blink_pad_s: float = 0.1,
    mad_thresh: float = 4.0,
) -> np.ndarray:
    """Return a boolean mask of trustworthy samples.

    A sample is rejected when the detector confidence is below
    ``min_confidence`` (Pupil Labs recommend 0.6), when it lies within
    ``blink_pad_s`` of a flagged blink (lid closure distorts the fit just
    before and after the blink itself), when the diameter is non-finite or
    non-positive, or when it is more than ``mad_thresh`` scaled MADs from the
    median of the remaining samples.
    """
    t = np.asarray(t, dtype=np.float64)
    d = np.asarray(diameter, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0)
    if confidence is not None:
        ok &= np.asarray(confidence, dtype=np.float64) >= min_confidence
    if blink is not None and len(t):
        b = np.asarray(blink).astype(bool)
        if b.any():
            bt = t[b]
            # distance from each sample to the nearest blink sample
            idx = np.clip(np.searchsorted(bt, t), 1, len(bt) - 1) if len(bt) > 1 else np.zeros(len(t), int)
            near = np.abs(t - bt[idx])
            if len(bt) > 1:
                near = np.minimum(near, np.abs(t - bt[idx - 1]))
            ok &= near > blink_pad_s
    if ok.sum() >= 3 and mad_thresh > 0:
        med = np.median(d[ok])
        mad = 1.4826 * np.median(np.abs(d[ok] - med))
        if mad > 0:
            ok &= np.abs(d - med) <= mad_thresh * mad
    return ok


def window_pupil_level(
    t: np.ndarray,
    diameter: np.ndarray,
    valid: np.ndarray,
    t0: float,
    t1: float,
    min_valid_fraction: float = 0.3,
    expected_rate: float | None = None,
) -> tuple[float, float]:
    """Mean diameter of valid samples with ``t0 <= t < t1``.

    Returns ``(level, valid_fraction)``. ``level`` is NaN when fewer than
    ``min_valid_fraction`` of the samples in the window are valid. The fraction
    is taken relative to ``expected_rate * (t1 - t0)`` when a rate is given, so
    that dropped frames count as missing rather than shrinking the denominator.
    """
    t = np.asarray(t, dtype=np.float64)
    sel = (t >= t0) & (t < t1)
    n_expected = int(sel.sum()) if expected_rate is None else int(round(expected_rate * (t1 - t0)))
    if n_expected <= 0:
        return float("nan"), 0.0
    good = sel & np.asarray(valid, dtype=bool)
    frac = min(float(good.sum()) / n_expected, 1.0)
    if frac < min_valid_fraction or good.sum() == 0:
        return float("nan"), frac
    return float(np.mean(np.asarray(diameter, dtype=np.float64)[good])), frac


def zscore_within_subject(values: np.ndarray, robust: bool = False) -> np.ndarray:
    """Standardise one subject's values, ignoring NaNs (which stay NaN).

    Pupil diameter in pixels or model-millimetres is not comparable across
    people (camera distance, eye anatomy), so only within-subject variation is
    kept. This uses the subject's own unlabelled trials, which is the same
    transductive convention as Euclidean alignment of the EEG.
    """
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return out
    if robust:
        mu = np.median(v[ok])
        sd = 1.4826 * np.median(np.abs(v[ok] - mu))
    else:
        mu, sd = v[ok].mean(), v[ok].std()
    if not sd > 0:
        out[ok] = 0.0
        return out
    out[ok] = (v[ok] - mu) / sd
    return out


def state_vector(z: np.ndarray, clip: float = 4.0) -> np.ndarray:
    """Conditioning input ``[z, missing]`` of shape (n, 2), float32.

    Missing trials get z = 0 (the subject mean) and missing = 1, so a model
    can learn to ignore them rather than treating them as average arousal.
    """
    z = np.asarray(z, dtype=np.float64)
    missing = ~np.isfinite(z)
    zz = np.clip(np.where(missing, 0.0, z), -clip, clip)
    return np.stack([zz, missing.astype(np.float64)], axis=1).astype(np.float32)


def permute_states(
    state: np.ndarray,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> np.ndarray:
    """Permute state rows across trials, breaking the trial <-> state pairing.

    ``groups`` (e.g. subject ids) restricts the permutation to within each
    group, so every subject keeps exactly its own set of states. ``labels``
    additionally restricts it to within class, which preserves any class
    information the state carries while still breaking the trial-specific
    pairing. The marginal distribution is unchanged in every case.
    """
    state = np.asarray(state)
    n = len(state)
    g = np.zeros(n, dtype=np.int64) if groups is None else np.asarray(groups)
    y = np.zeros(n, dtype=np.int64) if labels is None else np.asarray(labels)
    out = state.copy()
    for key in {(a, b) for a, b in zip(g.tolist(), y.tolist())}:
        idx = np.flatnonzero((g == key[0]) & (y == key[1]))
        out[idx] = state[rng.permutation(idx)]
    return out
