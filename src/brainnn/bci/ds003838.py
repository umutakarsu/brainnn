"""OpenNeuro ds003838: EEG + pupillometry in an auditory digit-span task.

Pavlov, Kasanov, Kosachenko, Kotyusov & Busch (2022), Sci Data 9:325,
https://doi.org/10.1038/s41597-022-01414-2. CC0.

Facts checked against the dataset itself (README, sidecars, events files):

    - 86 participants; 65 have EEG, 84 have pupillometry, 64 have both.
    - EEG: 63 channels (actiCHamp, reference FCz, ground Fpz), 1000 Hz, stored
      as EEGLAB .set in MATLAB 7.3 (HDF5) format, about 1.6 GB per subject.
    - Pupil: Pupil Labs Pupil Core, both eyes, 120 Hz, a ~1.9 GB TSV per
      subject (2D and 3D detector rows for each eye, then a gaze section).
    - Task: 162 sequences per subject in 9 blocks. Each block is 3 control
      (passive listening) sequences, 12 memory sequences, 3 control sequences.
      Sequences have 5, 9 or 13 spoken digits, 2 s onset-to-onset. Every
      sequence is preceded by an instruction (memorise / just listen) and a
      3 s baseline. 54 control and 108 memory sequences in total.

The whole dataset is about 270 GB, so this module does not download files.
It reads only the byte ranges it needs over HTTP: the HDF5 chunks that cover
the requested EEG windows, and the rows of the pupil TSV that fall inside the
requested time windows (the pupil section is sorted by timestamp, so the rows
are found by bisection on byte offsets).
"""

from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

BUCKET = "https://s3.amazonaws.com/openneuro.org/ds003838"
EEG_SFREQ = 1000.0
PUPIL_SFREQ = 120.0
USER_AGENT = "python-urllib (research data client)"

# Columns of the pupil TSV that are used (0-based), verified on the header.
PUPIL_COLUMNS = {"pupil_timestamp": 0, "eye_id": 2, "confidence": 3, "diameter": 6,
                 "method": 7, "diameter_3d": 13, "blink": 35}


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@dataclass
class Sequence:
    """One digit sequence (a "trial" in the paper)."""

    task: str                     # "memory" or "control"
    length: int                   # 5, 9 or 13
    onsets: list[float] = field(default_factory=list)   # one per digit, file's own unit
    correct: list[int] = field(default_factory=list)    # per digit, memory only (else -1)

    @property
    def complete(self) -> bool:
        return len(self.onsets) == self.length


def decode_trigger(code: str) -> tuple[str, int, int, int] | None:
    """Trigger code -> (task, position, length, correct).

    Control digits are ``50PPLL`` and memory digits ``60PPLLC`` (PP position,
    LL sequence length, C = 1 if the digit was later recalled correctly).
    Returns None for anything else (e.g. the ``boundary`` row).
    """
    code = str(code).strip()
    if len(code) == 6 and code.startswith("50") and code.isdigit():
        return "control", int(code[2:4]), int(code[4:6]), -1
    if len(code) == 7 and code.startswith("60") and code.isdigit():
        return "memory", int(code[2:4]), int(code[4:6]), int(code[6])
    return None


def parse_sequences(codes: list[str], times: list[float]) -> list[Sequence]:
    """Group per-digit events into sequences. A sequence starts at position 1."""
    seqs: list[Sequence] = []
    for code, t in zip(codes, times):
        dec = decode_trigger(code)
        if dec is None:
            continue
        task, pos, length, corr = dec
        if pos == 1:
            seqs.append(Sequence(task=task, length=length))
        if not seqs:
            continue
        s = seqs[-1]
        if s.task != task or s.length != length or pos != len(s.onsets) + 1:
            continue  # out-of-order digit: leaves the sequence incomplete
        s.onsets.append(float(t))
        s.correct.append(corr)
    return seqs


def read_events_tsv(text: str, time_column: str, code_column: str) -> tuple[list[str], list[float]]:
    """Read (codes, times) from a BIDS events TSV given as text."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0].split("\t")
    ti, ci = header.index(time_column), header.index(code_column)
    codes, times = [], []
    for ln in lines[1:]:
        parts = ln.split("\t")
        try:
            t = float(parts[ti])
        except ValueError:
            continue
        codes.append(parts[ci].strip())
        times.append(t)
    return codes, times


# ---------------------------------------------------------------------------
# HTTP range reading
# ---------------------------------------------------------------------------

_POOL = None
_POOL_LOCK = threading.Lock()


def _pool():
    """Shared keep-alive connection pool (a TLS handshake per request is the main latency)."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            import urllib3
            _POOL = urllib3.PoolManager(maxsize=64, block=False, headers={"User-Agent": USER_AGENT},
                                        timeout=urllib3.Timeout(connect=20, read=60), retries=False)
        return _POOL


def http_get(url: str, start: int | None = None, stop: int | None = None, retries: int = 6) -> bytes:
    """GET a URL, or the byte range [start, stop) of it, with retries."""
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    last: object = None
    for attempt in range(retries):
        try:
            r = _pool().request("GET", url, headers=headers)
            if r.status in (200, 206):
                return r.data
            last = f"HTTP {r.status}"
        except Exception as e:  # noqa: BLE001 - network errors are retried
            last = e
        time.sleep(0.5 * attempt)
    raise OSError(f"failed to fetch {url} [{start}:{stop}]: {last}")


def http_size(url: str) -> int:
    r = _pool().request("HEAD", url)
    return int(r.headers["Content-Length"])


class RangeFile(io.RawIOBase):
    """Read-only seekable file over a ``fetch(start, stop) -> bytes`` function.

    Blocks are cached, and :meth:`prefetch` fills the cache for a list of byte
    ranges with many parallel requests, which is what makes reading scattered
    HDF5 chunks over a slow per-connection link practical.
    """

    def __init__(self, fetch, size: int, block_size: int = 32 * 1024) -> None:
        super().__init__()
        self._fetch = fetch
        self.size = size
        self.block_size = block_size
        self._cache: dict[int, bytes] = {}
        self._lock = threading.Lock()
        self._pos = 0
        self.bytes_fetched = 0

    @classmethod
    def from_url(cls, url: str, size: int | None = None, **kw) -> "RangeFile":
        size = http_size(url) if size is None else size
        return cls(lambda a, b: http_get(url, a, b), size, **kw)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset if whence == 0 else (self._pos + offset if whence == 1 else self.size + offset)
        return self._pos

    def _block(self, i: int) -> bytes:
        with self._lock:
            blk = self._cache.get(i)
        if blk is None:
            a = i * self.block_size
            blk = self._fetch(a, min(self.size, a + self.block_size))
            with self._lock:
                if i not in self._cache:
                    self._cache[i] = blk
                    self.bytes_fetched += len(blk)
        return blk

    def prefetch(self, ranges: list[tuple[int, int]], threads: int = 32) -> None:
        bs = self.block_size
        blocks = sorted({i for a, b in ranges for i in range(max(a, 0) // bs, (min(b, self.size) - 1) // bs + 1)
                         if i not in self._cache})
        if blocks:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(self._block, blocks))

    def read_range(self, start: int, stop: int) -> bytes:
        start, stop = max(start, 0), min(stop, self.size)
        out = bytearray()
        while start + len(out) < stop:
            p = start + len(out)
            blk = self._block(p // self.block_size)
            off = p % self.block_size
            out += blk[off:off + stop - p]
        return bytes(out)

    def readinto(self, buf) -> int:
        data = self.read_range(self._pos, self._pos + len(buf))
        buf[:len(data)] = data
        self._pos += len(data)
        return len(data)


# ---------------------------------------------------------------------------
# EEG
# ---------------------------------------------------------------------------

def read_eeg_windows(f: RangeFile, windows: list[tuple[int, int]], threads: int = 32,
                     max_extrapolate: int = 64) -> list[np.ndarray]:
    """Read sample windows [start, stop) from an EEGLAB v7.3 .set file.

    Returns one (n_channels, n_samples) float32 array per window. Only the
    HDF5 chunks covering the windows are fetched. Asking HDF5 where a chunk
    lives costs a few sequential requests, so that is done only for "anchor"
    chunks; chunks are written in time order and are nearly equal in size, so
    the position of a window up to ``max_extrapolate`` chunks after an anchor
    is extrapolated (with a safety margin). Those byte ranges are fetched in
    parallel and the real read is then served mostly from cache; anything the
    estimate missed is fetched on demand, so the result is exact either way.
    """
    import h5py

    with h5py.File(f, "r") as h:
        d = h["data"]                      # stored (n_samples, n_channels)
        n = d.shape[0]
        rows = d.chunks[0]
        ranges = []
        anchor = None                      # (chunk index, byte offset, byte size)
        for a, b in sorted(windows):
            a, b = max(a, 0), min(b, n)
            c0, c1 = a // rows, (b - 1) // rows
            if anchor is None or not 0 <= c0 - anchor[0] <= max_extrapolate:
                info = d.id.get_chunk_info_by_coord((c0 * rows, 0))
                anchor = (c0, info.byte_offset, info.size)
            est = anchor[1] + (c0 - anchor[0]) * anchor[2]
            span = (c1 - c0 + 1) * anchor[2]
            margin = 40 * 1024 + int(0.03 * ((c1 - anchor[0] + 1) * anchor[2]))
            ranges.append((est - margin, est + span + margin))
        f.prefetch(ranges, threads=threads)
        return [np.ascontiguousarray(d[max(a, 0):min(b, n)].T, dtype=np.float32) for a, b in windows]


def filter_eeg(x: np.ndarray, sfreq: float = EEG_SFREQ, band: tuple[float, float] = (1.0, 40.0)) -> np.ndarray:
    """Linear detrend then zero-phase 4th-order Butterworth band-pass, (channels, samples)."""
    x = signal.detrend(np.asarray(x, dtype=np.float64), axis=1, type="linear")
    sos = signal.butter(4, band, btype="bandpass", fs=sfreq, output="sos")
    return signal.sosfiltfilt(sos, x, axis=1)


def preprocess_eeg_window(
    x: np.ndarray,
    sfreq: float = EEG_SFREQ,
    band: tuple[float, float] = (1.0, 40.0),
    pad_s: float = 0.5,
    decim: int = 8,
) -> np.ndarray:
    """Band-pass, crop the padding and decimate one window.

    ``x`` is (channels, samples) and includes ``pad_s`` seconds on each side
    that absorb the filter's edge transients and are then discarded. With the
    low-pass at 40 Hz, decimating 1000 -> 125 Hz by taking every 8th sample
    does not alias. The recording reference (FCz) is kept: the per-subject
    whitening applied before decoding makes the choice of reference irrelevant.
    """
    x = filter_eeg(x, sfreq, band)
    pad = int(round(pad_s * sfreq))
    x = x[:, pad:x.shape[1] - pad] if pad else x
    return x[:, ::decim].astype(np.float32)


def band_power(x: np.ndarray, sfreq: float, band: tuple[float, float]) -> np.ndarray:
    """Mean periodogram power per channel in a band, for (channels, samples)."""
    x = signal.detrend(np.asarray(x, dtype=np.float64), axis=1, type="linear")
    f, p = signal.periodogram(x, fs=sfreq, window="hann", axis=1)
    sel = (f >= band[0]) & (f <= band[1])
    return p[:, sel].mean(axis=1)


# ---------------------------------------------------------------------------
# Pupil
# ---------------------------------------------------------------------------

def _first_timestamp_after(f: RangeFile, offset: int, probe: int = 2048) -> float:
    """Timestamp of the first complete row starting after ``offset``.

    Rows of the gaze section (which follows the pupil section) have an empty
    first field and count as +inf, which keeps the bisection monotone.
    """
    if offset >= f.size:
        return float("inf")
    chunk = http_get_range(f, offset, min(f.size, offset + probe))
    nl = chunk.find(b"\n")
    if nl < 0 or nl + 1 >= len(chunk):
        return float("inf")
    field0 = chunk[nl + 1:].split(b"\t", 1)[0]
    try:
        return float(field0)
    except ValueError:
        return float("inf")


def http_get_range(f: RangeFile, start: int, stop: int) -> bytes:
    """Uncached range read (probes are tiny and scattered; caching whole blocks would waste bandwidth)."""
    return f._fetch(start, stop)


def find_offset(f: RangeFile, t: float, lo: int = 0, hi: int | None = None, tol: int = 4096) -> int:
    """Byte offset such that every row at or after time ``t`` starts after it."""
    hi = f.size if hi is None else hi
    while hi - lo > tol:
        mid = (lo + hi) // 2
        if _first_timestamp_after(f, mid) < t:
            lo = mid
        else:
            hi = mid
    return lo


def parse_pupil_rows(raw: bytes) -> dict[str, np.ndarray]:
    """Parse a byte slice of the pupil TSV (partial first/last lines dropped).

    Returns arrays ``t, eye, confidence, diameter, diameter_3d, blink, is3d``
    for rows of the pupil section only.
    """
    c = PUPIL_COLUMNS
    lines = raw.split(b"\n")[1:-1]
    out = {k: [] for k in ("t", "eye", "confidence", "diameter", "diameter_3d", "blink", "is3d")}
    for ln in lines:
        p = ln.split(b"\t")
        if len(p) <= c["blink"] or not p[0]:
            continue
        try:
            t = float(p[0])
            eye = int(p[c["eye_id"]])
            conf = float(p[c["confidence"]])
            diam = float(p[c["diameter"]]) if p[c["diameter"]] else np.nan
        except ValueError:
            continue
        d3 = p[c["diameter_3d"]]
        out["t"].append(t)
        out["eye"].append(eye)
        out["confidence"].append(conf)
        out["diameter"].append(diam)
        out["diameter_3d"].append(float(d3) if d3 else np.nan)
        out["blink"].append(p[c["blink"]] == b"1")
        out["is3d"].append(p[c["method"]].startswith(b"3d"))
    return {k: np.asarray(v, dtype=bool if k in ("blink", "is3d") else (np.int64 if k == "eye" else np.float64))
            for k, v in out.items()}


def read_pupil_windows(f: RangeFile, windows: list[tuple[float, float]], threads: int = 32,
                       margin: int = 8192) -> list[dict[str, np.ndarray]]:
    """Rows of the pupil TSV inside each time window [t0, t1)."""

    def one(win: tuple[float, float]) -> dict[str, np.ndarray]:
        t0, t1 = win
        # rows from the two eyes / two detectors interleave with a few ms of
        # jitter, so search slightly wide and filter exactly afterwards
        a = find_offset(f, t0 - 0.1)
        # a 1 s window is ~0.25 MB; bracket the end before bisecting for it
        hi = min(f.size, a + int(1.5e6 * max(t1 - t0, 0.1)) + margin)
        while hi < f.size and _first_timestamp_after(f, hi) < t1 + 0.1:
            hi = min(f.size, hi + int(1e6))
        b = find_offset(f, t1 + 0.1, lo=a, hi=hi)
        rows = parse_pupil_rows(http_get_range(f, a, min(f.size, b + margin)))
        keep = (rows["t"] >= t0) & (rows["t"] < t1)
        return {k: v[keep] for k, v in rows.items()}

    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(one, windows))


def subject_urls(sub: str) -> dict[str, str]:
    base = f"{BUCKET}/sub-{sub}"
    return {
        "eeg": f"{base}/eeg/sub-{sub}_task-memory_eeg.set",
        "eeg_events": f"{base}/eeg/sub-{sub}_task-memory_events.tsv",
        "eeg_channels": f"{base}/eeg/sub-{sub}_task-memory_channels.tsv",
        "pupil": f"{base}/pupil/sub-{sub}_task-memory_pupil.tsv",
        "pupil_events": f"{base}/pupil/sub-{sub}_task-memory_events.tsv",
    }
