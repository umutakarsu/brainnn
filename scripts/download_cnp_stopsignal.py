"""Download the stop-signal behavioural files of the UCLA CNP dataset.

OpenNeuro ds000030 (Poldrack et al. 2016, *Scientific Data* 3:160110), served
without login from the public OpenNeuro bucket. Only ``participants.tsv`` and
the per-participant ``*_task-stopsignal_events.tsv`` files of the ADHD and
CONTROL groups are fetched (a few kB each); no imaging data.

Run:
    python scripts/download_cnp_stopsignal.py [--out DIR]

The default output directory is ``data/cnp_ds000030`` in the main checkout,
which is git-ignored. Nothing here is committed.
"""

from __future__ import annotations

import argparse
import csv
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://s3.amazonaws.com/openneuro.org/ds000030"
DEFAULT_OUT = Path("/Users/umutakarsu/brainnn/data/cnp_ds000030")
GROUPS = ("ADHD", "CONTROL")


def _fetch(url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        return "cached"
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        return f"http {e.code}"
    except Exception as e:  # network errors: report, do not crash the batch
        return f"error {type(e).__name__}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    for name in ("participants.tsv", "task-stopsignal_bold.json", "README"):
        print(name, _fetch(f"{BASE}/{name}", out / name))

    with open(out / "participants.tsv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if r["diagnosis"] in GROUPS]

    def one(row: dict) -> tuple[str, str]:
        sub = row["participant_id"]
        rel = f"{sub}/func/{sub}_task-stopsignal_events.tsv"
        return sub, _fetch(f"{BASE}/{rel}", out / rel)

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, rows))

    counts: dict[str, int] = {}
    for sub, status in results:
        counts[status] = counts.get(status, 0) + 1
        if status not in ("ok", "cached"):
            print(f"  {sub}: {status}")
    print(f"{len(rows)} ADHD/CONTROL participants; fetch status: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
