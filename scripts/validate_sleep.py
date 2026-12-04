"""Validate the sleep-deprivation model against the PVT literature.

Simulates a 33 h total-sleep-deprivation study (N = 31, a PVT every 2 h) and
compares the paired effect size of each PVT outcome with the pattern reported
by Basner & Dinges (2011): lapse and response-speed metrics discriminate
sleep-deprived from rested performance better than mean or median RT.

Writes checkpoints/sleep_validation.json.

Run:
    python scripts/validate_sleep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn import sleep as S  # noqa: E402
from brainnn.core.phenotypes import get_phenotype  # noqa: E402

N_STUDIES = 20  # independent simulated studies, to show sampling spread


def main() -> int:
    studies = [S.deprivation_study(n_participants=31, seed=seed) for seed in range(N_STUDIES)]
    checks = [S.check_against_literature(st) for st in studies]

    print(f"{'metric':17s} {'rested':>8s} {'deprived':>9s}   effect size, median [min, max] over {N_STUDIES} studies")
    metrics = {}
    for m in S.PVT_METRICS:
        es = np.array([st[m]["effect_size"] for st in studies])
        metrics[m] = {
            "rested": float(np.mean([st[m]["rested"] for st in studies])),
            "deprived": float(np.mean([st[m]["deprived"] for st in studies])),
            "effect_size_median": float(np.median(es)),
            "effect_size_min": float(es.min()), "effect_size_max": float(es.max()),
        }
        r = metrics[m]
        print(f"{m:17s} {r['rested']:8.2f} {r['deprived']:9.2f}   "
              f"{r['effect_size_median']:+.2f} [{r['effect_size_min']:+.2f}, {r['effect_size_max']:+.2f}]")

    beats = {m: float(np.mean([c["beats_mean_and_median_rt"][m] for c in checks]))
             for m in S.LITERATURE["sensitive_metrics"]}
    print("\nfraction of studies in which the metric beats both mean and median RT:")
    for m, f in beats.items():
        print(f"  {m:17s} {f:.0%}")
    print(f"published band for these metrics: {S.LITERATURE['sensitive_band']}")

    nt = get_phenotype("neurotypical")
    course = {}
    for h in range(2, 34, 2):
        tests = [S.pvt_metrics(S.simulate_pvt(nt, h, seed=s)) for s in range(200)]
        course[h] = {"excess_pressure": S.excess_pressure(h),
                     "lapses": float(np.mean([t["lapses"] for t in tests])),
                     "mean_speed": float(np.mean([t["mean_speed"] for t in tests]))}

    caffeine = S.deprivation_study(n_participants=31, seed=0, caffeine=1.0)
    report = {
        "literature": S.LITERATURE,
        "n_studies": N_STUDIES, "n_participants": 31,
        "metrics": metrics,
        "fraction_beating_mean_and_median_rt": beats,
        "fraction_full_ordering": float(np.mean([c["ordering_ok"] for c in checks])),
        "time_course_group_average": course,
        "caffeine_lapses_deprived": {"none": studies[0]["lapses"]["deprived"],
                                     "caffeine": caffeine["lapses"]["deprived"]},
    }
    out = ROOT / "checkpoints" / "sleep_validation.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nfull ordering reproduced in {report['fraction_full_ordering']:.0%} of studies")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
