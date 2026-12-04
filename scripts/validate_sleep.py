"""Validate the sleep-deprivation model against the PVT literature.

Checks, all against values read from Basner & Dinges (2011, full text) unless
noted:

1. Total sleep deprivation (33 h, N = 31, a 10-min PVT every 2 h): paired
   effect size of each PVT outcome against Table 2, and the raw within-subject
   differences against Table 4.
2. Time course: at which test the group is worst (published: 25 or 27 h
   awake), and whether lapses grow linearly with wakefulness beyond 15.84 h
   (Van Dongen et al. 2003, abstract).
3. Time on task: lapse effect size for the first 5 min against the full 10
   min (published: lapse metrics profit from longer tests in TSD).
4. Partial sleep deprivation (five nights of 4 h in bed, N = 43).
5. Sensitivity of the TSD result to the assumed spread of individual
   vulnerability, which no source read here pins down.

Nothing is tuned to these outputs; the one calibrated constant is solved
against Ratcliff & Van Dongen's (2011) drift ratio (see brainnn.sleep).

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

N_STUDIES = 20  # independent simulated studies, to show sampling spread

#: Medians over 20 simulated studies from the v0.1 model (commit 952ec2e),
#: copied from the checkpoint it wrote, for the before/after table.
V0_1 = {
    "lapses": {"rested": 0.017, "deprived": 3.774, "effect_size_median": 0.575},
    "mean_speed": {"rested": 3.705, "deprived": 3.352, "effect_size_median": 1.423},
    "slowest10_speed": {"rested": 2.999, "deprived": 2.351, "effect_size_median": 1.480},
    "mean_rt": {"rested": 274.1, "deprived": 324.2, "effect_size_median": 0.826},
    "median_rt": {"rested": 270.4, "deprived": 299.2, "effect_size_median": 1.117},
    "fastest10_rt": {"rested": 227.2, "deprived": 238.0, "effect_size_median": 1.435},
}


def summarise(studies: list, published: dict) -> dict:
    out = {}
    for m in S.PVT_METRICS:
        es = np.array([st[m]["effect_size"] for st in studies])
        pub = published.get(m)
        out[m] = {
            "rested": float(np.mean([st[m]["rested"] for st in studies])),
            "deprived": float(np.mean([st[m]["deprived"] for st in studies])),
            "difference_mean": float(np.mean([st[m]["difference_mean"] for st in studies])),
            "difference_sd": float(np.mean([st[m]["difference_sd"] for st in studies])),
            "effect_size_median": float(np.median(es)),
            "effect_size_min": float(es.min()), "effect_size_max": float(es.max()),
            "published_effect_size": pub[0] if pub else None,
            "published_ci": list(pub[1:]) if pub else None,
            "fraction_of_studies_inside_published_ci":
                float(np.mean((es >= pub[1]) & (es <= pub[2]))) if pub else None,
        }
    return out


def show(title: str, table: dict) -> None:
    print(f"\n{title}")
    print(f"{'metric':18s} {'rested':>8s} {'deprived':>9s}   effect size median [min, max]   published (95% CI)")
    for m, r in table.items():
        pub = (f"{r['published_effect_size']:.2f} ({r['published_ci'][0]:.2f}; {r['published_ci'][1]:.2f})"
               if r["published_effect_size"] is not None else "-")
        print(f"{m:18s} {r['rested']:8.2f} {r['deprived']:9.2f}   "
              f"{r['effect_size_median']:+.2f} [{r['effect_size_min']:+.2f}, {r['effect_size_max']:+.2f}]"
              f"            {pub}")


def main() -> int:
    gain_check = S.calibration_drift_ratio(S.CALIBRATED_GAIN)

    # 1. total sleep deprivation
    studies = [S.deprivation_study(seed=seed, return_tests=True) for seed in range(N_STUDIES)]
    checks = [S.check_against_literature(st) for st in studies]
    tsd = summarise(studies, S.LITERATURE["tsd"])
    show("Total sleep deprivation, 33 h, N = 31", tsd)
    beats = {m: float(np.mean([c["beats_mean_and_median_rt"][m] for c in checks]))
             for m in S.LITERATURE["sensitive_metrics"]}
    print("fraction of studies in which the metric beats both mean and median RT:", beats)

    # 2. time course across the 17 tests, pooled over studies and participants
    hours = sorted(studies[0]["_tests"][0])
    course = {}
    for h in hours:
        tests = [p[h] for st in studies for p in st["_tests"]]
        course[h] = {"excess_pressure": S.excess_pressure(h),
                     "lapses": float(np.mean([t["lapses"] for t in tests])),
                     "mean_speed": float(np.mean([t["mean_speed"] for t in tests]))}
    worst = max(course, key=lambda h: course[h]["lapses"])
    beyond = [h for h in hours if h > S.CRITICAL_WAKE_H]
    xs = np.array([h - S.CRITICAL_WAKE_H for h in beyond])
    ys = np.array([course[h]["lapses"] for h in beyond])
    slope, intercept = np.polyfit(xs, ys, 1)
    r2 = float(np.corrcoef(xs, ys)[0, 1] ** 2)
    print(f"\nworst test: {worst} h awake (published: 25 or 27 h)")
    print(f"lapses vs wakefulness beyond {S.CRITICAL_WAKE_H} h: slope {slope:.2f}/h, R^2 {r2:.2f}")

    # 3. time on task: first 5 min only
    short = [S.deprivation_study(seed=seed, duration_s=300.0) for seed in range(N_STUDIES)]
    tot = {
        "lapses_effect_size_5min": float(np.median([s["lapses"]["effect_size"] for s in short])),
        "lapses_effect_size_10min": tsd["lapses"]["effect_size_median"],
        "lapse_difference_5min": float(np.mean([s["lapses"]["difference_mean"] for s in short])),
        "lapse_difference_10min": tsd["lapses"]["difference_mean"],
        "published": "lapse difference, its SD and the lapse effect size all grow with test duration in TSD",
    }
    print(f"lapse effect size, first 5 min vs 10 min: {tot['lapses_effect_size_5min']:.2f} vs "
          f"{tot['lapses_effect_size_10min']:.2f}; lapse difference {tot['lapse_difference_5min']:.2f} "
          f"vs {tot['lapse_difference_10min']:.2f}")

    # 4. partial sleep deprivation
    psd_studies = [S.partial_deprivation_study(seed=seed) for seed in range(N_STUDIES)]
    psd = summarise(psd_studies, S.LITERATURE["psd"])
    show("Partial sleep deprivation, 5 nights of 4 h in bed, N = 43", psd)
    print("excess pressure at the daytime tests:", psd_studies[0]["_excess_pressure"])

    # 5. sensitivity to the assumed vulnerability spread (not used to choose it)
    sensitivity = {}
    for sd in (0.0, 0.25, 0.5, 0.75):
        runs = [S.deprivation_study(seed=seed, vulnerability_sd=sd) for seed in range(N_STUDIES)]
        sensitivity[str(sd)] = {m: float(np.median([r[m]["effect_size"] for r in runs]))
                                for m in S.PVT_METRICS}
    print("\nTSD effect size medians by assumed vulnerability SD (0.5 is the default):")
    for sd, row in sensitivity.items():
        print(f"  {sd:>4s}  " + "  ".join(f"{m}={v:.2f}" for m, v in row.items()))

    caffeine = S.deprivation_study(seed=0, caffeine=1.0)
    for st in studies:
        st.pop("_tests")
    report = {
        "model_version": "0.2",
        "literature": S.LITERATURE,
        "calibration": {
            "target_drift_ratio": S.RATCLIFF_DRIFT_RATIO,
            "source": "Ratcliff & Van Dongen 2011, Table 3 (full text)",
            "gain": S.CALIBRATED_GAIN,
            "achieved_drift_ratio": gain_check,
        },
        "n_studies": N_STUDIES,
        "tsd": {
            "n_participants": 31,
            "metrics": tsd,
            "fraction_beating_mean_and_median_rt": beats,
            "fraction_full_ordering": float(np.mean([c["ordering_ok"] for c in checks])),
            "published_differences": S.LITERATURE["tsd_differences"],
            "time_course_group_average": course,
            "worst_test_hours_awake": worst,
            "published_worst_test_hours_awake": [25, 27],
            "lapses_vs_excess_wakefulness": {
                "critical_wake_h": S.CRITICAL_WAKE_H, "slope_per_h": float(slope),
                "intercept": float(intercept), "r_squared": r2,
                "published": S.LITERATURE["excess_wakefulness"],
            },
            "time_on_task": tot,
            "sensitivity_to_vulnerability_sd": sensitivity,
            "caffeine_lapses_deprived": {"none": studies[0]["lapses"]["deprived"],
                                         "caffeine": caffeine["lapses"]["deprived"]},
        },
        "psd": {
            "n_participants": 43,
            "metrics": psd,
            "published_differences": S.LITERATURE["psd_differences"],
            "excess_pressure_at_tests": psd_studies[0]["_excess_pressure"],
        },
        "v0_1": {"metrics": V0_1, "diagnosis": S.DIAGNOSIS_V0_1},
    }
    out = ROOT / "checkpoints" / "sleep_validation.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nfull ordering reproduced in {report['tsd']['fraction_full_ordering']:.0%} of studies")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
