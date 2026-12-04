"""Run the IC-LEM closed-loop stimulation experiment.

Calibrates on sham runs (separate seeds), then for each evaluation seed runs the
pathological circuit under sham, three closed-loop controllers, and for each
controller an energy-matched continuous control and a yoked (time-shifted
replay) control.  Reports time in the target band, energy, charge and switches
with bootstrap confidence intervals over seeds, plus field-only selectivity.

Writes checkpoints/iclem_results.json (or --out).

Run:
    python scripts/run_iclem.py --seeds 10 --duration 61 --workers 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn.implant import circuit as C  # noqa: E402
from brainnn.implant import experiment as E  # noqa: E402

CAL_SEED_OFFSET = 1000  # calibration seeds never overlap evaluation seeds


def _seed_job(seed, duration, cal):
    return seed, E.run_seed(seed, duration, cal)


def _ablation_job(seed, duration, cal):
    return seed, E.run_ablation_seed(seed, duration, cal)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--duration", type=float, default=61.0, help="seconds per run, including 1 s warm-up")
    ap.add_argument("--cal-seeds", type=int, default=3)
    ap.add_argument("--cal-duration", type=float, default=31.0)
    ap.add_argument("--ablation-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "iclem_results.json")
    args = ap.parse_args()

    t0 = time.time()
    cal = E.calibrate(range(CAL_SEED_OFFSET, CAL_SEED_OFFSET + args.cal_seeds), args.cal_duration)
    print(f"calibration ({time.time() - t0:.0f} s): " + json.dumps(cal, indent=1))

    seeds = list(range(args.seeds))
    with get_context("spawn").Pool(args.workers) as pool:
        per_seed = dict(pool.imap_unordered(partial(_seed_job, duration=args.duration, cal=cal), seeds))
        ablation = dict(pool.imap_unordered(
            partial(_ablation_job, duration=args.duration, cal=cal), seeds[: args.ablation_seeds]))
    ordered = [per_seed[s] for s in seeds]
    summary = E.summarise(ordered)
    abl = [ablation[s] for s in seeds[: args.ablation_seeds]]

    def fmt(d, scale=1.0, nd=1):
        return f"{d['mean'] * scale:.{nd}f} [{d['ci_low'] * scale:.{nd}f}, {d['ci_high'] * scale:.{nd}f}]"

    print(f"\n{args.seeds} seeds x {args.duration - 1:.0f} s; mean [95% bootstrap CI]")
    print(f"{'condition':18s} {'in band %':>18s} {'above %':>18s} {'below %':>18s} "
          f"{'PN Hz (episode)':>18s} {'energy uJ/s':>20s} {'charge uC/s':>18s} {'switches/min':>16s}")
    for cond, m in summary["conditions"].items():
        print(f"{cond:18s} {fmt(m['time_in_band'], 100):>18s} {fmt(m['time_above_band'], 100):>18s} "
              f"{fmt(m['time_below_band'], 100):>18s} {fmt(m['pn_rate_episode_hz'], 1, 2):>18s} "
              f"{fmt(m['energy_uj_per_s']):>20s} {fmt(m['charge_nc_per_s'], 1e-3):>18s} "
              f"{fmt(m['switches_per_min']):>16s}")
    print("\npaired differences in time in band (percentage points):")
    for k, m in summary["paired_differences"].items():
        print(f"  {k:28s} {fmt(m['time_in_band'], 100)}")

    selectivity = E.selectivity_over_seeds(seeds)
    print("\nstatic selectivity at 50% target recruitment (mean over seeds):")
    for name, s in selectivity.items():
        print(f"  {name:12s} amplitude {fmt(s['amplitude_ua'], 1e-3, 2)} mA   off-target "
              f"{fmt(s['off_target'], 100)} %   energy/pulse {fmt(s['energy_per_pulse_uj'], 1, 2)} uJ")

    result = {
        "design": {"seeds": seeds, "duration_s": args.duration, "warmup_s": 1.0,
                   "healthy": E.HEALTHY, "pathological": E.PATHOLOGICAL,
                   "params": asdict(C.CircuitParams()), "provenance": C.PROVENANCE},
        "calibration": cal,
        "summary": summary,
        "per_seed": ordered,
        "ablation_no_blanking_onoff": {"per_seed": abl,
                                       "time_in_band": E.mean_ci([a["time_in_band"] for a in abl]),
                                       "duty": E.mean_ci([a["duty"] for a in abl])},
        "selectivity": selectivity,
        "flat_four_corner_array": E.flat_array_profile(),
        "temporal_interference_field_only": E.ti_focality(),
        "wall_time_s": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"\nablation (no blanking, on/off): time in band {fmt(result['ablation_no_blanking_onoff']['time_in_band'], 100)} %, "
          f"duty {fmt(result['ablation_no_blanking_onoff']['duty'], 100)} %")
    print(f"wrote {args.out}  ({result['wall_time_s']:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
