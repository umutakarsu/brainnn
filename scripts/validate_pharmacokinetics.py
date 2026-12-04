"""Validate the pharmacokinetic layer.

1. For every drug and formulation: simulated Tmax against the label Tmax, and
   how long concentration and effect stay above half of their peak, with the
   effect-vs-time curve over 14 h.
2. Untuned cross-checks against label numbers that were *not* used to set
   parameters: the Concerta/Ritalin Cmax ratio, the time of the intact
   lisdexamfetamine peak, and the published durations of effect for Concerta
   (12 h) and lisdexamfetamine (13-14 h).
3. One behavioural check through the existing reaction-time model: RT
   variability and lapse fraction of the ADHD-combined phenotype across the
   day after a single morning dose of immediate-release methylphenidate, OROS
   methylphenidate, or lisdexamfetamine.

The Emax mapping from concentration to model-parameter change is illustrative,
not fitted, so everything downstream of it (effect durations, the behavioural
table) shows what the model does, not what the drugs do. Tmax agreement for
Bateman formulations is true by construction (ka is solved from label Tmax).

Writes checkpoints/pk_validation.json.

Run:
    python scripts/validate_pharmacokinetics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn import pharmacokinetics as PK  # noqa: E402
from brainnn.behavior import iiv_metrics, jitter_phenotype, simulate_session  # noqa: E402
from brainnn.core.phenotypes import get_phenotype  # noqa: E402

HOURS = [0.5, 1, 2, 3, 4, 6, 8, 10, 12, 14]
N_PARTICIPANTS = 24
N_TRIALS = 200
ARMS = {
    "unmedicated": None,
    "methylphenidate_ir": ("methylphenidate", "ir"),
    "methylphenidate_oros": ("methylphenidate", "oros"),
    "lisdexamfetamine": ("lisdexamfetamine", "capsule"),
}


def behavioural_check() -> dict:
    base = get_phenotype("adhd_combined")
    people = [jitter_phenotype(base, np.random.default_rng(7_000 + p)) for p in range(N_PARTICIPANTS)]
    out = {}
    for arm, spec in ARMS.items():
        out[arm] = {}
        for h in HOURS:
            sd, cv, mean, lapse = [], [], [], []
            for p, person in enumerate(people):
                pheno = person if spec is None else PK.phenotype_at(person, spec[0], h, spec[1])
                # same seed in every arm and hour: differences are due to the phenotype only
                s = simulate_session(pheno, n_trials=N_TRIALS, seed=p)
                m = iiv_metrics(s["rt"])
                sd.append(m["sd_rt"]); cv.append(m["cv"]); mean.append(m["mean_rt"])
                lapse.append(float(s["lapse"].mean()))
            out[arm][str(h)] = {
                "effect": 0.0 if spec is None else float(PK.effect_at(spec[0], h, spec[1])),
                "sd_rt_ms": float(np.mean(sd)), "cv": float(np.mean(cv)),
                "mean_rt_ms": float(np.mean(mean)), "lapse_fraction": float(np.mean(lapse)),
            }
    return out


def main() -> int:
    grid = np.arange(0.0, 14.0 + 1e-9, 0.25)
    profiles, curves = {}, {}
    print(f"{'drug/formulation':28s} {'Tmax label':>10s} {'sim':>6s} {'t1/2':>6s} "
          f"{'conc>50% peak (h)':>18s} {'effect>50% peak (h)':>20s}")
    for med, forms in PK.FORMULATIONS.items():
        for key in forms:
            s = PK.profile_summary(med, key)
            name = f"{med}/{key}"
            profiles[name] = s
            curves[name] = {"hours": grid.tolist(),
                            "effect": np.asarray(PK.effect_at(med, grid, key)).tolist()}
            c, e = s["concentration_above_half_peak"], s["effect_above_half_peak"]
            print(f"{name:28s} {s['label_tmax_h']:10.2f} {s['simulated_tmax_h']:6.2f} "
                  f"{s['label_half_life_h']:6.2f} "
                  f"{c['onset_h']:6.2f}-{c['offset_h']:5.2f} ({c['duration_h']:5.2f}) "
                  f"{e['onset_h']:6.2f}-{e['offset_h']:5.2f} ({e['duration_h']:5.2f})")

    tmax_err = {n: abs(s["simulated_tmax_h"] - s["label_tmax_h"]) for n, s in profiles.items()}

    t = np.arange(0.0, 24.0, 0.01)
    ldx_prodrug_tmax = float(t[np.argmax(PK.prodrug_concentration("lisdexamfetamine", t))])
    oros, ir = profiles["methylphenidate/oros"], profiles["methylphenidate/ir"]
    ldx, amp = profiles["lisdexamfetamine/capsule"], profiles["amphetamine/ir"]
    cross = {
        "concerta18_over_ritalin10_cmax": {
            "simulated": oros["cmax_relative_to_reference"],
            "label": 3.7 / 4.3,
            "note": "label values are from two different studies (Concerta Table 7; Ritalin 12.3)",
        },
        "lisdexamfetamine_intact_prodrug_tmax_h": {
            "simulated": ldx_prodrug_tmax, "label": 1.0,
            "note": "Vyvanse label ~1 h; Ermer 2016 1.0-2.1 h",
        },
        "lisdexamfetamine_minus_amphetamine_ir_tmax_h": {
            "simulated": ldx["simulated_tmax_h"] - amp["simulated_tmax_h"],
            "published": "about 1 h later (Ermer 2016, LDX 100 mg vs d-amphetamine 40 mg)",
            "note": "follows from the two label Tmax values used as inputs",
        },
        "duration_of_effect_h": {
            name: {"published": profiles[name]["label_duration_h"],
                   "simulated_effect_above_half_peak_until_h":
                       profiles[name]["effect_above_half_peak"]["offset_h"],
                   "simulated_concentration_above_half_peak_until_h":
                       profiles[name]["concentration_above_half_peak"]["offset_h"]}
            for name in profiles if profiles[name]["label_duration_h"] is not None
        },
        "methylphenidate_ir_effect_above_half_peak_until_h": ir["effect_above_half_peak"]["offset_h"],
    }
    print("\ncross-checks not used to set parameters:")
    print(json.dumps(cross, indent=2))

    behaviour = behavioural_check()
    print(f"\nADHD-combined, N = {N_PARTICIPANTS}, {N_TRIALS} trials; SD of RT (ms) by hours since dose")
    print(f"{'arm':22s} " + " ".join(f"{h:>6}" for h in HOURS))
    for arm, rows in behaviour.items():
        print(f"{arm:22s} " + " ".join(f"{rows[str(h)]['sd_rt_ms']:6.1f}" for h in HOURS))
    print("lapse fraction")
    for arm, rows in behaviour.items():
        print(f"{arm:22s} " + " ".join(f"{rows[str(h)]['lapse_fraction']:6.3f}" for h in HOURS))

    report = {
        "caveat": ("The Emax mapping from concentration to model-parameter change is illustrative, "
                   "not fitted. Tmax agreement is by construction: absorption constants are solved "
                   "from label Tmax and half-life."),
        "duration_definition": "time during which the quantity exceeds 50% of its own peak "
                               "(single dose, 72 h horizon)",
        "profiles": profiles,
        "max_abs_tmax_error_h": max(tmax_err.values()),
        "cross_checks": cross,
        "effect_curves_0_14h": curves,
        "behaviour": {"phenotype": "adhd_combined", "n_participants": N_PARTICIPANTS,
                      "n_trials": N_TRIALS, "rt_model": "hyperbolic (default RTParams)",
                      "by_arm_and_hour": behaviour},
        "provenance": PK.PROVENANCE,
    }
    out = ROOT / "checkpoints" / "pk_validation.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nmax |simulated Tmax - label Tmax| = {report['max_abs_tmax_error_h']:.3f} h")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
