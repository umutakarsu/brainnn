"""Validate the anxiety model against Browning et al. (2015).

Simulates samples spanning the trait-anxiety range on the stable/volatile
task and asks whether higher anxiety goes with a smaller rise in learning
rate under volatility, as published (r = -0.42, n = 30). The relationship is
measured two ways: on the learning rate the simulated brain actually used,
and on the rate a Rescorla-Wagner fit recovers from 90 choices per block,
which is the published measure.

Writes checkpoints/anxiety_validation.json.

Run:
    python scripts/validate_anxiety.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn import anxiety as A  # noqa: E402
from brainnn import learning as L  # noqa: E402
from brainnn.core.phenotypes import NEUROTYPICAL  # noqa: E402

N_STUDIES = 200
N_LARGE = 2000


def main() -> int:
    print("derived parameters across trait anxiety:")
    derived = {}
    for a in (0.0, 0.5, 1.0):
        p = L.derive_learner(A.anxious(NEUROTYPICAL, a))
        derived[str(a)] = {"ne_tonic": A.anxious(NEUROTYPICAL, a).ne_tonic, "ne_gain": p.ne_gain, "beta": p.beta}
        print(f"  anxiety {a:.1f}: tonic NE {derived[str(a)]['ne_tonic']:.2f}, "
              f"phasic NE gain {p.ne_gain:.2f}, beta {p.beta:.2f}")

    # One large sample: what the model's population relationship is.
    large = A.simulate_population(N_LARGE, seed=0)
    large_corr = A.correlations(large)
    lo, hi = large["anxiety"] < 1 / 3, large["anxiety"] > 2 / 3
    thirds = {
        kind: {"low_anxiety": float(large[f"adjustment_{kind}"][lo].mean()),
               "high_anxiety": float(large[f"adjustment_{kind}"][hi].mean())}
        for kind in ("internal", "fitted")
    }
    print(f"\nlarge sample (N = {N_LARGE}):")
    for kind in ("internal", "fitted"):
        c = large_corr[kind]
        print(f"  {kind:8s} log-rate change {c['mean_adjustment']:+.3f} (dz {c['volatility_effect_dz']:+.2f}); "
              f"r with anxiety: change {c['r_adjustment']:+.2f}, mean rate {c['r_mean_learning_rate']:+.2f}, "
              f"volatile {c['r_volatile']:+.2f}, stable {c['r_stable']:+.2f}")
        print(f"           change in low-anxiety third {thirds[kind]['low_anxiety']:+.3f}, "
              f"high-anxiety third {thirds[kind]['high_anxiety']:+.3f}")
    print(f"  r(anxiety, fitted inverse temperature) = {large_corr['r_inverse_temperature']:+.2f}")

    # Many studies of the published size.
    n = A.LITERATURE["n"]
    rows = {"internal": [], "fitted": []}
    sig = {"internal": 0, "fitted": 0}
    vol_sig = 0
    checks = []
    for seed in range(1, N_STUDIES + 1):
        pop = A.simulate_population(n, seed=seed)
        corr = A.correlations(pop)
        checks.append(A.check_against_literature(corr))
        for kind in rows:
            r, p = stats.pearsonr(pop["anxiety"], pop[f"adjustment_{kind}"])
            rows[kind].append(r)
            sig[kind] += bool(p < 0.05 and r < 0)
        vol_sig += bool(stats.ttest_1samp(pop["adjustment_fitted"], 0.0).pvalue < 0.05
                        and pop["adjustment_fitted"].mean() > 0)
    study_sized = {}
    print(f"\n{N_STUDIES} studies of n = {n}; published r = {A.LITERATURE['r_adjustment']}")
    for kind, rs in rows.items():
        rs = np.asarray(rs)
        study_sized[kind] = {
            "r_median": float(np.median(rs)),
            "r_95_range": [float(x) for x in np.percentile(rs, [2.5, 97.5])],
            "fraction_negative": float((rs < 0).mean()),
            "fraction_significant_negative": sig[kind] / N_STUDIES,
            "fraction_at_or_below_published_r": float((rs <= A.LITERATURE["r_adjustment"]).mean()),
        }
        s = study_sized[kind]
        print(f"  {kind:8s} r median {s['r_median']:+.2f} [{s['r_95_range'][0]:+.2f}, {s['r_95_range'][1]:+.2f}], "
              f"significant and negative in {s['fraction_significant_negative']:.0%}, "
              f"as strong as published in {s['fraction_at_or_below_published_r']:.0%}")
    study_sized["fraction_r_inside_literature_ci_fitted"] = float(np.mean([c["r_inside_literature_ci"] for c in checks]))
    study_sized["fraction_volatility_effect_significant_fitted"] = vol_sig / N_STUDIES
    print(f"  fitted learning rate significantly higher in the volatile block in "
          f"{study_sized['fraction_volatility_effect_significant_fitted']:.0%} of studies "
          f"(published: F(1,28) = {A.LITERATURE['volatility_effect_F_1_28']}, dz about {A.literature_volatility_dz():.2f})")

    # Sensitivity to the one task constant, and to individual heterogeneity.
    sensitivity = {}
    for stakes in (1.0, 2.5, 5.0, 10.0):
        c = A.correlations(A.simulate_population(600, seed=3, stakes=stakes))
        sensitivity[f"stakes_{stakes:g}"] = {"r_adjustment_fitted": c["fitted"]["r_adjustment"],
                                             "r_adjustment_internal": c["internal"]["r_adjustment"]}
    for h in (0.0, 2.0):
        c = A.correlations(A.simulate_population(600, seed=3, heterogeneity=h))
        sensitivity[f"heterogeneity_{h:g}"] = {"r_adjustment_fitted": c["fitted"]["r_adjustment"],
                                               "r_adjustment_internal": c["internal"]["r_adjustment"]}
    print("\nsensitivity (N = 600), r of anxiety with the change in log learning rate:")
    for k, v in sensitivity.items():
        print(f"  {k:18s} internal {v['r_adjustment_internal']:+.2f}   fitted {v['r_adjustment_fitted']:+.2f}")

    report = {
        "literature": A.LITERATURE,
        "literature_volatility_dz": A.literature_volatility_dz(),
        "derived_parameters": derived,
        "large_sample": {"n": N_LARGE, "correlations": large_corr, "adjustment_by_anxiety_third": thirds,
                         "check_fitted": A.check_against_literature(large_corr, "fitted"),
                         "check_internal": A.check_against_literature(large_corr, "internal")},
        "study_sized": {"n": n, "n_studies": N_STUDIES, **study_sized},
        "sensitivity": sensitivity,
    }
    out = ROOT / "checkpoints" / "anxiety_validation.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
