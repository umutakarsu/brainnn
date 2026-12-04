"""Validate the Parkinson's ON/OFF model against Frank, Seeberger & O'Reilly (2004).

Simulates controls, patients off medication and patients on medication on the
probabilistic selection task and tests the medication x (choose A / avoid B)
interaction. Also runs the checks that say how much of the result is built
in: the same state-to-learning-rate mapping under a different architecture,
the dependence on individual heterogeneity, and what a study of the published
size would detect.

If the behavioural files of OpenNeuro ds003506 (Brown, Richardson & Cavanagh
2020; CC0) are present under data/ds003506_beh, the within-patient ON/OFF
contrast in those data is computed and compared with the model run on that
task's design. To fetch them (about 0.5 MB):

    https://s3.amazonaws.com/openneuro.org/ds003506/participants.tsv
    https://s3.amazonaws.com/openneuro.org/ds003506/code/BEH/<id>_sess<n>_VVbeh.mat

Writes checkpoints/parkinsons_validation.json.

Run:
    python scripts/validate_parkinsons.py [--data-dir PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn import learning as L  # noqa: E402
from brainnn import parkinsons as P  # noqa: E402

N = 1500      # simulated participants per group, main study
N_SIDE = 400  # per group, side analyses


def default_data_dir() -> Path:
    """data/ds003506_beh next to the repo; for a git worktree, next to the main checkout."""
    local = ROOT / "data" / "ds003506_beh"
    if local.exists():
        return local
    for parent in ROOT.parents:
        cand = parent / "data" / "ds003506_beh"
        if cand.exists():
            return cand
    return local


def model_on_ds003506_design(n_patients: int = 28, n_studies: int = 200, seed: int = 0) -> dict:
    """Within-patient ON minus OFF contrast the model predicts for the ds003506 design.

    Two free-choice pairs (90/10 and 70/30), 60 training trials, 4 test
    presentations of each novel pairing; the same simulated patient is run
    off and on medication with fresh stimuli. The instructed-choice half of
    the real task is not simulated.
    """
    probs = {"A": 0.9, "B": 0.1, "C": 0.7, "D": 0.3}
    kw = dict(probs=probs, pairs=(("A", "B"), ("C", "D")), criteria=None,
              block_trials=20, max_blocks=3, test_reps=4)
    total = n_patients * n_studies
    diff, bias_on, bias_off = np.empty(total), np.empty(total), np.empty(total)
    for i in range(total):
        rng = np.random.default_rng([seed, 5, i])
        person = L.jitter_profile(L.LearnerProfile(P.PARKINSONS), rng)
        res = {}
        for state, prof in (("off", person), ("on", L.apply_medication(person, P.LEVODOPA))):
            r = L.simulate_selection_task(L.derive_learner(prof), rng, **kw)
            res[state] = r["choose_best"] - r["avoid_worst"]
        bias_on[i], bias_off[i], diff[i] = res["on"], res["off"], res["on"] - res["off"]
    per_study = diff.reshape(n_studies, n_patients).mean(axis=1)
    return {
        "design": "2 pairs (90/10, 70/30), 60 training trials, 8 choose and 8 avoid test trials",
        "bias": {"ON": float(bias_on.mean()), "OFF": float(bias_off.mean())},
        "interaction_difference": float(diff.mean()),
        "interaction_dz": float(diff.mean() / diff.std(ddof=1)),
        "study_mean_difference_95_range": [float(x) for x in np.percentile(per_study, [2.5, 97.5])],
    }


def _no_nan(x):
    """Replace NaN (undefined statistics) with null so the file is valid JSON."""
    if isinstance(x, dict):
        return {k: _no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_no_nan(v) for v in x]
    if isinstance(x, (float, np.floating)) and np.isnan(x):
        return None
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=default_data_dir())
    args = ap.parse_args()

    centres = {g: L.derive_learner(P.group_profile(g)) for g in P.GROUPS}
    print("derived learning rates at the group centres (positive / negative):")
    for g, p in centres.items():
        print(f"  {g:8s} {p.alpha_gain:.3f} / {p.alpha_loss:.3f}   beta {p.beta:.2f}")

    study = P.simulate_study(N, seed=0, model="opal")
    summary = P.summarise(study)
    check = P.check_against_literature(summary)
    power = P.study_sized_power(study)

    print(f"\n{'group':8s} {'choose A':>9s} {'avoid B':>8s} {'choose-avoid [95% CI]':>26s} "
          f"{'train trials':>13s} {'excluded':>9s}")
    for g in P.GROUPS:
        r = summary["groups"][g]
        b = r["bias_choose_minus_avoid"]
        print(f"{g:8s} {r['choose_a'][0]:9.3f} {r['avoid_b'][0]:8.3f} "
              f"{b[0]:+10.3f} [{b[1]:+.3f}, {b[2]:+.3f}] {r['training_trials']:13.0f} {r['excluded_fraction']:9.0%}")
    d = summary["effects"]["interaction_d_on_vs_off"]
    print(f"\ninteraction (ON - OFF in choose-avoid): d = {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]; "
          f"published, approx. d = {check['literature_interaction_d_approx']:.2f}")
    print(f"studies of 9 + 9 detecting it at p < .05: {power['fraction_significant']:.0%}; "
          f"showing the full crossover in means: {power['fraction_full_crossover']:.0%}")

    # Same mapping, single-value architecture.
    q_summary = P.summarise(P.simulate_study(N, seed=0, model="q"))
    dq = q_summary["effects"]["interaction_d_on_vs_off"]
    print(f"same mapping, single-value learner: d = {dq[0]:+.2f} [{dq[1]:+.2f}, {dq[2]:+.2f}]")

    # Independent replicates of the main study, to show run-to-run spread.
    replicates = []
    for seed in (1, 2, 3):
        e = P.summarise(P.simulate_study(1000, seed=seed), n_boot=500)["effects"]
        replicates.append({"seed": seed, "n_per_group": 1000, "interaction_d": e["interaction_d_on_vs_off"],
                           "interaction_difference": e["interaction_difference"]})
    print("replicates (1000 per group): d = " + ", ".join(f"{r['interaction_d'][0]:+.2f}" for r in replicates))

    # Dependence on individual heterogeneity.
    hetero = {}
    for h in (0.0, 0.5, 1.0, 2.0):
        s = P.summarise(P.simulate_study(N_SIDE, seed=1, model="opal", heterogeneity=h), n_boot=500)
        hetero[str(h)] = {"interaction_d": s["effects"]["interaction_d_on_vs_off"],
                          "interaction_difference": s["effects"]["interaction_difference"]}
        print(f"heterogeneity x{h:g}: d = {hetero[str(h)]['interaction_d'][0]:+.2f}, "
              f"difference = {hetero[str(h)]['interaction_difference']:+.3f}")

    # Fixed-length training (no criterion), to separate the effect from training length.
    fixed = {}
    for blocks in (2, 6):
        s = P.summarise(P.simulate_study(N_SIDE, seed=2, model="opal", criteria=None, max_blocks=blocks), n_boot=500)
        fixed[str(blocks * 60)] = {
            "interaction_d": s["effects"]["interaction_d_on_vs_off"],
            "bias": {g: s["groups"][g]["bias_choose_minus_avoid"][0] for g in P.GROUPS},
        }
        print(f"fixed {blocks * 60} training trials: d = {fixed[str(blocks * 60)]['interaction_d'][0]:+.2f}")

    report = {
        "literature": P.LITERATURE,
        "n_per_group": N, "n_per_group_side_analyses": N_SIDE,
        "group_centre_parameters": {g: vars(p) for g, p in centres.items()},
        "summary": summary,
        "check": check,
        "study_sized_power": power,
        "architecture_contrast_single_value": {
            "effects": q_summary["effects"],
            "bias": {g: q_summary["groups"][g]["bias_choose_minus_avoid"] for g in P.GROUPS},
        },
        "replicates": replicates,
        "heterogeneity": hetero,
        "fixed_training_length": fixed,
    }

    if (args.data_dir / "code" / "BEH").exists():
        sessions = P.load_ds003506(args.data_dir)
        empirical = P.ds003506_medication_contrast(sessions)
        model = model_on_ds003506_design()
        e = empirical["interaction_difference"]
        print(f"\nds003506 (n = {empirical['n_patients_both_sessions']} patients, within-subject): "
              f"choose-avoid ON {empirical['bias']['ON']:+.3f}, OFF {empirical['bias']['OFF']:+.3f}, "
              f"controls {empirical['bias']['CTL']:+.3f}")
        print(f"  ON - OFF = {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}], dz = {empirical['interaction_dz']:+.2f}")
        print(f"  model on that design: ON {model['bias']['ON']:+.3f}, OFF {model['bias']['OFF']:+.3f}, "
              f"ON - OFF = {model['interaction_difference']:+.3f}, dz = {model['interaction_dz']:+.2f}")
        report["ds003506"] = {
            "source": "OpenNeuro ds003506 v1.1.0 (CC0), code/BEH; Brown, Richardson & Cavanagh 2020",
            "empirical": empirical, "model": model,
            "model_difference_inside_empirical_ci": bool(e[1] <= model["interaction_difference"] <= e[2]),
        }
    else:
        print(f"\nds003506 behavioural files not found under {args.data_dir}; skipping the data comparison")

    out = ROOT / "checkpoints" / "parkinsons_validation.json"
    out.write_text(json.dumps(_no_nan(report), indent=2, default=float))
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
