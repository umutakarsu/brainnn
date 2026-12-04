"""Ground the ADHD reaction-time model in participant data (UCLA CNP, ds000030).

What this does, in order:

1. Descriptive ground truth. Per-participant ex-Gaussian fits to go-trial RTs
   of the in-scanner stop-signal task, ADHD adults vs controls, with bootstrap
   confidence intervals on every effect size, plus stop-signal RT.
2. Model fit. The single-boundary diffusion rule (``rt_model="diffusion"``) is
   fitted per participant by maximum likelihood, with and without a lapse
   mixture. Models are compared on held-out trials (2-fold split of each
   participant's trials).
3. Group description. Group means and between-participant covariances of the
   fitted parameters are derived on a random half of the participants; groups
   simulated from them are compared with the other half.
4. Parameter recovery. Simulate from known parameters, fit, report the error.

Analysis choices (exclusions, model set, split seeds) were fixed before the
group comparison was looked at and are not tuned to the outcome.

Data: run ``python scripts/download_cnp_stopsignal.py`` first.

Run:
    python scripts/fit_adhd_cnp.py [--data DIR] [--quick]

Writes ``checkpoints/adhd_cnp_fit.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn.behavior import (  # noqa: E402
    ANTICIPATION_S, MIN_VALID_GO_TRIALS,
    load_cnp_stopsignal, ssrt_integration, fit_exgaussian, exgaussian_logpdf,
    fit_wald, wald_lapse_logpdf, sample_wald_lapse, heldout_loglik,
    hedges_g, bootstrap_ci, derive_group_distribution, sample_group_parameters,
    simulate_fitted_group, compare_groups,
)

DEFAULT_DATA = Path("/Users/umutakarsu/brainnn/data/cnp_ds000030")
SEED = 20261204
SSRT_P_RESPOND_BAND = (0.25, 0.75)
QUANTILES = (10, 30, 50, 70, 90)


# ---------------------------------------------------------------------------
# 1. Descriptives
# ---------------------------------------------------------------------------

def describe_participant(rec: dict) -> dict:
    s = rec["session"]
    rt = s.valid_go_rt()
    row = {
        "participant_id": rec["participant_id"],
        "diagnosis": rec["diagnosis"],
        "age": rec["age"],
        "gender": rec["gender"],
        "n_go": s.n_go,
        "n_valid": int(rt.size),
        "n_anticipation": int((s.go_rt_correct < ANTICIPATION_S).sum()),
        "go_accuracy": s.go_accuracy,
        "go_omission_rate": s.go_omission_rate,
        "go_error_rate": s.go_rt_error.size / s.n_go if s.n_go else float("nan"),
    }
    row["included"] = bool(rt.size >= MIN_VALID_GO_TRIALS)
    if not row["included"]:
        return row
    ms = rt * 1000.0
    eg = fit_exgaussian(ms)
    row.update(
        mu=eg.mu, sigma=eg.sigma, tau=eg.tau,
        mean_rt=float(ms.mean()), sd_rt=float(ms.std(ddof=1)),
        cv=float(ms.std(ddof=1) / ms.mean()),
        **{f"q{q}": float(np.percentile(ms, q)) for q in QUANTILES},
    )
    ss = ssrt_integration(s)
    row["p_respond"] = ss["p_respond"]
    row["mean_ssd"] = ss["mean_ssd"] * 1000.0
    ok = SSRT_P_RESPOND_BAND[0] <= ss["p_respond"] <= SSRT_P_RESPOND_BAND[1] and ss["ssrt"] > 0
    row["ssrt"] = ss["ssrt"] * 1000.0 if ok else float("nan")
    return row


def group_table(rows: list, measures: tuple, n_boot: int) -> dict:
    out = {}
    for m in measures:
        a = np.array([r[m] for r in rows if r["diagnosis"] == "ADHD"], float)
        c = np.array([r[m] for r in rows if r["diagnosis"] == "CONTROL"], float)
        a, c = a[np.isfinite(a)], c[np.isfinite(c)]
        lo, hi = bootstrap_ci(hedges_g, a, c, n_boot=n_boot, seed=SEED)
        out[m] = {
            "adhd": {"n": int(a.size), "mean": float(a.mean()), "sd": float(a.std(ddof=1))},
            "control": {"n": int(c.size), "mean": float(c.mean()), "sd": float(c.std(ddof=1))},
            "hedges_g": hedges_g(a, c), "g_ci95": [lo, hi],
        }
    return out


def print_table(title: str, table: dict, fmt: str = "8.1f") -> None:
    print(f"\n{title}")
    print(f"  {'measure':18s} {'ADHD mean (SD)':>22s} {'control mean (SD)':>22s} {'g [95% CI]':>24s}")
    for m, t in table.items():
        a, c = t["adhd"], t["control"]
        print(f"  {m:18s} {a['mean']:{fmt}} ({a['sd']:{fmt}}) {c['mean']:{fmt}} ({c['sd']:{fmt}}) "
              f"{t['hedges_g']:+6.2f} [{t['g_ci95'][0]:+.2f}, {t['g_ci95'][1]:+.2f}]"
              f"  n={a['n']}/{c['n']}")


# ---------------------------------------------------------------------------
# 2. Per-participant model fits and trial-level hold-out
# ---------------------------------------------------------------------------

def fit_participant(rt_s: np.ndarray, rng: np.random.Generator) -> dict:
    m0 = fit_wald(rt_s, lapses=False)
    m1 = fit_wald(rt_s, lapses=True)

    # 2-fold split of this participant's trials: fit on one half, score the other.
    perm = rng.permutation(rt_s.size)
    folds = (perm[: rt_s.size // 2], perm[rt_s.size // 2:])
    held = {"wald": [], "wald_lapse": [], "exgauss": []}
    for k in (0, 1):
        train, test = rt_s[folds[k]], rt_s[folds[1 - k]]
        f0 = fit_wald(train, lapses=False)
        f1 = fit_wald(train, lapses=True)
        eg = fit_exgaussian(train * 1000.0)
        held["wald"].append(heldout_loglik(wald_lapse_logpdf(
            test, f0.drift, f0.boundary, f0.non_decision_s)))
        held["wald_lapse"].append(heldout_loglik(wald_lapse_logpdf(
            test, f1.drift, f1.boundary, f1.non_decision_s, f1.lapse_rate, f1.lapse_depth)))
        # ex-Gaussian density is per ms; convert to per second for comparability.
        held["exgauss"].append(heldout_loglik(
            exgaussian_logpdf(test * 1000.0, eg) + np.log(1000.0)))
    return {
        "drift": m0.drift, "boundary": m0.boundary, "non_decision_ms": m0.non_decision_s * 1000,
        "loglik_wald": m0.loglik, "bic_wald": m0.bic,
        "l_drift": m1.drift, "l_boundary": m1.boundary,
        "l_non_decision_ms": m1.non_decision_s * 1000,
        "l_lapse_rate": m1.lapse_rate, "l_lapse_depth": m1.lapse_depth,
        "loglik_wald_lapse": m1.loglik, "bic_wald_lapse": m1.bic,
        "heldout_wald": float(np.mean(held["wald"])),
        "heldout_wald_lapse": float(np.mean(held["wald_lapse"])),
        "heldout_exgauss": float(np.mean(held["exgauss"])),
    }


def model_comparison(rows: list) -> dict:
    out = {}
    for grp in ("ADHD", "CONTROL", "ALL"):
        sel = [r for r in rows if grp == "ALL" or r["diagnosis"] == grp]
        h0 = np.array([r["heldout_wald"] for r in sel])
        h1 = np.array([r["heldout_wald_lapse"] for r in sel])
        he = np.array([r["heldout_exgauss"] for r in sel])
        dbic = np.array([r["bic_wald_lapse"] - r["bic_wald"] for r in sel])
        diff = h1 - h0
        rng = np.random.default_rng(SEED)
        boot = [diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(5000)]
        out[grp] = {
            "n": len(sel),
            "heldout_ll_per_trial": {
                "wald": float(h0.mean()), "wald_lapse": float(h1.mean()),
                "exgauss": float(he.mean()),
            },
            "lapse_minus_nolapse_heldout": float(diff.mean()),
            "lapse_minus_nolapse_ci95": [float(np.percentile(boot, 2.5)),
                                         float(np.percentile(boot, 97.5))],
            "frac_participants_lapse_better_heldout": float((diff > 0).mean()),
            "frac_participants_lapse_better_bic": float((dbic < 0).mean()),
            "median_delta_bic_lapse_minus_nolapse": float(np.median(dbic)),
        }
    return out


# ---------------------------------------------------------------------------
# 3. Group distributions, derived on half the participants, tested on the rest
# ---------------------------------------------------------------------------

def exgauss_of_simulated(params: np.ndarray, n_trials: np.ndarray,
                         rng: np.random.Generator) -> dict:
    """Simulate one session per parameter row and summarise it like the data."""
    cols = {k: [] for k in ("mu", "sigma", "tau", "mean_rt", "sd_rt",
                            *(f"q{q}" for q in QUANTILES))}
    for (v, a, t0), n in zip(params, n_trials):
        ms = sample_wald_lapse(int(n), v, a, t0, rng=rng) * 1000.0
        eg = fit_exgaussian(ms)
        cols["mu"].append(eg.mu); cols["sigma"].append(eg.sigma); cols["tau"].append(eg.tau)
        cols["mean_rt"].append(ms.mean()); cols["sd_rt"].append(ms.std(ddof=1))
        for q in QUANTILES:
            cols[f"q{q}"].append(np.percentile(ms, q))
    return {k: np.array(v) for k, v in cols.items()}


def participant_holdout(rows: list, n_sim: int, n_splits: int) -> dict:
    """Derive each group's parameter distribution from a random half of its
    participants, simulate a group from it, and compare with the other half.

    Repeated over ``n_splits`` random splits because a single split of 40
    ADHD participants into 20/20 is dominated by which people land where.
    Reported per measure: simulated minus held-out group mean (ms, and in
    units of the held-out between-participant SD) and the ratio of simulated
    to held-out between-participant SD. Median and 5th-95th percentile over
    splits.
    """
    rng = np.random.default_rng(SEED + 1)
    measures = ("mu", "sigma", "tau", "mean_rt", "sd_rt", *(f"q{q}" for q in QUANTILES))
    acc = {g: {m: {"err_ms": [], "err_sd": [], "sd_ratio": []} for m in measures}
           for g in ("ADHD", "CONTROL")}
    eff = {m: {"heldout_g": [], "simulated_d": []}
           for m in ("mu", "sigma", "tau", "mean_rt", "sd_rt")}
    for _ in range(n_splits):
        sims, tests = {}, {}
        for grp in ("ADHD", "CONTROL"):
            sel = [r for r in rows if r["diagnosis"] == grp]
            perm = rng.permutation(len(sel))
            train = [sel[i] for i in perm[: len(sel) // 2]]
            test = [sel[i] for i in perm[len(sel) // 2:]]
            dist = derive_group_distribution(
                [r["drift"] for r in train], [r["boundary"] for r in train],
                [r["non_decision_ms"] / 1000.0 for r in train])
            params = sample_group_parameters(dist, n_sim, rng)
            n_trials = rng.choice([r["n_valid"] for r in test], size=n_sim)
            sim = exgauss_of_simulated(params, n_trials, rng)
            sims[grp], tests[grp] = sim, test
            for m in measures:
                obs = np.array([r[m] for r in test])
                err = sim[m].mean() - obs.mean()
                acc[grp][m]["err_ms"].append(err)
                acc[grp][m]["err_sd"].append(err / obs.std(ddof=1))
                acc[grp][m]["sd_ratio"].append(sim[m].std(ddof=1) / obs.std(ddof=1))
        for m in eff:
            eff[m]["heldout_g"].append(hedges_g(
                np.array([r[m] for r in tests["ADHD"]]),
                np.array([r[m] for r in tests["CONTROL"]])))
            eff[m]["simulated_d"].append(hedges_g(sims["ADHD"][m], sims["CONTROL"][m]))

    def summ(x):
        return {"median": float(np.median(x)), "p5": float(np.percentile(x, 5)),
                "p95": float(np.percentile(x, 95))}

    out = {"n_splits": n_splits, "n_simulated_per_split": n_sim}
    for grp in acc:
        out[grp] = {m: {k: summ(v) for k, v in d.items()} for m, d in acc[grp].items()}
    out["effect_sizes"] = {m: {k: summ(v) for k, v in d.items()} for m, d in eff.items()}
    return out


# ---------------------------------------------------------------------------
# 4. Parameter recovery
# ---------------------------------------------------------------------------

def _recovery_stats(true: np.ndarray, est: np.ndarray) -> dict:
    return {
        "r": float(np.corrcoef(true, est)[0, 1]),
        "bias": float((est - true).mean()),
        "rmse": float(np.sqrt(((est - true) ** 2).mean())),
        "rmse_relative_to_true_mean": float(np.sqrt(((est - true) ** 2).mean()) / true.mean()),
        "true_sd": float(true.std(ddof=1)),
    }


def parameter_recovery(rows: list, n_sim: int) -> dict:
    """Simulate from known parameters and refit.

    True (drift, boundary, t0) are resampled from the participants' own
    no-lapse fits, so recovery is assessed in the region the data occupy. For
    the lapse model, lapse rate ~ U(0.03, 0.25) and depth ~ U(0.3, 0.8).
    """
    rng = np.random.default_rng(SEED + 2)
    base = np.array([[r["drift"], r["boundary"], r["non_decision_ms"] / 1000.0] for r in rows])
    out = {}
    for n_trials in (90, 400):
        idx = rng.integers(0, len(base), n_sim)
        truth = base[idx]

        est = np.array([
            (lambda f: (f.drift, f.boundary, f.non_decision_s))(
                fit_wald(sample_wald_lapse(n_trials, *t, rng=rng)))
            for t in truth])
        res = {"no_lapse_model": {
            name: _recovery_stats(truth[:, j], est[:, j])
            for j, name in enumerate(("drift", "boundary", "non_decision_s"))}}
        # The ratio boundary/drift (mean decision time) is better determined
        # than either term; report it too.
        res["no_lapse_model"]["mean_decision_s"] = _recovery_stats(
            truth[:, 1] / truth[:, 0], est[:, 1] / est[:, 0])

        lr = rng.uniform(0.03, 0.25, n_sim)
        ld = rng.uniform(0.3, 0.8, n_sim)
        est5, lapse_wins_bic, null_wins_bic = [], 0, 0
        for t, p, d in zip(truth, lr, ld):
            x = sample_wald_lapse(n_trials, *t, p, d, rng=rng)
            f1, f0 = fit_wald(x, lapses=True), fit_wald(x, lapses=False)
            est5.append((f1.drift, f1.boundary, f1.non_decision_s, f1.lapse_rate, f1.lapse_depth))
            lapse_wins_bic += f1.bic < f0.bic
            # and the converse: data with no lapses, does BIC wrongly pick lapses?
            y = sample_wald_lapse(n_trials, *t, rng=rng)
            null_wins_bic += fit_wald(y, lapses=True).bic < fit_wald(y, lapses=False).bic
        est5 = np.array(est5)
        truth5 = np.column_stack([truth, lr, ld])
        res["lapse_model"] = {
            name: _recovery_stats(truth5[:, j], est5[:, j])
            for j, name in enumerate(("drift", "boundary", "non_decision_s",
                                      "lapse_rate", "lapse_depth"))}
        res["model_recovery_bic"] = {
            "lapse_truth_detected": float(lapse_wins_bic / n_sim),
            "no_lapse_truth_false_alarm": float(null_wins_bic / n_sim),
        }
        out[f"n_trials_{n_trials}"] = res
    out["n_simulations"] = n_sim

    # Would the held-out comparison used on the real data have seen lapses of
    # this size? Synthetic cohorts the size of the real one, 94 trials each,
    # scored exactly as the participants were.
    rng2 = np.random.default_rng(SEED + 3)
    n_cohort = min(len(rows), n_sim) if n_sim < 100 else len(rows)
    truth = base[rng2.integers(0, len(base), n_cohort)]
    diffs = {"lapse_truth": [], "no_lapse_truth": []}
    for t in truth:
        p, d = rng2.uniform(0.03, 0.25), rng2.uniform(0.3, 0.8)
        for name, x in (("lapse_truth", sample_wald_lapse(94, *t, p, d, rng=rng2)),
                        ("no_lapse_truth", sample_wald_lapse(94, *t, rng=rng2))):
            perm = rng2.permutation(x.size)
            folds = (perm[: x.size // 2], perm[x.size // 2:])
            dd = []
            for k in (0, 1):
                tr, te = x[folds[k]], x[folds[1 - k]]
                f0, f1 = fit_wald(tr), fit_wald(tr, lapses=True)
                dd.append(
                    heldout_loglik(wald_lapse_logpdf(
                        te, f1.drift, f1.boundary, f1.non_decision_s,
                        f1.lapse_rate, f1.lapse_depth))
                    - heldout_loglik(wald_lapse_logpdf(
                        te, f0.drift, f0.boundary, f0.non_decision_s)))
            diffs[name].append(np.mean(dd))
    out["heldout_comparison_power"] = {
        "cohort_size": n_cohort, "n_trials": 94,
        **{name: {
            "mean_lapse_minus_nolapse": float(np.mean(v)),
            "se": float(np.std(v, ddof=1) / np.sqrt(len(v))),
            "frac_participants_lapse_better": float((np.array(v) > 0).mean()),
        } for name, v in diffs.items()},
    }
    return out


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--quick", action="store_true", help="fewer bootstraps/simulations")
    args = ap.parse_args()
    n_boot = 500 if args.quick else 10000
    n_rec = 40 if args.quick else 300
    n_sim = 150 if args.quick else 400
    n_splits = 4 if args.quick else 50
    n_model = 100 if args.quick else 1000

    records = load_cnp_stopsignal(args.data)
    if not records:
        print(f"no data under {args.data}; run scripts/download_cnp_stopsignal.py")
        return 1
    rows = [describe_participant(r) for r in records]
    inc = [r for r in rows if r["included"]]
    excl = [r for r in rows if not r["included"]]

    def count(rs, g):
        return sum(r["diagnosis"] == g for r in rs)

    print(f"loaded {len(rows)} sessions: ADHD {count(rows, 'ADHD')}, CONTROL {count(rows, 'CONTROL')}")
    print(f"excluded (< {MIN_VALID_GO_TRIALS} valid correct go RTs): "
          f"ADHD {count(excl, 'ADHD')}, CONTROL {count(excl, 'CONTROL')}")
    for r in excl:
        print(f"   {r['participant_id']} {r['diagnosis']} valid={r['n_valid']} "
              f"acc={r['go_accuracy']:.2f} omit={r['go_omission_rate']:.2f}")

    desc_measures = ("mu", "sigma", "tau", "mean_rt", "sd_rt", "cv",
                     "go_accuracy", "go_omission_rate", "go_error_rate",
                     "ssrt", "p_respond", "mean_ssd", "age", "n_valid")
    desc = group_table(inc, desc_measures, n_boot)
    print_table("Descriptives (ms unless a rate), ADHD minus control", desc, "8.2f")

    a_tau = np.array([r["tau"] for r in inc if r["diagnosis"] == "ADHD"])
    c_tau = np.array([r["tau"] for r in inc if r["diagnosis"] == "CONTROL"])
    ratio = lambda a, c: a.mean() / c.mean()  # noqa: E731
    tau_ratio = {"ratio": float(ratio(a_tau, c_tau)),
                 "ci95": list(bootstrap_ci(ratio, a_tau, c_tau, n_boot=n_boot, seed=SEED))}
    print(f"\ntau ratio ADHD/control = {tau_ratio['ratio']:.2f} "
          f"[{tau_ratio['ci95'][0]:.2f}, {tau_ratio['ci95'][1]:.2f}]")
    gender = {g: {s: sum(r["diagnosis"] == g and r["gender"] == s for r in inc) for s in ("F", "M")}
              for g in ("ADHD", "CONTROL")}
    print("gender:", gender)

    # --- model fits ---
    rng = np.random.default_rng(SEED)
    by_id = {r["participant_id"]: r for r in records}
    for i, r in enumerate(inc):
        r.update(fit_participant(by_id[r["participant_id"]]["session"].valid_go_rt(), rng))
        if (i + 1) % 40 == 0:
            print(f"  fitted {i + 1}/{len(inc)}", flush=True)

    fit_measures = ("drift", "boundary", "non_decision_ms",
                    "l_drift", "l_boundary", "l_non_decision_ms",
                    "l_lapse_rate", "l_lapse_depth")
    fits = group_table(inc, fit_measures, n_boot)
    print_table("Fitted diffusion parameters (no-lapse model; l_ = lapse model)", fits, "8.3f")

    comp = model_comparison(inc)
    print("\nHeld-out log-likelihood per trial (2-fold over each participant's trials)")
    for g, c in comp.items():
        h = c["heldout_ll_per_trial"]
        print(f"  {g:8s} wald={h['wald']:.4f} wald+lapse={h['wald_lapse']:.4f} "
              f"exgauss={h['exgauss']:.4f} | lapse-nolapse={c['lapse_minus_nolapse_heldout']:+.4f} "
              f"[{c['lapse_minus_nolapse_ci95'][0]:+.4f}, {c['lapse_minus_nolapse_ci95'][1]:+.4f}] "
              f"| lapse better: heldout {c['frac_participants_lapse_better_heldout']:.0%}, "
              f"BIC {c['frac_participants_lapse_better_bic']:.0%}")

    hold = participant_holdout(inc, n_sim, n_splits)
    print(f"\nParticipant hold-out ({n_splits} random half-splits): simulated from train half "
          "vs held-out half; median [5%, 95%] over splits")
    for g in ("ADHD", "CONTROL"):
        print(f"  {g}")
        for m, t in hold[g].items():
            e, es, sr = t["err_ms"], t["err_sd"], t["sd_ratio"]
            print(f"    {m:8s} mean error {e['median']:+6.1f} ms [{e['p5']:+6.1f}, {e['p95']:+6.1f}] "
                  f"= {es['median']:+.2f} SD [{es['p5']:+.2f}, {es['p95']:+.2f}]   "
                  f"SD ratio {sr['median']:.2f} [{sr['p5']:.2f}, {sr['p95']:.2f}]")
    print("  effect sizes (ADHD - control)")
    for m, t in hold["effect_sizes"].items():
        h, sd = t["heldout_g"], t["simulated_d"]
        print(f"    {m:8s} held-out g {h['median']:+.2f} [{h['p5']:+.2f}, {h['p95']:+.2f}]   "
              f"simulated d {sd['median']:+.2f} [{sd['p5']:+.2f}, {sd['p95']:+.2f}]")

    # --- final group distributions from all included participants ---
    final = {}
    for g in ("ADHD", "CONTROL"):
        sel = [r for r in inc if r["diagnosis"] == g]
        final[g] = derive_group_distribution(
            [r["drift"] for r in sel], [r["boundary"] for r in sel],
            [r["non_decision_ms"] / 1000.0 for r in sel])
        print(f"\n{g} group distribution over (log drift, log boundary, t0 s): n={final[g]['n']}")
        print("  mean", np.round(final[g]["mean"], 4).tolist())
        print("  cov ", np.round(final[g]["cov"], 5).tolist())

    # --- the fitted variant, run through the model's own pathway ---
    model = {}
    sim_groups = {}
    for g, key in (("CONTROL", "cnp_control"), ("ADHD", "cnp_adhd")):
        sg = simulate_fitted_group(key, n_participants=n_model, n_trials=94, seed=7, dist=final[g])
        sim_groups[g] = sg
        obs = [r for r in inc if r["diagnosis"] == g]
        model[g] = {m: {
            "simulated_mean": float(sg[m].mean()), "simulated_sd": float(sg[m].std(ddof=1)),
            "observed_mean": float(np.mean([r[m] for r in obs])),
            "observed_sd": float(np.std([r[m] for r in obs], ddof=1)),
        } for m in ("mu", "sigma", "tau", "mean_rt", "sd_rt")}
    model["simulated_d"] = compare_groups(sim_groups["ADHD"], sim_groups["CONTROL"])
    model["n_simulated_per_group"] = n_model
    print(f"\nFitted variant via simulate_fitted_group ({n_model} simulated per group, 94 trials)")
    for g in ("CONTROL", "ADHD"):
        for m, t in model[g].items():
            print(f"  {g:8s} {m:8s} simulated {t['simulated_mean']:6.1f} ({t['simulated_sd']:5.1f})  "
                  f"observed {t['observed_mean']:6.1f} ({t['observed_sd']:5.1f})")
    print("  simulated d (ADHD - control):",
          {k: round(v, 2) for k, v in model["simulated_d"].items()})

    rec = parameter_recovery(inc, n_rec)
    print("\nParameter recovery")
    for k in ("n_trials_90", "n_trials_400"):
        print(f"  {k}")
        for model in ("no_lapse_model", "lapse_model"):
            for name, s in rec[k][model].items():
                print(f"    {model:15s} {name:16s} r={s['r']:.2f} bias={s['bias']:+.4f} "
                      f"rmse={s['rmse']:.4f} ({s['rmse_relative_to_true_mean']:.0%} of mean)")
        print(f"    model recovery (BIC): {rec[k]['model_recovery_bic']}")
    print(f"  held-out comparison on synthetic cohorts: {rec['heldout_comparison_power']}")

    report = {
        "dataset": "UCLA CNP, OpenNeuro ds000030, task-stopsignal (in-scanner run, 96 go trials)",
        "seed": SEED,
        "exclusion_rules": {
            "anticipation_s": ANTICIPATION_S,
            "min_valid_correct_go_trials": MIN_VALID_GO_TRIALS,
            "rt_sample": "correct go trials with RT >= anticipation cutoff",
            "ssrt": f"integration method; reported only if p(respond|signal) in "
                    f"{list(SSRT_P_RESPOND_BAND)} and SSRT > 0",
        },
        "n_loaded": {"ADHD": count(rows, "ADHD"), "CONTROL": count(rows, "CONTROL")},
        "n_excluded": {"ADHD": count(excl, "ADHD"), "CONTROL": count(excl, "CONTROL")},
        "gender": gender,
        "descriptives": desc,
        "tau_ratio": tau_ratio,
        "fitted_parameters": fits,
        "model_comparison": comp,
        "participant_holdout": hold,
        "group_distributions": final,
        "fitted_variant_simulation": model,
        "parameter_recovery": rec,
        "participants": [{k: v for k, v in r.items() if k not in ("age", "gender")} for r in inc],
    }
    out = ROOT / "checkpoints" / "adhd_cnp_fit.json"
    if args.quick:
        out = out.with_name("adhd_cnp_fit_quick.json")
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
