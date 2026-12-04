"""Trait anxiety as impaired adjustment of learning to volatility.

Mechanism
---------
Trait anxiety is expressed as one phenotype change: higher tonic
norepinephrine (``anxious``). Nothing about learning is set directly. The
consequence follows from mapping 6 in :mod:`brainnn.learning`: phasic NE
responses are largest at intermediate tonic NE, so a brain sitting above the
optimum responds less to unexpected uncertainty, and unexpected uncertainty
is what raises the learning rate when contingencies start to change.

The direction of the phenotype change is a hypothesis, not an established
fact: Browning et al. report a blunted pupil response to volatility in
high-anxious participants and suggest altered noradrenergic responsivity; the
step from there to "elevated tonic NE" is this module's assumption.

Prediction tested
-----------------
Browning, Behrens, Jocham, O'Reilly & Bishop (2015, Nat Neurosci 18:590-596).
Two blocks of 90 trials. Stable: one shape leads to shock on 75% of trials.
Volatile: 80/20, switching every 20 trials. Each shape also shows a shock
magnitude. A Rescorla-Wagner learning rate is fitted to each block.
Thirty participants analysed. Learning rates were higher in the volatile
block (F(1,28) = 16.3); trait anxiety correlated with a smaller
volatile-minus-stable difference in log learning rate (r(28) = -0.42), and
not with mean learning rate (r = 0.1), the volatile-block rate (r = -0.1),
the stable-block rate (r = 0.26) or decision temperature.

All of the above was read in the full text (PubMed Central author
manuscript). Gagne, Zika, Dayan & Bishop (2020, eLife 9:e61387) report, in
the abstract that was read, that a general internalising factor is linked to
reduced adjustment of learning to volatility across reward and aversive
versions; their data are public (see the validation script's notes) but are
not used here.

Simplifications
---------------
The simulated task uses uniform magnitudes rather than the published
schedules, starts each block's fit from 0.5, and fits learning rate and
inverse temperature only (the published model also has a risk parameter).
Simulated anxiety is a number in [0, 1], thought of as the STAI trait score
rescaled; its distribution (uniform over most of the range, since the sample
was screened to span the scale) is an assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from brainnn import learning as L
from brainnn.behavior import jitter_phenotype
from brainnn.core.phenotypes import NEUROTYPICAL, Phenotype


@dataclass(frozen=True)
class AnxietyMapping:
    """Change in tonic NE across the full range of trait anxiety. Hand-set."""

    d_ne_tonic: float = +0.30


def anxious(phenotype: Phenotype, anxiety: float,
            mapping: AnxietyMapping = AnxietyMapping()) -> Phenotype:
    """Return ``phenotype`` at trait anxiety ``anxiety`` in [0, 1]."""
    a = float(np.clip(anxiety, 0.0, 1.0))
    if a == 0.0:
        return phenotype
    return replace(
        phenotype,
        name=f"{phenotype.name} (trait anxiety {a:.2f})",
        ne_tonic=float(np.clip(phenotype.ne_tonic + mapping.d_ne_tonic * a, 0.0, 1.0)),
    )


def block_measures(task: dict) -> dict:
    """Per-block learning measures for one simulated participant.

    ``alpha_internal`` is the mean learning rate the simulated brain actually
    used (no fitting); ``alpha_fitted`` is the fixed rate a Rescorla-Wagner
    model recovers from the choices, which is what the literature reports;
    ``follow`` is a fitting-free behavioural index.
    """
    out = {}
    for label, mask in (("stable", ~task["volatile"]), ("volatile", task["volatile"])):
        fit = L.fit_delta_rule(task["outcome"][mask], task["magnitude"][mask], task["choice"][mask])
        out[label] = {
            "alpha_internal": float(task["alpha"][mask].mean()),
            "alpha_fitted": fit["alpha"],
            "beta_fitted": fit["beta"],
            "follow": L.last_outcome_following(task["choice"][mask], task["outcome"][mask]),
        }
    return out


def simulate_population(
    n_participants: int = 30,
    seed: int = 0,
    heterogeneity: float = 1.0,
    anxiety: Optional[np.ndarray] = None,
    mapping: AnxietyMapping = AnxietyMapping(),
    learning_mapping: L.LearningMapping = L.LearningMapping(),
    stakes: float = L.VOLATILITY_STAKES,
) -> dict:
    """Simulate a sample spanning the trait-anxiety range on the volatility task."""
    rng = np.random.default_rng([seed, 99])
    if anxiety is None:
        anxiety = rng.uniform(0.05, 0.95, n_participants)
    anxiety = np.asarray(anxiety, dtype=float)
    cols = {k: [] for k in ("alpha_internal_stable", "alpha_internal_volatile", "alpha_fitted_stable",
                            "alpha_fitted_volatile", "beta_fitted", "follow_stable", "follow_volatile")}
    for i, a in enumerate(anxiety):
        p_rng = np.random.default_rng([seed, 7, i])
        person = jitter_phenotype(NEUROTYPICAL, p_rng, heterogeneity) if heterogeneity > 0 else NEUROTYPICAL
        params = L.derive_learner(anxious(person, a, mapping), learning_mapping)
        task = L.simulate_volatility_task(params, p_rng, volatile_first=bool(i % 2), stakes=stakes)
        m = block_measures(task)
        for block in ("stable", "volatile"):
            cols[f"alpha_internal_{block}"].append(m[block]["alpha_internal"])
            cols[f"alpha_fitted_{block}"].append(m[block]["alpha_fitted"])
            cols[f"follow_{block}"].append(m[block]["follow"])
        cols["beta_fitted"].append(np.exp(0.5 * (np.log(m["stable"]["beta_fitted"]) + np.log(m["volatile"]["beta_fitted"]))))
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["anxiety"] = anxiety
    for kind in ("internal", "fitted"):
        s, v = np.log(out[f"alpha_{kind}_stable"]), np.log(out[f"alpha_{kind}_volatile"])
        out[f"adjustment_{kind}"] = v - s          # log LR volatile - log LR stable
        out[f"mean_log_alpha_{kind}"] = 0.5 * (v + s)
    out["adjustment_follow"] = out["follow_volatile"] - out["follow_stable"]
    return out


def _r(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def correlations(pop: dict) -> dict:
    """Pearson correlations with trait anxiety, plus the group volatility effect."""
    a = pop["anxiety"]
    out = {}
    for kind in ("internal", "fitted"):
        adj = pop[f"adjustment_{kind}"]
        out[kind] = {
            "r_adjustment": _r(a, adj),
            "r_mean_learning_rate": _r(a, pop[f"mean_log_alpha_{kind}"]),
            "r_volatile": _r(a, np.log(pop[f"alpha_{kind}_volatile"])),
            "r_stable": _r(a, np.log(pop[f"alpha_{kind}_stable"])),
            "mean_adjustment": float(adj.mean()),
            "volatility_effect_dz": float(adj.mean() / adj.std(ddof=1)) if adj.std(ddof=1) > 0 else float("nan"),
        }
    out["r_adjustment_follow"] = _r(a, pop["adjustment_follow"])
    out["r_inverse_temperature"] = _r(a, np.log(pop["beta_fitted"]))
    return out


#: Read from the full text of Browning et al. 2015 (see module docstring).
LITERATURE = {
    "source": "Browning et al. 2015, Nat Neurosci 18:590-596 (N = 30 analysed)",
    "n": 30,
    "task": {"block_trials": 90, "p_stable": 0.75, "p_volatile": 0.80, "switch_every": 20},
    "r_adjustment": -0.42,
    "r_mean_learning_rate": 0.10,
    "r_volatile": -0.10,
    "r_stable": 0.26,
    "volatility_effect_F_1_28": 16.3,
    "r_inverse_temperature": "not significant (ps > .1); value not given",
    "replication": "Gagne et al. 2020, eLife 9:e61387 (abstract read; data at osf.io/8mzuj not used)",
}


def literature_volatility_dz() -> float:
    """Within-participant effect size implied by the published F: sqrt(F / n)."""
    return float(np.sqrt(LITERATURE["volatility_effect_F_1_28"] / LITERATURE["n"]))


def check_against_literature(corr: dict, kind: str = "fitted") -> dict:
    """Compare one simulated sample with the published pattern.

    A sample correlation from n = 30 is noisy, so the magnitude check uses the
    95% interval of the published r (Fisher z), not the point value.
    """
    c = corr[kind]
    z, se = np.arctanh(LITERATURE["r_adjustment"]), 1.0 / np.sqrt(LITERATURE["n"] - 3)
    lo, hi = float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))
    return {
        "expected": "learning rate rises under volatility; rise is smaller with higher trait anxiety",
        "volatile_rate_higher": bool(c["mean_adjustment"] > 0),
        "anxiety_reduces_adjustment": bool(c["r_adjustment"] < 0),
        "r_adjustment": c["r_adjustment"],
        "literature_r": LITERATURE["r_adjustment"],
        "literature_r_ci95": (lo, hi),
        "r_inside_literature_ci": bool(lo <= c["r_adjustment"] <= hi),
        "volatility_effect_dz": c["volatility_effect_dz"],
        "literature_volatility_dz": literature_volatility_dz(),
        "source": LITERATURE["source"],
    }
