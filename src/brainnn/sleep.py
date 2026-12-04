"""Sleep deprivation as a state of the same attention model.

The ADHD work treats a condition as a parameter set on shared machinery. This
module does the same for a *state*: time awake moves a few phenotype
parameters, and the result is tested against the psychomotor vigilance test
(PVT) literature.

Mechanism
---------
Sleep pressure follows the two-process model (Borbely 1982; Daan, Beersma &
Borbely 1984): a homeostatic Process S that rises as a saturating exponential
during wake and decays exponentially during sleep, and a circadian Process C.
Pressure in excess of what a normal waking day reaches is mapped onto the
phenotype: lower noradrenergic and cholinergic tone, and more frequent, deeper
attentional lapses (the "state instability" account of Doran, Van Dongen &
Dinges 2001).

Reaction times use the single-boundary diffusion rule, following Ratcliff &
Van Dongen (2011, PNAS), who fitted a one-boundary diffusion model to PVT data.

Prediction tested
-----------------
Basner & Dinges (2011, Sleep 34:581-591; 33 h total sleep deprivation, N = 31,
paired comparison): effect sizes are high (1.59-1.94) for lapses and for
response speed (mean 1/RT, slowest-10% 1/RT), while mean and median RT score
low to moderate because they are influenced by extreme values. So the test is
an *ordering*: speed and lapse metrics should discriminate better than mean RT.

Van Dongen et al. (2003, Sleep 26:117-126): lapses grow near-linearly with
wakefulness in excess of about 15.84 h.

Honest scope
------------
- The two effect-size ranges and the 15.84 h figure were read from the papers'
  abstracts. The two-process time constants (18.2 h, 4.2 h), the circadian
  shape and the PVT conventions (2-10 s inter-stimulus interval, lapse =
  RT >= 500 ms) are the commonly cited values, written from memory and not
  re-checked against the primary sources.
- The mapping from sleep pressure to phenotype parameters is hand-set. Its
  directions follow the literature; its magnitudes do not come from data.
- "Excess" pressure is defined relative to the level reached after a 16 h
  waking day, so the onset of impairment near 16 h is an assumption of the
  model, not a prediction of it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from brainnn.behavior import RTParams, cohens_d, jitter_phenotype, simulate_session
from brainnn.core.phenotypes import Phenotype, get_phenotype


# ---------------------------------------------------------------------------
# Two-process model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TwoProcessParams:
    tau_rise_h: float = 18.2      # Process S time constant during wake
    tau_decay_h: float = 4.2      # Process S time constant during sleep
    circadian_amplitude: float = 0.12
    circadian_peak_h: float = 18.0  # clock time of maximal circadian alerting
    wake_time_h: float = 7.5      # habitual clock time of waking
    habitual_wake_h: float = 16.0  # length of a normal waking day


def process_s(hours_awake: float, p: TwoProcessParams = TwoProcessParams()) -> float:
    """Homeostatic sleep pressure in [0, 1] after ``hours_awake`` of wakefulness.

    The level at waking is the steady state of a regular schedule: the value at
    which a ``habitual_wake_h`` day and the remaining night's sleep cancel out.
    """
    rise = math.exp(-p.habitual_wake_h / p.tau_rise_h)
    decay = math.exp(-(24.0 - p.habitual_wake_h) / p.tau_decay_h)
    s_wake = decay * (1.0 - rise) / (1.0 - decay * rise)
    return 1.0 - (1.0 - s_wake) * math.exp(-hours_awake / p.tau_rise_h)


def process_c(clock_h: float, p: TwoProcessParams = TwoProcessParams()) -> float:
    """Circadian alerting signal: positive in the evening, negative before dawn."""
    return p.circadian_amplitude * math.cos(2.0 * math.pi * (clock_h - p.circadian_peak_h) / 24.0)


def excess_pressure(hours_awake: float, p: TwoProcessParams = TwoProcessParams()) -> float:
    """Sleep pressure beyond what a normal waking day reaches, clipped at 0.

    Zero through a habitual day; grows with extended wakefulness and is
    modulated by time of day (worst in the early morning hours).
    """
    clock = (p.wake_time_h + hours_awake) % 24.0
    normal_peak = process_s(p.habitual_wake_h, p) - process_c(
        (p.wake_time_h + p.habitual_wake_h) % 24.0, p
    )
    return max(0.0, process_s(hours_awake, p) - process_c(clock, p) - normal_peak)


# ---------------------------------------------------------------------------
# Pressure -> phenotype
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PressureMapping:
    """Change in each phenotype parameter per unit of excess pressure. Hand-set."""

    d_ne_tonic: float = -0.20
    d_acetylcholine: float = -0.15
    d_lapse_rate: float = +0.55
    d_lapse_depth: float = +0.90
    d_fatigue_ceiling: float = +0.60
    # Fraction of excess pressure removed per unit of caffeine (adenosine
    # receptor antagonism acts on the pressure signal itself).
    caffeine_relief: float = 0.45


def sleep_deprived(
    phenotype: Phenotype,
    hours_awake: float,
    caffeine: float = 0.0,
    vulnerability: float = 1.0,
    mapping: PressureMapping = PressureMapping(),
    two_process: TwoProcessParams = TwoProcessParams(),
) -> Phenotype:
    """Return ``phenotype`` as it would be after ``hours_awake`` without sleep.

    Args:
        caffeine: in [0, 1]; scales down the effective sleep pressure.
        vulnerability: individual multiplier on the effect of sleep pressure.
            People differ widely and stably in how much sleep loss impairs them.
    """
    x = excess_pressure(hours_awake, two_process) * vulnerability
    x *= 1.0 - mapping.caffeine_relief * float(np.clip(caffeine, 0.0, 1.0))
    if x <= 0.0:
        return phenotype
    clip = lambda v, lo=0.0, hi=1.0: float(np.clip(v, lo, hi))  # noqa: E731
    return replace(
        phenotype,
        name=f"{phenotype.name} ({hours_awake:g} h awake)",
        ne_tonic=clip(phenotype.ne_tonic + mapping.d_ne_tonic * x),
        acetylcholine_baseline=clip(phenotype.acetylcholine_baseline + mapping.d_acetylcholine * x),
        lapse_rate=clip(phenotype.lapse_rate + mapping.d_lapse_rate * x, hi=0.6),
        lapse_depth=clip(phenotype.lapse_depth + mapping.d_lapse_depth * x, hi=0.97),
        fatigue_ceiling=clip(phenotype.fatigue_ceiling + mapping.d_fatigue_ceiling * x, hi=0.9),
    )


# ---------------------------------------------------------------------------
# Psychomotor vigilance test
# ---------------------------------------------------------------------------

LAPSE_MS = 500.0
#: A 10-min PVT with 2-10 s inter-stimulus intervals yields roughly this many trials.
PVT_TRIALS = 95

#: Simple-RT regime: short non-decision time, fast accumulation, no rewards.
PVT_RT = RTParams(
    rt_model="diffusion",
    non_decision_ms=170.0,
    motor_noise_ms=12.0,
    diff_boundary=1.2,
    diff_drift_scale=22.0,
    max_rt_ms=30_000.0,  # the PVT times out at 30 s
)

#: Outcome metrics, with the sign that makes "worse when sleep-deprived" positive.
PVT_METRICS = {
    "lapses": +1, "mean_speed": -1, "slowest10_speed": -1,
    "mean_rt": +1, "median_rt": +1, "fastest10_rt": +1,
}


def pvt_metrics(rt_ms: np.ndarray) -> dict:
    """Standard PVT outcomes. Speeds are in responses per second (1000 / RT)."""
    rt = np.sort(np.asarray(rt_ms, dtype=float))
    k = max(1, int(round(0.10 * rt.size)))
    speed = 1000.0 / rt
    return {
        "lapses": float((rt >= LAPSE_MS).sum()),
        "mean_speed": float(speed.mean()),
        "slowest10_speed": float((1000.0 / rt[-k:]).mean()),
        "mean_rt": float(rt.mean()),
        "median_rt": float(np.median(rt)),
        "fastest10_rt": float(rt[:k].mean()),
    }


def simulate_pvt(
    phenotype: Phenotype,
    hours_awake: float,
    caffeine: float = 0.0,
    seed: int = 0,
    n_trials: int = PVT_TRIALS,
    vulnerability: float = 1.0,
) -> np.ndarray:
    """Reaction times (ms) for one PVT administered ``hours_awake`` after waking."""
    state_pheno = sleep_deprived(phenotype, hours_awake, caffeine, vulnerability)
    session = simulate_session(
        state_pheno, n_trials=n_trials, seed=seed, params=PVT_RT, reward_every=0,
    )
    return session["rt"]


def deprivation_study(
    n_participants: int = 31,
    rested_hours: tuple[float, ...] = (2, 4, 6, 8, 10, 12, 14, 16),
    deprived_hours: tuple[float, ...] = (18, 20, 22, 24, 26, 28, 30, 32),
    phenotype_key: str = "neurotypical",
    caffeine: float = 0.0,
    seed: int = 0,
    vulnerability_sd: float = 0.5,
) -> dict:
    """Simulate a total-sleep-deprivation study with a PVT every 2 h.

    Each participant is an individual perturbation of the phenotype with their
    own vulnerability to sleep loss (log-normal, median 1). Without that spread
    everyone responds identically and paired effect sizes become meaningless,
    because they are scaled by the SD of the within-person change. Outcomes
    are averaged over the rested tests and over the deprived tests, then
    compared within participant, as in a paired t-test design.

    Returns per-metric rested/deprived means and the paired effect size
    (mean difference / SD of differences), signed so that positive means
    "worse when deprived".
    """
    base = get_phenotype(phenotype_key)
    rows = {"rested": [], "deprived": []}
    for p in range(n_participants):
        rng = np.random.default_rng(seed * 100_000 + p)
        person = jitter_phenotype(base, rng)
        vuln = float(rng.lognormal(0.0, vulnerability_sd)) if vulnerability_sd > 0 else 1.0
        for label, hours in (("rested", rested_hours), ("deprived", deprived_hours)):
            tests = [
                pvt_metrics(simulate_pvt(person, h, caffeine, seed=seed * 100_000 + p * 100 + int(h),
                                         vulnerability=vuln))
                for h in hours
            ]
            rows[label].append({m: float(np.mean([t[m] for t in tests])) for m in PVT_METRICS})

    out = {}
    for metric, sign in PVT_METRICS.items():
        rested = np.array([r[metric] for r in rows["rested"]])
        deprived = np.array([r[metric] for r in rows["deprived"]])
        diff = sign * (deprived - rested)
        sd = diff.std(ddof=1)
        out[metric] = {
            "rested": float(rested.mean()),
            "deprived": float(deprived.mean()),
            "effect_size": float(diff.mean() / sd) if sd > 0 else float("nan"),
        }
    return out


#: Read from the abstract of Basner & Dinges 2011 (see module docstring).
LITERATURE = {
    "source": "Basner & Dinges 2011, Sleep 34:581-591 (33 h TSD, N = 31, paired)",
    "sensitive_metrics": ["lapses", "mean_speed", "slowest10_speed"],
    "sensitive_band": (1.59, 1.94),
    "insensitive_metrics": ["mean_rt", "median_rt"],
    "insensitive_note": "low to moderate effect sizes, influenced by extreme values",
}


def check_against_literature(study: dict) -> dict:
    """Does the simulated study reproduce the published sensitivity ordering?"""
    es = {m: study[m]["effect_size"] for m in study}
    insensitive = max(es[m] for m in LITERATURE["insensitive_metrics"])
    beats_rt = {m: bool(es[m] > insensitive) for m in LITERATURE["sensitive_metrics"]}
    lo, hi = LITERATURE["sensitive_band"]
    return {
        "ordering_expected": "lapses, 1/RT metrics > mean RT, median RT",
        "beats_mean_and_median_rt": beats_rt,
        "ordering_ok": all(beats_rt.values()),
        "sensitive_in_band": {m: bool(lo <= es[m] <= hi) for m in LITERATURE["sensitive_metrics"]},
        "effect_sizes": es,
        "source": LITERATURE["source"],
    }
