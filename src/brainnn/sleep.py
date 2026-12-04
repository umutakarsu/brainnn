"""Sleep deprivation as a state of the same attention model (v0.2).

The ADHD work treats a condition as a parameter set on shared machinery. This
module does the same for a *state*: time awake moves a few phenotype
parameters, and the result is tested against the psychomotor vigilance test
(PVT) literature.

Mechanism
---------
1. Sleep pressure follows the two-process model (Daan, Beersma & Borbely
   1984): a homeostatic Process S that rises as a saturating exponential during
   wake and decays exponentially during sleep, and a circadian Process C.
   Pressure beyond what a normal waking day reaches ("excess pressure") lowers
   noradrenergic and cholinergic tone, which lowers attentional precision.
2. A PVT trial is a one-boundary diffusion (Ratcliff & Van Dongen 2011): the
   drift rate is drawn afresh on every trial from a normal distribution with
   mean ``v`` and SD ``eta`` (negative draws set to zero), and non-decision
   time is uniform with range ``st``. Lapses are the trials that happen to draw
   a low drift. Sleep loss lowers the *mean* drift while ``eta`` stays put, so
   the ratio ``v / eta`` falls and a growing share of trials lands in the slow
   tail. This is the paper's own account: it "assigns effects of ... sleep
   deprivation to the quality of the information on which a decision is made
   (i.e., drift rates) and its across-trial variability, not to
   stimulus-encoding processes or the decision criterion".
3. Mean drift on a trial is the published rested value scaled by the state
   model's precision x motivation, so the within-test fatigue of
   :class:`~brainnn.core.state.BrainState` produces a time-on-task effect, and
   pressure raises the fatigue ceiling so that the effect is larger when
   sleep-deprived (Doran, Van Dongen & Dinges 2001).

v0.1 instead raised the rate and depth of a discrete per-step "lapse" state.
That failed its own validation: see ``DIAGNOSIS_V0_1`` below for why.

Provenance of every number that is not hand-set
-----------------------------------------------
Read in full text (PMC HTML):

- Basner & Dinges 2011, Sleep 34:581-591 (PMC3079937). Lapse = RT >= 500 ms;
  valid response = RT >= 100 ms; 30 s time-out; inter-stimulus interval drawn
  from whole seconds 2..10, measured from the last response; about 9 stimuli
  in the first minute. Total sleep deprivation (TSD): N = 31, 8 h sleep
  opportunity 00:00-08:00, 33 h awake, a 10-min PVT every 2 h (17 tests,
  09:00 to 17:00 next day); tests 1-7 (09:00-21:00) averaged as the rested
  state and tests 8-17 (23:00-17:00) as the deprived state. Effect size =
  mean of within-subject differences / SD of within-subject differences.
  Table 2 and Table 4 values are in ``LITERATURE``. Partial sleep deprivation
  (PSD): N = 43, five nights of 4 h time in bed (04:00-08:00), tests at 12:00,
  16:00 and 20:00, day after the fifth night against baseline day 2.
  Correction to v0.1: mean and median RT rank last in TSD (0.64, 0.38)
  because of two extreme participants; without them median RT scores 1.62 and
  mean RT 1.09. "Median RT barely moves" is therefore not what the paper says.
- Ratcliff & Van Dongen 2011, PNAS 108:11285-11290 (PMC3131321). Table 3,
  19 subjects, 20-min PVT every 2 h over 36 h awake, first 10 bouts
  ("nondeprived") against last 10 ("deprived"): a = 0.092 / 0.096,
  Ter = 175 / 187 ms, st = 103 / 123 ms, v = 0.770 / 0.500, eta = 0.292 /
  0.331; only the drift ratio differed significantly between conditions.
  Across single bouts Ter rose by about 12 ms and st by about 20 ms. Fits with
  negative drifts set to zero were "quite similar".
- Werth, Achermann & Borbely-group paper in BMC Neurosci 2006, 7:2
  (PMC1389709), which states the Process S time constants "increase of S:
  18.2 h; decrease of S: 4.2 h" as "those used in Daan et al." This is a
  secondary source for the two constants; they match the v0.1 from-memory
  values.

Read as abstract only:

- Van Dongen et al. 2003, Sleep 26:117-126: lapses near-linear in cumulative
  wakefulness in excess of 15.84 h (s.e. 0.73 h), for chronic restriction and
  total deprivation alike; sleep physiology (delta power) did *not* mirror
  the cumulative waking deficits.
- Doran, Van Dongen & Dinges 2001, Arch Ital Biol 139:253-267: RT variability
  grows with time on task after 18 h awake ("state instability").
- Van Dongen et al. 2004, Sleep 27:423-433: individual differences in
  impairment from sleep loss are systematic and trait-like. No magnitude was
  available from the abstract.
- Daan, Beersma & Borbely 1984 and Borbely et al. 2016 (J Sleep Res
  25:131-143): model structure only; the abstracts contain no parameter
  values.

Not verified against any source (assumptions):

- Circadian amplitude (0.12 of the S range) and acrophase (18:00). The
  primary two-process papers could not be accessed in full.
- The diffusion scaling. Ratcliff & Van Dongen's main text does not state the
  within-trial noise SD; this module assumes Ratcliff's usual convention
  s = 0.1, i.e. divides a, v and eta by 0.1 to get unit-noise values.
- Wake time and bout timing in the Ratcliff & Van Dongen protocol (taken as
  awake from 10:00, bouts 2, 4, ..., 36 h later), used only for calibration.
- Baseline time in bed in the PSD protocol (taken as 8 h, 00:00-08:00).
- The spread of individual vulnerability (log-normal, SD 0.5), the size of
  the pressure effect on the fatigue ceiling, and caffeine relief: hand-set.

Calibration (one number, not fitted to the validation target)
-------------------------------------------------------------
The size of the pressure effect on noradrenergic and cholinergic tone is one
scalar, ``PressureMapping.gain``. It is solved (``calibrate_gain``) so that
the reference phenotype's mean drift over Ratcliff & Van Dongen's deprived
bouts is 0.500 / 0.770 of its mean over their nondeprived bouts. The Basner &
Dinges effect sizes play no part in it.

Outcome of the one validation run (checkpoints/sleep_validation.json)
---------------------------------------------------------------------
- Ordering reproduced in 20 of 20 simulated studies: lapses and both speed
  metrics now discriminate better than mean and median RT.
- Magnitude overshoots about twofold: lapse difference 22.5 against the
  published 11.07, speed difference -1.13 against -0.659, effect sizes about
  3.3 against 1.9, while the SD of within-subject differences is close (6.8
  against 5.94). Rested lapses (6.8 per test) are also high. Not corrected;
  likely contributors are that the calibration source used a 20-min PVT in
  a more impaired sample (mean RT 368 -> 876 ms), and that clipped excess
  pressure concentrates the calibrated mean drift loss into a few night hours.
- Worst test at 23 h awake against the published 25 or 27 h; lapses are not
  linear in wakefulness beyond 15.84 h within one circadian cycle (R^2 0.03).
- Partial sleep deprivation: no effect at all (published 0.88-1.21).

Scope
-----
- "Excess" pressure is defined relative to the level reached after a 16 h
  waking day, so impairment starting near 16 h is an assumption, not a
  prediction. A consequence is that the model predicts *no* daytime deficit
  under chronic partial sleep restriction (see ``partial_deprivation_study``).
- False starts (errors of commission) are not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional, Sequence

import numpy as np

from brainnn.behavior import jitter_phenotype
from brainnn.core.phenotypes import NEUROTYPICAL, Phenotype, get_phenotype
from brainnn.core.state import BrainState


# ---------------------------------------------------------------------------
# Two-process model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TwoProcessParams:
    tau_rise_h: float = 18.2      # Process S, wake (secondary source, see docstring)
    tau_decay_h: float = 4.2      # Process S, sleep (secondary source)
    circadian_amplitude: float = 0.12   # unverified
    circadian_peak_h: float = 18.0      # clock time of maximal alerting; unverified
    wake_time_h: float = 8.0      # Basner & Dinges protocol: sleep 00:00-08:00
    habitual_wake_h: float = 16.0  # length of a normal waking day


def _steady_state_wake_level(p: TwoProcessParams) -> float:
    rise = math.exp(-p.habitual_wake_h / p.tau_rise_h)
    decay = math.exp(-(24.0 - p.habitual_wake_h) / p.tau_decay_h)
    return decay * (1.0 - rise) / (1.0 - decay * rise)


def process_s(hours_awake: float, p: TwoProcessParams = TwoProcessParams()) -> float:
    """Homeostatic sleep pressure in [0, 1] after ``hours_awake`` of wakefulness.

    The level at waking is the steady state of a regular schedule: the value at
    which a ``habitual_wake_h`` day and the remaining night's sleep cancel out.
    """
    return 1.0 - (1.0 - _steady_state_wake_level(p)) * math.exp(-hours_awake / p.tau_rise_h)


def process_s_schedule(
    time_in_bed_h: Sequence[float],
    hours_awake: float,
    p: TwoProcessParams = TwoProcessParams(),
) -> float:
    """Process S after a run of nights with the given times in bed.

    Starts from the steady-state waking level on the first morning. Night ``i``
    gives ``time_in_bed_h[i]`` hours of sleep ending at the habitual wake time,
    preceded by ``24 - time_in_bed_h[i]`` hours awake. Returns S
    ``hours_awake`` after the last awakening. Sleep is assumed to fill the time
    in bed.
    """
    s = _steady_state_wake_level(p)
    for tib in time_in_bed_h:
        s = 1.0 - (1.0 - s) * math.exp(-(24.0 - tib) / p.tau_rise_h)
        s *= math.exp(-tib / p.tau_decay_h)
    return 1.0 - (1.0 - s) * math.exp(-hours_awake / p.tau_rise_h)


def process_c(clock_h: float, p: TwoProcessParams = TwoProcessParams()) -> float:
    """Circadian alerting signal: positive in the evening, negative before dawn."""
    return p.circadian_amplitude * math.cos(2.0 * math.pi * (clock_h - p.circadian_peak_h) / 24.0)


def _excess(s: float, hours_awake: float, p: TwoProcessParams) -> float:
    clock = (p.wake_time_h + hours_awake) % 24.0
    normal_peak = process_s(p.habitual_wake_h, p) - process_c(
        (p.wake_time_h + p.habitual_wake_h) % 24.0, p
    )
    return max(0.0, s - process_c(clock, p) - normal_peak)


def excess_pressure(hours_awake: float, p: TwoProcessParams = TwoProcessParams()) -> float:
    """Sleep pressure beyond what a normal waking day reaches, clipped at 0.

    Zero through a habitual day; grows with extended wakefulness and is
    modulated by time of day (worst in the early morning hours).
    """
    return _excess(process_s(hours_awake, p), hours_awake, p)


def excess_pressure_schedule(
    time_in_bed_h: Sequence[float],
    hours_awake: float,
    p: TwoProcessParams = TwoProcessParams(),
) -> float:
    """``excess_pressure`` after a run of nights (see ``process_s_schedule``)."""
    return _excess(process_s_schedule(time_in_bed_h, hours_awake, p), hours_awake, p)


# ---------------------------------------------------------------------------
# Pressure -> phenotype
# ---------------------------------------------------------------------------

#: Calibrated by ``calibrate_gain()``; a test checks that it still solves the
#: calibration equation. Not fitted to the Basner & Dinges effect sizes.
CALIBRATED_GAIN = 13.79


@dataclass(frozen=True)
class PressureMapping:
    """Change in phenotype parameters per unit of excess pressure.

    Directions follow the literature. The two tone terms keep the v0.1 ratio
    and share one calibrated scale, ``gain``; the other entries are hand-set.
    """

    d_ne_tonic: float = -0.20
    d_acetylcholine: float = -0.15
    gain: Optional[float] = None   # None -> CALIBRATED_GAIN
    # Time on task costs more under sleep pressure (Doran et al. 2001). Hand-set.
    d_fatigue_ceiling: float = +0.60
    # Fraction of excess pressure removed per unit of caffeine (adenosine
    # receptor antagonism acts on the pressure signal itself). Hand-set.
    caffeine_relief: float = 0.45


def effective_pressure(
    excess: float, caffeine: float = 0.0, vulnerability: float = 1.0,
    mapping: PressureMapping = PressureMapping(),
) -> float:
    return max(0.0, excess) * vulnerability * (
        1.0 - mapping.caffeine_relief * float(np.clip(caffeine, 0.0, 1.0))
    )


def sleep_deprived(
    phenotype: Phenotype,
    hours_awake: float,
    caffeine: float = 0.0,
    vulnerability: float = 1.0,
    mapping: PressureMapping = PressureMapping(),
    two_process: TwoProcessParams = TwoProcessParams(),
    excess: Optional[float] = None,
) -> Phenotype:
    """Return ``phenotype`` as it would be after ``hours_awake`` without sleep.

    Args:
        caffeine: in [0, 1]; scales down the effective sleep pressure.
        vulnerability: individual multiplier on the effect of sleep pressure
            (trait-like per Van Dongen et al. 2004; the spread is assumed).
        excess: excess pressure to use instead of the one implied by
            ``hours_awake`` (for multi-day schedules).
    """
    if excess is None:
        excess = excess_pressure(hours_awake, two_process)
    x = effective_pressure(excess, caffeine, vulnerability, mapping)
    if x <= 0.0:
        return phenotype
    gain = CALIBRATED_GAIN if mapping.gain is None else mapping.gain
    clip = lambda v, lo=0.0, hi=1.0: float(np.clip(v, lo, hi))  # noqa: E731
    return replace(
        phenotype,
        name=f"{phenotype.name} ({hours_awake:g} h awake)",
        ne_tonic=clip(phenotype.ne_tonic + gain * mapping.d_ne_tonic * x),
        acetylcholine_baseline=clip(
            phenotype.acetylcholine_baseline + gain * mapping.d_acetylcholine * x),
        fatigue_ceiling=clip(phenotype.fatigue_ceiling + mapping.d_fatigue_ceiling * x, hi=0.9),
    )


# ---------------------------------------------------------------------------
# Psychomotor vigilance test
# ---------------------------------------------------------------------------

LAPSE_MS = 500.0           # Basner & Dinges 2011, full text
PVT_DURATION_S = 600.0     # 10-min PVT
PVT_TIMEOUT_MS = 30_000.0  # Basner & Dinges 2011, full text
ISI_RANGE_S = (2, 10)      # whole seconds, from the last response (ibid.)
#: State-model steps per trial; BrainState time is in arbitrary units.
_STEP_DT = 1.0
_REFERENCE_TRIALS = 95     # about 9 stimuli per minute (ibid.)

_RATCLIFF_NOISE_SD = 0.1   # ASSUMED scaling convention, see module docstring


@dataclass(frozen=True)
class PVTParams:
    """One-boundary diffusion parameters, in unit-noise scaling.

    Defaults are the nondeprived group means of Ratcliff & Van Dongen (2011,
    Table 3) divided by the assumed noise SD of 0.1.
    """

    boundary: float = 0.092 / _RATCLIFF_NOISE_SD
    drift: float = 0.770 / _RATCLIFF_NOISE_SD        # mean drift when rested (1/s)
    drift_sd: float = 0.292 / _RATCLIFF_NOISE_SD     # across-trial SD, eta (1/s)
    non_decision_ms: float = 175.0
    non_decision_range_ms: float = 103.0
    # Changes "across test bouts" reported in the text (about +12 and +20 ms),
    # applied in proportion to pressure and reached at the mean excess
    # pressure of the calibration protocol's deprived bouts.
    d_non_decision_ms: float = 12.0
    d_non_decision_range_ms: float = 20.0


PVT = PVTParams()

#: Ratcliff & Van Dongen 2011, Table 3: deprived / nondeprived mean drift.
RATCLIFF_DRIFT_RATIO = 0.500 / 0.770
#: Their protocol as assumed here: awake from 10:00, a bout every 2 h.
_CAL = TwoProcessParams(wake_time_h=10.0)
_CAL_NONDEPRIVED_H = tuple(range(2, 22, 2))   # first 10 bouts
_CAL_DEPRIVED_H = tuple(range(18, 38, 2))     # last 10 bouts


def _trial_gain(state: BrainState) -> float:
    """Precision x motivation, the state model's contribution to drift."""
    return state.precision * (0.70 + 0.30 * state.value_gate)


def _mean_gain(phenotype: Phenotype, n_trials: int = _REFERENCE_TRIALS) -> float:
    """Deterministic mean of ``_trial_gain`` over a test (state lapses off)."""
    state = BrainState(phenotype=replace(phenotype, lapse_rate=0.0),
                       _rng=np.random.default_rng(0))
    state.reset()
    total = 0.0
    for _ in range(n_trials):
        state.update(dt=_STEP_DT, dopamine_decay=0.012, task_demand=0.6)
        total += _trial_gain(state)
    return total / n_trials


@lru_cache(maxsize=1)
def _reference_gain() -> float:
    """Rested neurotypical mean gain: the level at which drift equals PVT.drift."""
    return _mean_gain(NEUROTYPICAL)


def calibration_drift_ratio(gain: float) -> float:
    """Deprived / nondeprived mean drift of the reference phenotype in the
    Ratcliff & Van Dongen protocol, for a given mapping gain."""
    m = PressureMapping(gain=gain)
    mean = lambda hours: float(np.mean([  # noqa: E731
        _mean_gain(sleep_deprived(NEUROTYPICAL, h, mapping=m, two_process=_CAL)) for h in hours
    ]))
    return mean(_CAL_DEPRIVED_H) / mean(_CAL_NONDEPRIVED_H)


def calibrate_gain(target: float = RATCLIFF_DRIFT_RATIO, tol: float = 1e-4) -> float:
    """Solve ``calibration_drift_ratio(gain) == target`` by bisection."""
    lo, hi = 0.0, 40.0
    if calibration_drift_ratio(hi) > target:
        raise RuntimeError("target drift ratio not reachable")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if calibration_drift_ratio(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _calibration_mean_excess() -> float:
    return float(np.mean([excess_pressure(h, _CAL) for h in _CAL_DEPRIVED_H]))


#: Outcome metrics, with the sign that makes "worse when sleep-deprived" positive.
PVT_METRICS = {
    "lapses": +1, "lapse_probability": +1, "mean_speed": -1, "slowest10_speed": -1,
    "mean_rt": +1, "median_rt": +1, "fastest10_rt": +1,
}


def pvt_metrics(rt_ms: np.ndarray) -> dict:
    """Standard PVT outcomes. Speeds are in responses per second (1000 / RT)."""
    rt = np.sort(np.asarray(rt_ms, dtype=float))
    k = max(1, int(round(0.10 * rt.size)))
    speed = 1000.0 / rt
    lapses = float((rt >= LAPSE_MS).sum())
    return {
        "lapses": lapses,
        "lapse_probability": lapses / rt.size,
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
    vulnerability: float = 1.0,
    duration_s: float = PVT_DURATION_S,
    excess: Optional[float] = None,
    params: PVTParams = PVT,
    two_process: TwoProcessParams = TwoProcessParams(),
    return_onsets: bool = False,
):
    """Reaction times (ms) for one PVT administered ``hours_awake`` after waking.

    The test runs for ``duration_s``; the number of trials is whatever fits,
    so long lapses reduce it, as in the real task. With ``return_onsets`` also
    returns each stimulus onset time (s from test start).
    """
    if excess is None:
        excess = excess_pressure(hours_awake, two_process)
    mapping = PressureMapping()
    x = effective_pressure(excess, caffeine, vulnerability, mapping)
    pheno = sleep_deprived(phenotype, hours_awake, caffeine, vulnerability, mapping, excess=excess)

    rel = x / _calibration_mean_excess()
    ter = params.non_decision_ms + params.d_non_decision_ms * rel
    st = params.non_decision_range_ms + params.d_non_decision_range_ms * rel

    rng = np.random.default_rng(seed)
    state = BrainState(phenotype=pheno, _rng=rng)
    state.reset()
    ref = _reference_gain()
    a = params.boundary

    t, rts, onsets = 0.0, [], []
    while True:
        t += float(rng.integers(ISI_RANGE_S[0], ISI_RANGE_S[1] + 1))
        if t >= duration_s:
            break
        state.update(dt=_STEP_DT, dopamine_decay=0.012, task_demand=0.6)
        # Across-trial drift variability; negative draws set to zero, the
        # constrained variant Ratcliff & Van Dongen report as fitting as well.
        v = max(0.0, rng.normal(params.drift * _trial_gain(state) / ref, params.drift_sd))
        if v > 1e-6:
            decision_s = rng.wald(a / v, a * a)
        else:
            # Driftless diffusion still reaches the bound: first-passage time
            # is Levy-distributed, a^2 / Z^2 with Z standard normal.
            decision_s = a * a / max(rng.normal() ** 2, 1e-12)
        decision_ms = min(decision_s * 1000.0, PVT_TIMEOUT_MS)
        rt = ter + rng.uniform(-0.5 * st, 0.5 * st) + decision_ms
        rt = float(np.clip(rt, 100.0, PVT_TIMEOUT_MS))
        onsets.append(t)
        rts.append(rt)
        t += rt / 1000.0
    rts = np.array(rts)
    return (rts, np.array(onsets)) if return_onsets else rts


# ---------------------------------------------------------------------------
# Simulated studies
# ---------------------------------------------------------------------------

def _participant(base: Phenotype, seed: int, p: int, vulnerability_sd: float):
    rng = np.random.default_rng(seed * 100_000 + p)
    person = jitter_phenotype(base, rng)
    vuln = float(rng.lognormal(0.0, vulnerability_sd)) if vulnerability_sd > 0 else 1.0
    return person, vuln


def paired_effect_sizes(rested_rows: list, deprived_rows: list) -> dict:
    """Basner & Dinges' effect size: mean within-subject difference divided by
    the SD of within-subject differences, signed so positive = worse."""
    out = {}
    for metric, sign in PVT_METRICS.items():
        rested = np.array([r[metric] for r in rested_rows])
        deprived = np.array([r[metric] for r in deprived_rows])
        diff = sign * (deprived - rested)
        sd = diff.std(ddof=1)
        out[metric] = {
            "rested": float(rested.mean()),
            "deprived": float(deprived.mean()),
            "difference_mean": float((deprived - rested).mean()),
            "difference_sd": float(sd),
            "effect_size": float(diff.mean() / sd) if sd > 0 else float("nan"),
        }
    return out


def deprivation_study(
    n_participants: int = 31,
    rested_hours: tuple[float, ...] = (1, 3, 5, 7, 9, 11, 13),
    deprived_hours: tuple[float, ...] = (15, 17, 19, 21, 23, 25, 27, 29, 31, 33),
    phenotype_key: str = "neurotypical",
    caffeine: float = 0.0,
    seed: int = 0,
    vulnerability_sd: float = 0.5,
    duration_s: float = PVT_DURATION_S,
    return_tests: bool = False,
) -> dict:
    """Simulate the Basner & Dinges total-sleep-deprivation design.

    Wake at 08:00, a PVT every 2 h for 33 h; tests 1-7 are averaged within
    participant as the rested state and tests 8-17 as the deprived state.

    Each participant is an individual perturbation of the phenotype with their
    own vulnerability to sleep loss (log-normal, median 1; the SD is an
    assumption). Without that spread everyone responds identically and paired
    effect sizes are inflated, because they are scaled by the SD of the
    within-person change.

    With ``return_tests`` the result also has ``"_tests"``: per participant, a
    dict from hours awake to that test's metrics.
    """
    base = get_phenotype(phenotype_key)
    rows = {"rested": [], "deprived": []}
    all_tests = []
    for p in range(n_participants):
        person, vuln = _participant(base, seed, p, vulnerability_sd)
        per_hour = {}
        for label, hours in (("rested", rested_hours), ("deprived", deprived_hours)):
            tests = []
            for h in hours:
                m = pvt_metrics(simulate_pvt(
                    person, h, caffeine, seed=seed * 100_000 + p * 100 + int(h),
                    vulnerability=vuln, duration_s=duration_s))
                per_hour[h] = m
                tests.append(m)
            rows[label].append({m: float(np.mean([t[m] for t in tests])) for m in PVT_METRICS})
        all_tests.append(per_hour)
    out = paired_effect_sizes(rows["rested"], rows["deprived"])
    if return_tests:
        out["_tests"] = all_tests
    return out


def partial_deprivation_study(
    n_participants: int = 43,
    restricted_nights: int = 5,
    restricted_tib_h: float = 4.0,
    test_clock_h: tuple[float, ...] = (12.0, 16.0, 20.0),
    phenotype_key: str = "neurotypical",
    seed: int = 0,
    vulnerability_sd: float = 0.5,
) -> dict:
    """Simulate the Basner & Dinges partial-sleep-deprivation design.

    Five nights of 4 h time in bed ending at the habitual wake time; daytime
    tests on the following day against the same tests on a baseline day.
    Process S is carried across the nights with ``process_s_schedule``.

    The result includes ``"_excess_pressure"`` at each test. With the default
    two-process parameters it is zero at every daytime test, so the simulated
    conditions differ only by sampling noise: four hours of sleep discharge
    most of Process S, and "excess" is defined against a normal day's peak.
    """
    tp = TwoProcessParams()
    base = get_phenotype(phenotype_key)
    hours = [(c - tp.wake_time_h) % 24.0 for c in test_clock_h]
    nights = [restricted_tib_h] * restricted_nights
    x_restricted = [excess_pressure_schedule(nights, h, tp) for h in hours]
    x_baseline = [excess_pressure(h, tp) for h in hours]
    rows = {"rested": [], "deprived": []}
    for p in range(n_participants):
        person, vuln = _participant(base, seed, p, vulnerability_sd)
        for label, xs, offset in (("rested", x_baseline, 0), ("deprived", x_restricted, 50)):
            tests = [
                pvt_metrics(simulate_pvt(person, h, seed=seed * 100_000 + p * 100 + offset + i,
                                         vulnerability=vuln, excess=x))
                for i, (h, x) in enumerate(zip(hours, xs))
            ]
            rows[label].append({m: float(np.mean([t[m] for t in tests])) for m in PVT_METRICS})
    out = paired_effect_sizes(rows["rested"], rows["deprived"])
    out["_excess_pressure"] = {"baseline": x_baseline, "restricted": x_restricted}
    return out


# ---------------------------------------------------------------------------
# Literature
# ---------------------------------------------------------------------------

#: Basner & Dinges 2011, read in full text (PMC3079937). Effect sizes with
#: 95% nonparametric bootstrap confidence intervals, 10-min PVT.
LITERATURE = {
    "source": "Basner & Dinges 2011, Sleep 34:581-591, Tables 2 and 4 (full text, PMC3079937)",
    "tsd": {  # 33 h total sleep deprivation, N = 31
        "mean_speed": (1.93, 1.55, 2.65),
        "lapses": (1.86, 1.45, 2.59),
        "slowest10_speed": (1.86, 1.54, 2.58),
        "lapse_probability": (1.59, 1.27, 2.16),
        "fastest10_rt": (1.54, 1.22, 2.08),
        "mean_rt": (0.64, 0.53, 1.23),
        "median_rt": (0.38, 0.33, 1.83),
    },
    "tsd_without_two_extreme_participants": {"median_rt": 1.62, "mean_rt": 1.09},
    "tsd_differences": {  # deprived - rested, mean and SD of within-subject differences
        "lapses": (11.07, 5.94),
        "mean_speed": (-0.659, 0.341),
    },
    "psd": {  # five nights of 4 h time in bed, N = 43
        "mean_speed": (1.21, 0.94, 1.59),
        "fastest10_rt": (1.13, 0.87, 1.51),
        "slowest10_speed": (1.11, 0.78, 1.57),
        "median_rt": (0.96, 0.74, 1.29),
        "lapses": (0.91, 0.71, 1.18),
        "lapse_probability": (0.88, 0.69, 1.13),
        "mean_rt": (0.43, 0.35, 0.91),
    },
    "psd_differences": {"lapses": (7.82, 8.58), "mean_speed": (-0.545, 0.452)},
    "sensitive_metrics": ["lapses", "mean_speed", "slowest10_speed"],
    "sensitive_band": (1.59, 1.94),
    "insensitive_metrics": ["mean_rt", "median_rt"],
    "insensitive_note": (
        "lowest effect sizes in TSD, driven by two extreme participants; "
        "still ranked 8th and 10th of 10 without them"
    ),
    "time_course": "TSD effect sizes rise steeply after 15-17 h awake and peak at 25 or 27 h awake",
    "excess_wakefulness": (
        "Van Dongen et al. 2003 (abstract): lapses near-linear in cumulative "
        "wakefulness beyond 15.84 h (s.e. 0.73 h)"
    ),
}

CRITICAL_WAKE_H = 15.84  # Van Dongen et al. 2003, abstract

#: Why v0.1 failed on lapses. Computed with the v0.1 code (commit 952ec2e),
#: 5 simulated studies of 31 participants unless stated. Kept as a record.
DIAGNOSIS_V0_1 = {
    "mechanism": (
        "v0.1 raised the rate and depth of a per-step 'lapse' state in which "
        "precision, hence drift, is multiplied by (1 - depth). A lapse-state "
        "trial becomes a PVT lapse (RT >= 500 ms) only if the depth is large "
        "enough to push decision time past about 330 ms, which for a typical "
        "participant it is not."
    ),
    "at_24h_awake_p_rt_ge_500_given_lapse_state": {
        "vulnerability_1": 0.115, "vulnerability_2": 0.623, "vulnerability_3": 0.924},
    "at_24h_awake_median_rt_ms_lapse_state_vs_normal_vulnerability_1": [370.0, 289.8],
    "lapse_increase_by_vulnerability_bin": {
        "<0.8": 0.33, "0.8-1.25": 1.70, "1.25-2": 5.78, ">2": 18.19},
    "share_of_group_lapse_increase_from_top_3_of_31": 0.48,
    "fraction_of_participants_gaining_under_half_a_lapse": 0.33,
    "rank_correlation_vulnerability_vs_lapse_increase": 0.85,
    "lapse_difference_mean_sd": [3.41, 5.32],
    "published_lapse_difference_mean_sd": [11.07, 5.94],
    "rested_p_rt_ge_500": 0.0,
    "rested_rt_sd_ms": 31.2,
    "conclusion": (
        "Lapses were gated by a threshold in vulnerability: a third of "
        "participants gained essentially none and three of 31 carried half "
        "the group increase, so the mean difference was small relative to "
        "its SD. Meanwhile every lapse-state trial was slowed by ~80 ms, "
        "which moved speed and median RT in everyone. The rested RT "
        "distribution had no slow tail at all (SD 31 ms, no RT >= 500 ms in "
        "19,000 trials) because the diffusion had no across-trial drift "
        "variability."
    ),
}


def check_against_literature(study: dict) -> dict:
    """Compare a simulated TSD study with Basner & Dinges' Table 2."""
    es = {m: study[m]["effect_size"] for m in PVT_METRICS}
    insensitive = max(es[m] for m in LITERATURE["insensitive_metrics"])
    beats_rt = {m: bool(es[m] > insensitive) for m in LITERATURE["sensitive_metrics"]}
    lo, hi = LITERATURE["sensitive_band"]
    return {
        "ordering_expected": "lapses, 1/RT metrics > mean RT, median RT",
        "beats_mean_and_median_rt": beats_rt,
        "ordering_ok": all(beats_rt.values()),
        "sensitive_in_band": {m: bool(lo <= es[m] <= hi) for m in LITERATURE["sensitive_metrics"]},
        "in_published_ci": {m: bool(LITERATURE["tsd"][m][1] <= es[m] <= LITERATURE["tsd"][m][2])
                            for m in LITERATURE["tsd"]},
        "effect_sizes": es,
        "source": LITERATURE["source"],
    }
