"""Behavioural read-out: reaction times, ex-Gaussian fitting, and validation.

Why this module exists
----------------------
A simulation of a condition is only worth anything if it makes a prediction you
could be wrong about. This module turns the internal state trajectory into
**reaction times**, fits the standard ex-Gaussian description to them, and
compares the result against the published ADHD literature.

The target finding
------------------
Increased intra-individual reaction-time variability is the most robustly
replicated cognitive signature of ADHD. When RT distributions are decomposed
into an ex-Gaussian — a Gaussian of mean ``mu`` and SD ``sigma`` convolved with
an exponential of mean ``tau`` — the group difference is carried
disproportionately by **tau**, the slow tail:

    tau  :  large ADHD-vs-control difference
    sigma:  moderate
    mu   :  small

See Leth-Steensen, Elbaz & Douglas (2000, *Acta Psychologica* 104:167-190) for
the original decomposition in ADHD, and Kofler et al. (2013, *Clinical
Psychology Review* 33:795-811) for the meta-analysis. The usual interpretation
is that the tail reflects occasional **attentional lapses** rather than a
uniform slowing (Sonuga-Barke & Castellanos 2007, *Neurosci Biobehav Rev*
31:977-986).

That ordering — ``tau > sigma > mu`` — is the prediction this model is tested
against.

Caveat: the lapse mechanism in :class:`brainnn.core.state.BrainState` is *not*
what produces the tail here. With ``lapse_rate=0`` for every phenotype the
ADHD tau and d(tau) are almost unchanged; the tail comes from the higher
``precision_jitter`` of the ADHD phenotypes passed through the hyperbolic
``boundary / drift`` rule. Passing the ordering test therefore does not
support the lapse account specifically.

Honest scope
------------
The phenotype parameters in :mod:`brainnn.core.phenotypes` were **not fitted**
to reaction-time data. The claim being checked is qualitative: does the
mechanism reproduce the *ordering and rough relative magnitude* of the three
effect sizes? Absolute effect sizes should not be read as predictions, and a
match on ordering is weak evidence — it is one of a small number of possible
orderings. It is, however, a result the model could have failed to produce.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from brainnn.core.state import BrainState
from dataclasses import replace

from brainnn.core.phenotypes import Phenotype, get_phenotype


# ---------------------------------------------------------------------------
# Reaction-time generation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RTParams:
    """Parameters mapping internal state onto a reaction time.

    The formulation is a simplified accumulator: evidence rises at a rate set
    by current attentional precision and value gating, and a response is made
    when it reaches a bound. Decision time is therefore ``boundary / drift``,
    which is hyperbolic in drift — a modest drop in precision produces a
    disproportionately long RT. That non-linearity, applied to trial-to-trial
    precision jitter, is what generates the heavy right tail; stochastic
    lapses contribute little (see the module docstring).
    """

    non_decision_ms: float = 180.0   # sensory encoding + motor execution
    boundary: float = 1.0            # evidence required for a response
    drift_scale: float = 8.5         # converts precision into drift rate
    drift_floor: float = 0.35        # prevents divide-by-zero on total collapse
    motor_noise_ms: float = 22.0     # residual Gaussian variability
    max_rt_ms: float = 4000.0        # responses beyond this are treated as misses

    # Decision rule. "hyperbolic" is the original deterministic boundary/drift
    # with jittered precision. "diffusion" is a single-boundary diffusion: noisy
    # evidence accumulates at a drift set by precision until it hits the bound,
    # so decision time is a Wald (inverse-Gaussian) first-passage time. The skew
    # then comes from within-trial noise and from low-drift trials (lapses),
    # not from the phenotype's ``precision_jitter``, which this rule ignores.
    # Experimental: phenotypes have not been re-tuned for it.
    rt_model: str = "hyperbolic"
    diff_boundary: float = 1.9       # bound, in units of the diffusion noise SD
    diff_drift_scale: float = 17.5   # converts precision x motivation into drift (1/s)
    diff_drift_floor: float = 0.5    # 1/s


def trial_rt(state: BrainState, params: RTParams, rng: np.random.Generator) -> float:
    """Generate a single reaction time, in milliseconds, from the current state.

    Drift is driven mainly by precision (ACh/NE) and modulated by value gating
    (DA): you respond fast when you are both sharp and motivated.

    Precision is jittered trial to trial. Attention does not sit at a constant
    level punctuated by discrete lapses — it fluctuates continuously, and that
    continuous fluctuation is what populates the Gaussian (``sigma``) component
    of the distribution. Without it the fit degenerates, with ``tau`` absorbing
    essentially all the variance and ``sigma`` collapsing to zero.
    """
    if params.rt_model == "diffusion":
        motivation = 0.70 + 0.30 * state.value_gate
        drift = max(params.diff_drift_scale * state.precision * motivation,
                    params.diff_drift_floor)
        # First passage of unit-noise diffusion to a bound a at drift v:
        # Wald with mean a/v and shape a^2 (seconds).
        decision_s = rng.wald(params.diff_boundary / drift, params.diff_boundary ** 2)
        rt = params.non_decision_ms + decision_s * 1000.0
        rt += rng.normal(0.0, params.motor_noise_ms)
        return float(np.clip(rt, 1.0, params.max_rt_ms))
    if params.rt_model != "hyperbolic":
        raise ValueError(f"unknown rt_model {params.rt_model!r}")

    jittered_precision = state.precision * (
        1.0 + rng.normal(0.0, state.phenotype.precision_jitter)
    )
    jittered_precision = float(np.clip(jittered_precision, 0.02, 1.0))

    # Dopaminergic gating affects engagement more than speed-once-engaged, so
    # its coupling to drift is deliberately weaker than precision's.
    motivation = 0.70 + 0.30 * state.value_gate
    drift = params.drift_scale * jittered_precision * motivation
    drift = max(drift, params.drift_floor)

    decision_ms = (params.boundary / drift) * 1000.0
    rt = params.non_decision_ms + decision_ms
    rt += rng.normal(0.0, params.motor_noise_ms)
    return float(np.clip(rt, 1.0, params.max_rt_ms))


def simulate_session(
    phenotype: Phenotype,
    n_trials: int = 300,
    seed: int = 0,
    params: Optional[RTParams] = None,
    dt: float = 1.0,
    dopamine_decay: float = 0.012,
    task_demand: float = 0.6,
    reward_every: int = 25,
    reward_size: float = 0.35,
    burn_in: int = 0,
) -> dict:
    """Run one simulated participant through a sustained-attention task.

    The task is deliberately boring — intermittent small rewards, constant
    demand — because that is the condition under which ADHD RT differences are
    largest. Returns the RT vector plus the state trajectory.

    ``burn_in`` advances the state that many steps before the first trial, so
    the session starts from the phenotype's steady state rather than from
    ``reset()``. Default 0 keeps earlier results reproducible.
    """
    if params is None:
        params = RTParams()

    rng = np.random.default_rng(seed)
    state = BrainState(phenotype=phenotype, _rng=rng)
    state.reset()
    for _ in range(burn_in):
        state.update(dt=dt, dopamine_decay=dopamine_decay, task_demand=task_demand)

    rts = np.empty(n_trials)
    lapses = np.zeros(n_trials, dtype=bool)
    precision = np.empty(n_trials)

    for i in range(n_trials):
        state.update(dt=dt, dopamine_decay=dopamine_decay, task_demand=task_demand)
        if reward_every and i > 0 and i % reward_every == 0:
            state.receive_stimulus(reward_size)

        rts[i] = trial_rt(state, params, rng)
        lapses[i] = state.lapse_active
        precision[i] = state.precision

    return {
        "rt": rts,
        "lapse": lapses,
        "precision": precision,
        "phenotype": phenotype.name,
        "state": state,
    }


# ---------------------------------------------------------------------------
# Ex-Gaussian fitting
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExGaussian:
    """Ex-Gaussian parameters: Normal(mu, sigma) convolved with Exponential(tau)."""

    mu: float
    sigma: float
    tau: float

    @property
    def mean(self) -> float:
        return self.mu + self.tau

    def __str__(self) -> str:
        return f"mu={self.mu:.1f} sigma={self.sigma:.1f} tau={self.tau:.1f}"


def _fit_exgaussian_moments(rt: np.ndarray) -> ExGaussian:
    """Closed-form method-of-moments fit. Used to initialise MLE and as a
    fallback if the optimiser fails.

    For ``X = N(mu, sigma) + Exp(tau)``:

        mean               = mu + tau
        variance           = sigma^2 + tau^2
        third central mom. = 2 * tau^3
    """
    m1 = float(rt.mean())
    m2 = float(rt.var(ddof=1))
    m3 = float(((rt - m1) ** 3).mean())
    tau = (m3 / 2.0) ** (1.0 / 3.0) if m3 > 0 else 0.0
    sigma_sq = m2 - tau ** 2
    sigma = float(np.sqrt(sigma_sq)) if sigma_sq > 0 else 0.0
    return ExGaussian(mu=float(m1 - tau), sigma=sigma, tau=float(tau))


def fit_exgaussian(rt: np.ndarray) -> ExGaussian:
    """Fit an ex-Gaussian by maximum likelihood.

    Uses ``scipy.stats.exponnorm`` (whose shape parameter is ``K = tau/sigma``)
    with a method-of-moments initial guess. MLE is what the ADHD reaction-time
    literature uses, and it matters here: when the exponential tail is large,
    method of moments squeezes ``sigma`` toward zero because it assigns all
    excess variance to ``tau``. MLE separates the two components properly.

    Falls back to the moments estimate if optimisation fails or returns a
    degenerate solution.

    Raises:
        ValueError: if fewer than 10 trials are supplied.
    """
    rt = np.asarray(rt, dtype=float)
    if rt.size < 10:
        raise ValueError(f"need at least 10 trials to fit, got {rt.size}")

    init = _fit_exgaussian_moments(rt)
    sigma0 = max(init.sigma, 1.0)
    tau0 = max(init.tau, 1.0)

    try:
        from scipy.stats import exponnorm
        K, loc, scale = exponnorm.fit(rt, tau0 / sigma0, loc=init.mu, scale=sigma0)
        mu, sigma, tau = float(loc), float(scale), float(K * scale)
        finite = all(np.isfinite(v) for v in (mu, sigma, tau))
        if finite and sigma > 0 and tau >= 0:
            return ExGaussian(mu=mu, sigma=sigma, tau=tau)
    except Exception:
        pass
    return init


def iiv_metrics(rt: np.ndarray) -> dict:
    """Conventional intra-individual variability measures.

    Reported alongside the ex-Gaussian because the older ADHD literature uses
    SD and coefficient of variation, and they are easier to interpret.
    """
    rt = np.asarray(rt, dtype=float)
    mean = float(rt.mean())
    sd = float(rt.std(ddof=1))
    return {
        "mean_rt": mean,
        "sd_rt": sd,
        "cv": sd / mean if mean > 0 else float("nan"),
        "p90_minus_p50": float(np.percentile(rt, 90) - np.percentile(rt, 50)),
    }


# ---------------------------------------------------------------------------
# Group comparison
# ---------------------------------------------------------------------------

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for two independent samples, pooled SD."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return float("nan")
    pooled_var = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    if pooled_var <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(pooled_var))


def jitter_phenotype(
    pheno: Phenotype, rng: np.random.Generator, scale: float = 1.0
) -> Phenotype:
    """Perturb a phenotype to represent one individual.

    A phenotype is a group *centre*, not a person. Real participants differ
    substantially within a diagnostic category, and without that heterogeneity
    simulated groups separate perfectly and effect sizes become meaningless —
    every "participant" would be the same person under a different random seed.

    Perturbations are multiplicative and modest, applied to the parameters that
    individual differences plausibly load on.
    """
    def jit(value: float, sd: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return float(np.clip(value * (1.0 + rng.normal(0.0, sd * scale)), lo, hi))

    return replace(
        pheno,
        tonic_dopamine=jit(pheno.tonic_dopamine, 0.22),
        acetylcholine_baseline=jit(pheno.acetylcholine_baseline, 0.18),
        ne_tonic=jit(pheno.ne_tonic, 0.12),
        lapse_rate=jit(pheno.lapse_rate, 0.50, hi=0.5),
        lapse_depth=jit(pheno.lapse_depth, 0.25),
        precision_jitter=jit(pheno.precision_jitter, 0.20, hi=0.6),
        fatigue_ceiling=jit(pheno.fatigue_ceiling, 0.20),
    )


def simulate_group(
    phenotype_key: str,
    n_participants: int = 40,
    n_trials: int = 300,
    medication: str = "none",
    seed: int = 0,
    heterogeneity: float = 1.0,
    params: Optional[RTParams] = None,
) -> dict:
    """Simulate a group of participants and fit each one individually.

    Fitting per participant and then comparing parameters across groups is the
    standard procedure in this literature; pooling trials across people would
    confound within- and between-person variability.

    Args:
        heterogeneity: scales between-participant parameter spread. Set to 0 to
            disable individual differences (useful for isolating mechanism, but
            it inflates effect sizes enormously).
    """
    pheno = get_phenotype(phenotype_key, medication)
    mus, sigmas, taus, means, sds, lapse_rates = [], [], [], [], [], []

    for p in range(n_participants):
        p_rng = np.random.default_rng(seed * 10_000 + p + 7_777)
        indiv = (
            jitter_phenotype(pheno, p_rng, heterogeneity)
            if heterogeneity > 0 else pheno
        )
        session = simulate_session(indiv, n_trials=n_trials, seed=seed * 10_000 + p, params=params)
        fit = fit_exgaussian(session["rt"])
        iiv = iiv_metrics(session["rt"])
        mus.append(fit.mu)
        sigmas.append(fit.sigma)
        taus.append(fit.tau)
        means.append(iiv["mean_rt"])
        sds.append(iiv["sd_rt"])
        lapse_rates.append(float(session["lapse"].mean()))

    return {
        "phenotype": pheno.name,
        "mu": np.array(mus),
        "sigma": np.array(sigmas),
        "tau": np.array(taus),
        "mean_rt": np.array(means),
        "sd_rt": np.array(sds),
        "observed_lapse_rate": np.array(lapse_rates),
    }


def compare_groups(clinical: dict, control: dict) -> dict:
    """Effect sizes for each ex-Gaussian parameter, clinical minus control."""
    return {
        "mu": cohens_d(clinical["mu"], control["mu"]),
        "sigma": cohens_d(clinical["sigma"], control["sigma"]),
        "tau": cohens_d(clinical["tau"], control["tau"]),
        "mean_rt": cohens_d(clinical["mean_rt"], control["mean_rt"]),
        "sd_rt": cohens_d(clinical["sd_rt"], control["sd_rt"]),
    }


# Qualitative target from the meta-analytic literature. Stated as an ordering
# plus loose magnitude bands rather than point estimates, because the published
# values vary substantially with task and sample.
LITERATURE_PATTERN = {
    "ordering": ("tau", "sigma", "mu"),
    "bands": {
        "tau": (0.60, 1.30),    # large
        "sigma": (0.30, 0.90),  # moderate
        "mu": (0.00, 0.60),     # small
    },
    "source": (
        "Kofler et al. 2013, Clin Psychol Rev 33:795-811 (meta-analysis); "
        "Leth-Steensen et al. 2000, Acta Psychol 104:167-190"
    ),
    # Stated up front so nobody reads the ordering result as more than it is.
    "known_limitations": [
        "tau is overproduced: simulated ADHD/control tau ratios run ~3.5-5x "
        "against ~1.5-2.5x in published data, so the tau effect size lands "
        "roughly twice the meta-analytic band. The ordering is reproduced; "
        "the magnitude is not. Cause: the higher trial-to-trial precision "
        "jitter of the ADHD phenotypes, passed through a decision time that "
        "is hyperbolic in precision (boundary/drift).",
        "The tail does not come from the lapse mechanism: setting lapse_rate "
        "to 0 leaves tau and d(tau) almost unchanged. The ordering result "
        "does not test the lapse account.",
        "Phenotype parameters were hand-set to reproduce the qualitative "
        "pattern, not fitted to participant data. Reproducing an ordering is "
        "weak evidence on its own; it is one of six possible orderings.",
        "The task is a single sustained-attention paradigm. The literature "
        "effect sizes vary considerably with task, so the bands are loose.",
    ],
}


def check_against_literature(effects: dict) -> dict:
    """Check whether simulated effect sizes reproduce the published pattern.

    Returns a dict with the ordering test, per-parameter band membership, and
    an overall pass/fail. The ordering test is the substantive one.
    """
    tau, sigma, mu = effects["tau"], effects["sigma"], effects["mu"]
    ordering_ok = tau > sigma > mu

    bands = LITERATURE_PATTERN["bands"]
    in_band = {k: bool(bands[k][0] <= effects[k] <= bands[k][1]) for k in bands}

    return {
        "ordering_expected": "tau > sigma > mu",
        "ordering_observed": " > ".join(
            k for k, _ in sorted(
                (("tau", tau), ("sigma", sigma), ("mu", mu)),
                key=lambda kv: kv[1], reverse=True,
            )
        ),
        "ordering_ok": bool(ordering_ok),
        "in_literature_band": in_band,
        "all_in_band": all(in_band.values()),
        "source": LITERATURE_PATTERN["source"],
    }


# ---------------------------------------------------------------------------
# Grounding in participant data: stop-signal go RTs (UCLA CNP, ds000030)
# ---------------------------------------------------------------------------
#
# Everything above is a hand-set model. The functions below read real
# per-trial reaction times, describe them, and fit the opt-in diffusion rule
# to them by maximum likelihood, so that group parameters and — just as
# importantly — between-participant spreads can be measured instead of chosen.
#
# The fitted model is exactly what ``trial_rt`` computes under
# ``rt_model="diffusion"`` with ``motor_noise_ms=0``:
#
#     RT = t0 + Wald(mean = a / v, shape = a^2)          on ordinary trials
#     RT = t0 + Wald(mean = a / (v (1 - depth)), a^2)    on lapse trials
#
# with lapse trials occurring independently with probability ``lapse_rate``.
# Dropping the Gaussian motor noise keeps the likelihood closed-form.

ANTICIPATION_S = 0.150       # go RTs faster than this are not stimulus-driven
MIN_VALID_GO_TRIALS = 72     # 75% of the 96 go trials in a CNP run


@dataclass(frozen=True)
class StopSignalSession:
    """One participant's behaviour in one stop-signal run. Times in seconds."""

    participant_id: str
    go_rt_correct: np.ndarray     # RTs of go trials answered with the correct button
    go_rt_error: np.ndarray       # RTs of go trials answered with the wrong button
    n_go: int
    n_go_omission: int
    stop_ssd: np.ndarray          # scheduled stop-signal delay per stop trial
    stop_responded: np.ndarray    # True where the participant failed to stop
    stop_rt: np.ndarray           # RT on failed stops (nan on successful stops)

    @property
    def go_accuracy(self) -> float:
        """Correct responses as a fraction of all go trials (omissions count against)."""
        return self.go_rt_correct.size / self.n_go if self.n_go else float("nan")

    @property
    def go_omission_rate(self) -> float:
        return self.n_go_omission / self.n_go if self.n_go else float("nan")

    def valid_go_rt(self, min_rt: float = ANTICIPATION_S) -> np.ndarray:
        """Correct go RTs with anticipations removed — the RT sample to model."""
        return self.go_rt_correct[self.go_rt_correct >= min_rt]


def load_stopsignal_events(path, participant_id: Optional[str] = None) -> StopSignalSession:
    """Parse a BIDS ``*_task-stopsignal_events.tsv`` file from ds000030.

    Coding, established by reading the files (all 167 share one header):

    - ``trial_type`` is ``GO``, ``STOP`` or ``NULL`` (blank inter-trial filler).
    - ``ReactionTime`` is in seconds from arrow onset; ``0`` means no response.
      The response window is 1.5 s.
    - Go ``TrialOutcome`` is ``SuccessfulGo`` (correct button), ``JUNK`` (wrong
      button, RT present) or ``UnuccessfulGo`` [sic] (no response).
    - Stop ``TrialOutcome`` is ``SuccessfulStop`` / ``UnsuccessfulStop``.
    - ``LadderTime`` is the stop-signal delay scheduled for that trial, in ms.
      ``StopSignalDelay`` is the *measured* delay in seconds and is ``0`` when
      the response came before the signal could be played, so the scheduled
      value is the one used here (they agree within 20 ms on 5000/5007 stop
      trials on which a signal was played).
    """
    import csv
    from pathlib import Path

    path = Path(path)
    if participant_id is None:
        participant_id = path.name.split("_")[0]

    required = {"trial_type", "ReactionTime", "TrialOutcome", "LadderTime"}
    correct, error, ssd, responded, stop_rt = [], [], [], [], []
    n_go = n_omit = 0
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for row in reader:
            kind = row["trial_type"]
            if kind == "GO":
                n_go += 1
                rt = float(row["ReactionTime"])
                outcome = row["TrialOutcome"]
                if rt <= 0:
                    n_omit += 1
                elif outcome == "SuccessfulGo":
                    correct.append(rt)
                else:
                    error.append(rt)
            elif kind == "STOP":
                rt = float(row["ReactionTime"])
                ssd.append(float(row["LadderTime"]) / 1000.0)
                responded.append(rt > 0)
                stop_rt.append(rt if rt > 0 else np.nan)

    return StopSignalSession(
        participant_id=participant_id,
        go_rt_correct=np.array(correct, dtype=float),
        go_rt_error=np.array(error, dtype=float),
        n_go=n_go,
        n_go_omission=n_omit,
        stop_ssd=np.array(ssd, dtype=float),
        stop_responded=np.array(responded, dtype=bool),
        stop_rt=np.array(stop_rt, dtype=float),
    )


def load_cnp_stopsignal(root, groups: tuple = ("CONTROL", "ADHD")) -> list:
    """Load every available stop-signal session for the given diagnostic groups.

    ``root`` is a directory laid out like the dataset (``participants.tsv`` and
    ``sub-*/func/sub-*_task-stopsignal_events.tsv``). Participants without an
    events file are skipped. Returns a list of dicts with ``participant_id``,
    ``diagnosis``, ``age``, ``gender`` and ``session``.
    """
    import csv
    from pathlib import Path

    root = Path(root)
    out = []
    with open(root / "participants.tsv", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["diagnosis"] not in groups:
                continue
            sub = row["participant_id"]
            path = root / sub / "func" / f"{sub}_task-stopsignal_events.tsv"
            if not path.exists():
                continue
            try:
                age = float(row.get("age", "nan"))
            except ValueError:
                age = float("nan")
            out.append({
                "participant_id": sub,
                "diagnosis": row["diagnosis"],
                "age": age,
                "gender": row.get("gender", "n/a"),
                "session": load_stopsignal_events(path, sub),
            })
    return out


def ssrt_integration(session: StopSignalSession) -> dict:
    """Stop-signal reaction time by the integration method.

    Follows the consensus guide (Verbruggen et al. 2019, *eLife* 8:e46323):
    the go RT distribution includes every go trial with a response, correct or
    not; go omissions are replaced by the slowest observed go RT; the n-th
    fastest RT is taken with ``n = p(respond | signal) x number of go trials``;
    and SSRT is that RT minus the mean stop-signal delay.

    Returns ``ssrt`` (seconds; nan if there are no stop trials), ``p_respond``
    and ``mean_ssd``. The estimate is only trustworthy when ``p_respond`` is
    not too far from 0.5; the caller decides the exclusion band.
    """
    go = np.concatenate([session.go_rt_correct, session.go_rt_error])
    if session.stop_ssd.size == 0 or go.size == 0:
        return {"ssrt": float("nan"), "p_respond": float("nan"), "mean_ssd": float("nan")}
    go = np.sort(np.concatenate([go, np.full(session.n_go_omission, go.max())]))
    p_respond = float(session.stop_responded.mean())
    mean_ssd = float(session.stop_ssd.mean())
    idx = int(np.ceil(p_respond * go.size)) - 1
    nth = go[int(np.clip(idx, 0, go.size - 1))]
    return {"ssrt": float(nth - mean_ssd), "p_respond": p_respond, "mean_ssd": mean_ssd}


# --- Wald / lapse-mixture likelihood ---------------------------------------

@dataclass(frozen=True)
class WaldFit:
    """Maximum-likelihood fit of the diffusion RT rule to one RT sample.

    Units: ``drift`` in 1/s, ``boundary`` in units of the diffusion noise SD
    (sqrt-seconds), ``non_decision_s`` in seconds. ``lapse_rate`` is the
    per-trial probability of a lapse and ``lapse_depth`` the fraction of drift
    lost during one; both are 0 for the no-lapse model.
    """

    drift: float
    boundary: float
    non_decision_s: float
    lapse_rate: float = 0.0
    lapse_depth: float = 0.0
    loglik: float = float("nan")
    n: int = 0
    n_params: int = 3

    @property
    def bic(self) -> float:
        return self.n_params * float(np.log(max(self.n, 1))) - 2.0 * self.loglik

    @property
    def mean_rt_s(self) -> float:
        base = self.boundary / self.drift
        slow = base / max(1.0 - self.lapse_depth, 1e-9)
        return self.non_decision_s + (1 - self.lapse_rate) * base + self.lapse_rate * slow


def _wald_logpdf(t: np.ndarray, v: float, a: float) -> np.ndarray:
    """Log density of the first-passage time of unit-noise diffusion with
    drift ``v`` to a bound ``a``. ``-inf`` for ``t <= 0``."""
    t = np.asarray(t, dtype=float)
    out = np.full(t.shape, -np.inf)
    ok = t > 0
    tt = t[ok]
    out[ok] = (np.log(a) - 0.5 * np.log(2.0 * np.pi) - 1.5 * np.log(tt)
               - (a - v * tt) ** 2 / (2.0 * tt))
    return out


def wald_lapse_logpdf(
    rt_s: np.ndarray, drift: float, boundary: float, non_decision_s: float,
    lapse_rate: float = 0.0, lapse_depth: float = 0.0,
) -> np.ndarray:
    """Per-trial log density of the diffusion rule with optional lapses."""
    t = np.asarray(rt_s, dtype=float) - non_decision_s
    base = _wald_logpdf(t, drift, boundary)
    if lapse_rate <= 0.0:
        return base
    slow = _wald_logpdf(t, drift * (1.0 - lapse_depth), boundary)
    with np.errstate(divide="ignore"):
        return np.logaddexp(np.log1p(-lapse_rate) + base, np.log(lapse_rate) + slow)


def sample_wald_lapse(
    n: int, drift: float, boundary: float, non_decision_s: float,
    lapse_rate: float = 0.0, lapse_depth: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Draw RTs (seconds) from the model that :func:`fit_wald` fits."""
    rng = np.random.default_rng() if rng is None else rng
    lapse = rng.random(n) < lapse_rate
    v = np.where(lapse, drift * (1.0 - lapse_depth), drift)
    return non_decision_s + rng.wald(boundary / v, boundary ** 2)


_WALD_BOUNDS = {"drift": (0.2, 40.0), "boundary": (0.1, 12.0),
                "lapse_rate": (0.0, 0.5), "lapse_depth": (0.1, 0.95)}


def fit_wald(rt_s: np.ndarray, lapses: bool = False) -> WaldFit:
    """Fit the diffusion RT rule by maximum likelihood.

    Free parameters: drift, boundary and non-decision time, plus lapse rate and
    lapse depth when ``lapses=True``. Non-decision time is constrained below
    the fastest RT. Optimised with L-BFGS-B from several moment-based starting
    points; the best likelihood wins.

    The lapse component is defined as the *slower* one (depth >= 0.1) and
    capped at half the trials, which fixes the labelling of the mixture.

    Raises:
        ValueError: if fewer than 10 trials are supplied.
    """
    from scipy.optimize import minimize

    rt = np.asarray(rt_s, dtype=float)
    if rt.size < 10:
        raise ValueError(f"need at least 10 trials to fit, got {rt.size}")
    t0_max = float(rt.min()) - 1e-3
    if t0_max <= 0:
        raise ValueError("RTs must be positive and in seconds")

    def nll(x: np.ndarray) -> float:
        if lapses:
            ll = wald_lapse_logpdf(rt, x[0], x[1], x[2], x[3], x[4])
        else:
            ll = wald_lapse_logpdf(rt, x[0], x[1], x[2])
        total = -float(ll.sum())
        return total if np.isfinite(total) else 1e12

    bounds = [_WALD_BOUNDS["drift"], _WALD_BOUNDS["boundary"], (0.0, t0_max)]
    if lapses:
        bounds += [_WALD_BOUNDS["lapse_rate"], _WALD_BOUNDS["lapse_depth"]]

    starts = []
    for frac in (0.3, 0.6, 0.9):
        t0 = frac * t0_max
        t = rt - t0
        m, s2 = float(t.mean()), float(t.var(ddof=1))
        v = float(np.clip(np.sqrt(m / max(s2, 1e-9)), *_WALD_BOUNDS["drift"]))
        a = float(np.clip(m * v, *_WALD_BOUNDS["boundary"]))
        if lapses:
            for p, d in ((0.05, 0.5), (0.15, 0.3), (0.02, 0.7)):
                starts.append([v, a, t0, p, d])
        else:
            starts.append([v, a, t0])

    best = None
    for x0 in starts:
        res = minimize(nll, np.array(x0), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    return WaldFit(
        drift=float(x[0]), boundary=float(x[1]), non_decision_s=float(x[2]),
        lapse_rate=float(x[3]) if lapses else 0.0,
        lapse_depth=float(x[4]) if lapses else 0.0,
        loglik=-float(best.fun), n=int(rt.size), n_params=5 if lapses else 3,
    )


def heldout_loglik(
    logpdf: np.ndarray, contaminant: float = 0.01, window_s: float = 1.5,
) -> float:
    """Mean per-trial log-likelihood on held-out trials.

    A shifted Wald assigns zero density to any RT at or below its fitted
    non-decision time, so a single fast held-out trial would give ``-inf``.
    Evaluation therefore mixes every model with the same small uniform
    contaminant over the response window. This is applied at evaluation only,
    identically to every model being compared; fits are not affected.
    """
    floor = np.log(contaminant / window_s)
    with np.errstate(divide="ignore"):
        return float(np.logaddexp(np.log1p(-contaminant) + np.asarray(logpdf), floor).mean())


def exgaussian_logpdf(rt: np.ndarray, fit: ExGaussian) -> np.ndarray:
    """Per-trial ex-Gaussian log density (same units as the fit)."""
    from scipy.stats import exponnorm, norm

    if fit.sigma <= 0:
        return np.full(np.shape(rt), -np.inf)
    if fit.tau <= 1e-6 * fit.sigma:
        return norm.logpdf(rt, loc=fit.mu, scale=fit.sigma)
    return exponnorm.logpdf(rt, fit.tau / fit.sigma, loc=fit.mu, scale=fit.sigma)


# --- Between-participant distributions -------------------------------------

GROUP_PARAM_NAMES = ("log_drift", "log_boundary", "non_decision_s")


def derive_group_distribution(drift, boundary, non_decision_s) -> dict:
    """Summarise per-participant diffusion fits as a group distribution.

    The group is described by a multivariate normal over
    ``(log drift, log boundary, non-decision time)``: its mean is the group
    centre and its covariance the between-participant spread, including the
    strong correlations among the three (drift and boundary trade off). Note
    that the covariance of *fitted* parameters contains estimation noise as
    well as true individual differences, so it overstates the latter.
    """
    theta = np.column_stack([
        np.log(np.asarray(drift, float)),
        np.log(np.asarray(boundary, float)),
        np.asarray(non_decision_s, float),
    ])
    return {
        "params": list(GROUP_PARAM_NAMES),
        "n": int(theta.shape[0]),
        "mean": theta.mean(axis=0).tolist(),
        "cov": np.cov(theta, rowvar=False).tolist(),
    }


def sample_group_parameters(dist: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` participants from a group distribution.

    Returns an ``(n, 3)`` array of ``(drift, boundary, non_decision_s)``.
    Non-decision time is truncated at zero.
    """
    x = rng.multivariate_normal(np.asarray(dist["mean"]), np.asarray(dist["cov"]), size=n)
    return np.column_stack([np.exp(x[:, 0]), np.exp(x[:, 1]), np.clip(x[:, 2], 0.0, None)])


# Fitted to go-trial RTs of the in-scanner stop-signal task, UCLA CNP
# (OpenNeuro ds000030): 124 control adults and 40 adults with ADHD, ~94 valid
# trials each, no-lapse diffusion model. Produced by scripts/fit_adhd_cnp.py
# and stored in checkpoints/adhd_cnp_fit.json ("group_distributions"); a test
# checks the two stay in step. Mean and covariance are over
# (log drift [1/s], log boundary, non-decision time [s]).
#
# Read these with three cautions, all quantified in the JSON:
#   - The two groups do not differ detectably on any parameter (|g| <= 0.2,
#     every 95% interval spans zero). Separate entries are kept so the
#     comparison can be simulated, not because a difference was found.
#   - With ~94 trials boundary and non-decision time are poorly separated
#     (recovery r = 0.78 and 0.74), and 31% of participants fit best with a
#     non-decision time of zero, which is not physiological. Treat the triple
#     as a description of the RT distribution, not as three mechanisms.
#   - The covariance includes estimation noise, so it overstates true
#     between-person spread in the parameters; the spread of the *simulated
#     RT summaries* is what was checked against held-out participants.
CNP_GROUP_DISTRIBUTIONS: dict = {
    "cnp_control": {
        "params": list(GROUP_PARAM_NAMES),
        "n": 124,
        "mean": [1.77510, 0.72171, 0.11052],
        "cov": [[0.098442, 0.114888, -0.018865],
                [0.114888, 0.307026, -0.049668],
                [-0.018865, -0.049668, 0.010042]],
    },
    "cnp_adhd": {
        "params": list(GROUP_PARAM_NAMES),
        "n": 40,
        "mean": [1.78765, 0.80887, 0.10977],
        "cov": [[0.137541, 0.160455, -0.023526],
                [0.160455, 0.318754, -0.047459],
                [-0.023526, -0.047459, 0.010007]],
    },
}


def steady_state_gain(phenotype: Phenotype, task_demand: float = 0.6, steps: int = 60) -> float:
    """Precision x motivation that a phenotype settles to with lapses off.

    This is the factor by which ``RTParams.diff_drift_scale`` is multiplied to
    give the drift, so dividing a fitted drift by it yields the drift scale
    that reproduces the fit through :func:`trial_rt`.
    """
    state = BrainState(phenotype=replace(phenotype, lapse_rate=0.0),
                       _rng=np.random.default_rng(0))
    state.reset()
    for _ in range(steps):
        state.update(dt=1.0, dopamine_decay=0.012, task_demand=task_demand)
    return float(state.precision * (0.70 + 0.30 * state.value_gate))


def fitted_rt_params(
    drift: float, boundary: float, non_decision_s: float, phenotype: Phenotype,
) -> RTParams:
    """``RTParams`` under which ``trial_rt`` reproduces a fitted diffusion model
    for a (stationary) phenotype: no motor noise, fitted bound and
    non-decision time, and a drift scale chosen so the drift equals ``drift``."""
    return RTParams(
        rt_model="diffusion",
        non_decision_ms=non_decision_s * 1000.0,
        motor_noise_ms=0.0,
        diff_boundary=boundary,
        diff_drift_scale=drift / steady_state_gain(phenotype),
    )


def simulate_fitted_group(
    group_key: str,
    n_participants: int = 40,
    n_trials: int = 96,
    seed: int = 0,
    dist: Optional[dict] = None,
) -> dict:
    """Simulate a group whose parameters were fitted to participant data.

    Each simulated participant draws ``(drift, boundary, non-decision time)``
    from the group's fitted between-participant distribution
    (``CNP_GROUP_DISTRIBUTIONS[group_key]``, or ``dist`` if given) and is run
    through the ordinary state machinery and ``trial_rt`` with the diffusion
    rule. Returns the same structure as :func:`simulate_group`, so
    :func:`compare_groups` applies unchanged.

    ``group_key`` is ``"cnp_control"`` or ``"cnp_adhd"``.
    """
    pheno = get_phenotype(group_key)
    if dist is None:
        dist = CNP_GROUP_DISTRIBUTIONS[group_key]
    rng = np.random.default_rng(seed * 10_000 + 4_242)
    theta = sample_group_parameters(dist, n_participants, rng)

    out = {k: [] for k in ("mu", "sigma", "tau", "mean_rt", "sd_rt", "observed_lapse_rate")}
    for p, (v, a, t0) in enumerate(theta):
        session = simulate_session(
            pheno, n_trials=n_trials, seed=seed * 10_000 + p,
            params=fitted_rt_params(v, a, t0, pheno),
            reward_every=0, burn_in=60,
        )
        fit = fit_exgaussian(session["rt"])
        iiv = iiv_metrics(session["rt"])
        out["mu"].append(fit.mu)
        out["sigma"].append(fit.sigma)
        out["tau"].append(fit.tau)
        out["mean_rt"].append(iiv["mean_rt"])
        out["sd_rt"].append(iiv["sd_rt"])
        out["observed_lapse_rate"].append(float(session["lapse"].mean()))
    result = {k: np.array(v) for k, v in out.items()}
    result["phenotype"] = pheno.name
    result["parameters"] = theta
    return result


# --- Effect sizes with uncertainty ------------------------------------------

def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d with the small-sample correction (Hedges & Olkin 1985)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = cohens_d(a, b)
    df = a.size + b.size - 2
    return float(d * (1.0 - 3.0 / (4.0 * df - 1.0))) if df > 1 else float("nan")


def bootstrap_ci(
    stat, a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0,
    level: float = 0.95,
) -> tuple:
    """Percentile bootstrap interval for a two-sample statistic ``stat(a, b)``,
    resampling participants with replacement within each group."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = stat(a[rng.integers(0, a.size, a.size)], b[rng.integers(0, b.size, b.size)])
    lo, hi = np.nanpercentile(vals, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi)
