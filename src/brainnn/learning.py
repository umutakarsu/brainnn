"""Learning and choice: a reinforcement learner derived from the neuromodulator state.

Why this module exists
----------------------
Until now the attention model only produced reaction times. Several conditions
it could be asked about (Parkinson's disease, anxiety) have their best
behavioural signatures in *learning and choice*, not in response speed. This
module adds that layer, under one constraint: the learner has no free
parameters of its own. Every learning rate, the choice temperature and the
volatility adjustment are computed from a :class:`Phenotype`, so a condition
is still "a parameter set on shared machinery".

State -> parameter mappings
---------------------------
Each row says where the direction comes from. Magnitudes are hand-set
constants in :class:`LearningMapping`; none were fitted to data.

1. **Learning from positive prediction errors (Go)** scales with D1 receptor
   occupancy at the peak of a phasic dopamine burst,
   ``occ1(tonic + burst_unit * phasic_gain)``. The burst is produced by the
   existing ``BrainState.receive_stimulus``. Direction grounded: bursts
   potentiate the direct "Go" pathway through low-affinity D1 receptors
   (Frank, Seeberger & O'Reilly 2004; Frank 2005). The saturating occupancy
   function is a modelling choice.

2. **Learning from negative prediction errors (NoGo)** scales with how far D2
   receptors are *released* at the trough of a dopamine dip,
   ``1 - occ2(trough)``. A dip removes a fraction of the firing-dependent
   dopamine, so the trough is lower when tone is lower, and cannot fall below
   any firing-independent stimulation (``da_floor``, which dopamine agonists
   raise). Direction grounded: dips disinhibit the indirect "NoGo" pathway
   through high-affinity D2 receptors, and medication "fills in" the dips
   (Frank et al. 2004, main text). Functional form is a modelling choice.

3. **Inverse temperature** is ``beta_scale * precision``, with precision the
   existing ACh/NE quantity of :class:`BrainState`. Modelling choice; loosely
   motivated by adaptive-gain accounts in which noradrenergic gain trades
   exploitation against exploration (Aston-Jones & Cohen 2005).

4. **Random-choice rate** is the phenotype's ``lapse_rate``. Modelling choice.

5. **Adaptive learning rate.** Expected uncertainty is a slow running mean of
   the absolute prediction error (the cholinergic quantity in Yu & Dayan
   2005). Unexpected uncertainty is evidence that the errors have become
   *systematic*: a fast running mean of the signed error whose size exceeds a
   fraction of the expected uncertainty. It drives phasic norepinephrine,
   which decays with the phenotype's ``ne_phasic_decay`` exactly as in
   :class:`BrainState`, and the learning rate is multiplied by
   ``1 + ne_lr_gain * phasic_NE``. Direction grounded: learning rates rise in
   volatile environments (Behrens et al. 2007) and pupil-linked arousal
   tracks volatility (Browning et al. 2015). The rule is a modelling choice,
   a change detector rather than a Bayesian volatility estimate.

   This is the second version of the rule. The first used the size of single
   errors in excess of expected uncertainty. It did not separate a volatile
   80/20 schedule from a stable 75/25 one (mean learning rate 0.216 against
   0.217), because unsigned errors are about as large in both, which is the
   reason the published task uses those probabilities. It was replaced
   because it failed at what this layer is specified to do, before and
   independently of any comparison with the anxiety data.

6. **Phasic NE responsiveness** is ``ne_phasic_gain`` times the same
   inverted-U in tonic NE that already enters ``BrainState.precision``.
   Direction grounded in adaptive gain theory (phasic locus-coeruleus
   responses are largest at intermediate tonic activity; Aston-Jones & Cohen
   2005). Reusing the precision inverted-U for it is a modelling choice.

Two architectures
-----------------
``model="opal"`` is an opponent actor in the style of Collins & Frank (2014,
Psychol Rev): a critic supplies the prediction error and separate Go and NoGo
weights learn from it with Hebbian updates, at rates set by mappings 1 and 2.
``model="q"`` is a single value per option with different learning rates for
positive and negative errors (as in Frank et al. 2007, PNAS). They are both
here because they disagree about what a learning-rate asymmetry does to test
choices, which matters for how much of the Parkinson's result is built in
(see :mod:`brainnn.parkinsons`). The OpAL equations were written from memory
of the paper, not re-checked against it.

Honest scope
------------
The receptor "affinities" are dimensionless constants on the model's [0, 1]
dopamine scale, not measured dissociation constants. Parameters are derived
once from the phenotype's baseline state; fatigue and within-session drift of
tone are not carried into the learner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np

from brainnn.core.phenotypes import Medication, Phenotype, NEUROTYPICAL
from brainnn.core.state import BrainState


# ---------------------------------------------------------------------------
# Profiles: a phenotype plus the one thing Phenotype cannot express
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LearnerProfile:
    """A phenotype plus firing-independent dopaminergic stimulation.

    ``da_floor`` is the part of dopaminergic tone that does not follow
    dopamine-cell firing (an agonist bound to the receptor, or dopamine
    synthesised from L-DOPA and released non-phasically). It is the level a
    dip cannot go below. Zero for everyone not on such medication.
    """

    phenotype: Phenotype = NEUROTYPICAL
    da_floor: float = 0.0

    @property
    def name(self) -> str:
        return self.phenotype.name


@dataclass(frozen=True)
class DopamineMedication(Medication):
    """A :class:`Medication` that can also blunt dopamine dips."""

    d_da_floor: float = 0.0


def apply_medication(profile: LearnerProfile, med: Medication) -> LearnerProfile:
    """Apply a medication to a profile. Plain ``Medication`` objects work too."""
    pheno = profile.phenotype.with_medication(med)
    floor = profile.da_floor + getattr(med, "d_da_floor", 0.0)
    return LearnerProfile(pheno, da_floor=float(np.clip(floor, 0.0, pheno.tonic_dopamine)))


# ---------------------------------------------------------------------------
# State -> learner parameters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LearningMapping:
    """Constants of the state -> parameter mappings. Hand-set, not fitted."""

    burst_unit: float = 0.35      # reward signal for a unit positive error
    dip_fraction: float = 0.80    # share of firing-dependent DA removed by a dip
    k_d1: float = 0.60            # half-occupancy of D1 (low affinity)
    k_d2: float = 0.10            # half-occupancy of D2 (high affinity)
    alpha_scale: float = 0.30     # drive -> learning rate
    # Pass 1 used beta_scale = 5.0, with which the control group reached the
    # selection-task criterion in about 100 trials and was almost never
    # excluded at test. It was lowered once, judged only on the *control*
    # group's training trials and exclusion rate against the seniors of Frank
    # et al. (2004). (An intermediate attempt that also cut alpha_scale to
    # 0.03 was dropped before any patient result was looked at, because a
    # learner that slow cannot follow the volatility task at all.)
    beta_scale: float = 1.5       # precision -> inverse temperature
    ne_lr_gain: float = 3.0       # phasic NE -> learning-rate multiplier
    expected_uncertainty_rate: float = 0.10
    signed_error_rate: float = 0.30   # fast running mean of the signed error
    surprise_threshold: float = 0.50  # in units of expected uncertainty
    alpha_max: float = 0.95
    # Optional dopaminergic weighting of Go against NoGo *at choice* (OpAL's
    # rho). Off by default, so that medication acts through learning only.
    choice_da_gain: float = 0.0
    choice_da_reference: float = NEUROTYPICAL.tonic_dopamine


@dataclass(frozen=True)
class LearnerParams:
    """Everything the learner needs. Produced by :func:`derive_learner`."""

    alpha_gain: float        # positive prediction errors / Go weights
    alpha_loss: float        # negative prediction errors / NoGo weights
    alpha_critic: float
    beta: float
    lapse: float
    ne_gain: float           # unexpected uncertainty -> phasic NE
    ne_decay: float
    ne_lr_gain: float
    expected_uncertainty_rate: float
    alpha_max: float
    signed_error_rate: float = 0.30
    surprise_threshold: float = 0.50
    rho: float = 0.0         # Go/NoGo weighting at choice, in [-1, 1]


def d1_occupancy(da: float, m: LearningMapping = LearningMapping()) -> float:
    return da / (da + m.k_d1)


def d2_occupancy(da: float, m: LearningMapping = LearningMapping()) -> float:
    return da / (da + m.k_d2)


def burst_peak(profile: LearnerProfile, m: LearningMapping = LearningMapping()) -> float:
    """Dopamine at the peak of a burst to a unit positive prediction error."""
    state = BrainState(phenotype=profile.phenotype)
    state.reset()
    state.receive_stimulus(m.burst_unit, surprise=0.0)
    return float(state.dopamine)


def dip_trough(profile: LearnerProfile, m: LearningMapping = LearningMapping()) -> float:
    """Dopamine at the trough of a dip to a unit negative prediction error."""
    tonic = profile.phenotype.tonic_dopamine
    floor = min(profile.da_floor, tonic)
    return float(floor + (tonic - floor) * (1.0 - m.dip_fraction))


def ne_responsiveness(phenotype: Phenotype) -> float:
    """Phasic NE gain after the inverted-U in tonic NE (mapping 6)."""
    stability = max(0.0, 1.0 - abs(phenotype.ne_tonic - 0.5) * 2.0)
    return float(phenotype.ne_phasic_gain * stability)


def derive_learner(
    profile: LearnerProfile | Phenotype,
    mapping: LearningMapping = LearningMapping(),
) -> LearnerParams:
    """Compute the learner's parameters from the neuromodulator state."""
    if isinstance(profile, Phenotype):
        profile = LearnerProfile(profile)
    p = profile.phenotype

    baseline = BrainState(phenotype=p)
    baseline.reset()
    precision = baseline.precision

    go = d1_occupancy(burst_peak(profile, mapping), mapping)
    nogo = 1.0 - d2_occupancy(dip_trough(profile, mapping), mapping)
    rho = math.tanh(mapping.choice_da_gain * (p.tonic_dopamine - mapping.choice_da_reference))

    return LearnerParams(
        alpha_gain=mapping.alpha_scale * go,
        alpha_loss=mapping.alpha_scale * nogo,
        alpha_critic=mapping.alpha_scale * 0.5 * (go + nogo),
        beta=mapping.beta_scale * precision,
        lapse=float(np.clip(p.lapse_rate, 0.0, 1.0)),
        ne_gain=ne_responsiveness(p),
        ne_decay=p.ne_phasic_decay,
        ne_lr_gain=mapping.ne_lr_gain,
        expected_uncertainty_rate=mapping.expected_uncertainty_rate,
        alpha_max=mapping.alpha_max,
        signed_error_rate=mapping.signed_error_rate,
        surprise_threshold=mapping.surprise_threshold,
        rho=rho,
    )


# ---------------------------------------------------------------------------
# The learner
# ---------------------------------------------------------------------------

class Learner:
    """Reinforcement learner with sign-specific rates and an NE-driven gain.

    Rewards are expected in [0, 1]. ``model`` selects the architecture:

    ``"q"``     one value per option; ``alpha_gain`` applies to positive
                prediction errors and ``alpha_loss`` to negative ones.
    ``"opal"``  critic plus Go and NoGo actor weights (both start at 1):
                ``G += alpha_gain * G * delta``, ``N -= alpha_loss * N * delta``;
                choice uses ``(1 + rho) * G - (1 - rho) * N``.
    """

    def __init__(self, params: LearnerParams, n_options: int, model: str = "opal",
                 initial_value: float = 0.5) -> None:
        if model not in ("q", "opal"):
            raise ValueError(f"unknown model {model!r}")
        self.params = params
        self.model = model
        self.value = np.full(n_options, float(initial_value))   # Q, or the critic
        self.go = np.ones(n_options)
        self.nogo = np.ones(n_options)
        self.expected_uncertainty = 0.5   # agnostic prior on |error| for 0/1 outcomes
        self.signed_error = 0.0
        self.ne_phasic = 0.0

    # -- choice ------------------------------------------------------------

    def preference(self) -> np.ndarray:
        """The quantity the softmax acts on, one entry per option."""
        if self.model == "q":
            return self.value.copy()
        rho = self.params.rho
        return (1.0 + rho) * self.go - (1.0 - rho) * self.nogo

    def choice_probabilities(self, options: Sequence[int]) -> np.ndarray:
        pref = self.preference()[list(options)] * self.params.beta
        pref = pref - pref.max()
        soft = np.exp(pref)
        soft /= soft.sum()
        lapse = self.params.lapse
        return (1.0 - lapse) * soft + lapse / len(soft)

    def choose(self, options: Sequence[int], rng: np.random.Generator) -> int:
        probs = self.choice_probabilities(options)
        return int(options[int(rng.choice(len(probs), p=probs))])

    # -- learning ----------------------------------------------------------

    def update(self, option: int, reward: float) -> dict:
        """Learn from one outcome. Returns the error and the rate actually used."""
        p = self.params
        delta = float(reward) - self.value[option]

        # Unexpected uncertainty: errors that have become systematic, beyond
        # what the expected noise level explains -> phasic NE.
        self.signed_error += p.signed_error_rate * (delta - self.signed_error)
        surprise = max(0.0, abs(self.signed_error) - p.surprise_threshold * self.expected_uncertainty)
        self.ne_phasic = min(1.0, self.ne_phasic * math.exp(-p.ne_decay) + p.ne_gain * surprise)
        self.expected_uncertainty += p.expected_uncertainty_rate * (
            abs(delta) - self.expected_uncertainty
        )
        gain = 1.0 + p.ne_lr_gain * self.ne_phasic

        if self.model == "q":
            alpha = min(p.alpha_max, (p.alpha_gain if delta >= 0 else p.alpha_loss) * gain)
            self.value[option] += alpha * delta
        else:
            alpha = min(p.alpha_max, p.alpha_critic * gain)
            a_go = min(p.alpha_max, p.alpha_gain * gain)
            a_nogo = min(p.alpha_max, p.alpha_loss * gain)
            self.value[option] += alpha * delta
            self.go[option] = max(0.0, self.go[option] + a_go * self.go[option] * delta)
            self.nogo[option] = max(0.0, self.nogo[option] - a_nogo * self.nogo[option] * delta)
        return {"delta": delta, "alpha": alpha, "surprise": surprise, "ne_phasic": self.ne_phasic}


# ---------------------------------------------------------------------------
# Generic task simulators
# ---------------------------------------------------------------------------

def simulate_bandit(
    params: LearnerParams,
    reward_probs: np.ndarray,
    rng: np.random.Generator,
    model: str = "q",
) -> dict:
    """Multi-armed Bernoulli bandit.

    Args:
        reward_probs: shape (n_trials, n_options). Rows may differ, which is
            how reversals and volatility are expressed.
    """
    reward_probs = np.atleast_2d(np.asarray(reward_probs, dtype=float))
    n_trials, n_options = reward_probs.shape
    learner = Learner(params, n_options, model=model)
    options = list(range(n_options))
    choice = np.empty(n_trials, dtype=int)
    reward = np.empty(n_trials)
    alpha = np.empty(n_trials)
    for t in range(n_trials):
        c = learner.choose(options, rng)
        r = float(rng.random() < reward_probs[t, c])
        alpha[t] = learner.update(c, r)["alpha"]
        choice[t], reward[t] = c, r
    return {
        "choice": choice, "reward": reward, "alpha": alpha,
        "correct": choice == reward_probs.argmax(axis=1),
        "learner": learner,
    }


def reversal_schedule(n_trials: int, p_high: float, reversal_every: Optional[int] = None) -> np.ndarray:
    """Two-option reward probabilities, swapping every ``reversal_every`` trials."""
    probs = np.empty((n_trials, 2))
    for t in range(n_trials):
        flipped = reversal_every is not None and (t // reversal_every) % 2 == 1
        probs[t] = (1.0 - p_high, p_high) if flipped else (p_high, 1.0 - p_high)
    return probs


#: Probabilistic selection task of Frank, Seeberger & O'Reilly (2004):
#: probability that choosing each stimulus is followed by "correct" feedback.
PST_PROBS = {"A": 0.80, "B": 0.20, "C": 0.70, "D": 0.30, "E": 0.60, "F": 0.40}
PST_PAIRS = (("A", "B"), ("C", "D"), ("E", "F"))
PST_CRITERIA = (0.65, 0.60, 0.50)


def simulate_selection_task(
    params: LearnerParams,
    rng: np.random.Generator,
    model: str = "opal",
    probs: dict = PST_PROBS,
    pairs: Sequence[tuple[str, str]] = PST_PAIRS,
    criteria: Optional[Sequence[float]] = PST_CRITERIA,
    block_trials: int = 60,
    max_blocks: int = 6,
    test_reps: int = 6,
    test_params: Optional[LearnerParams] = None,
) -> dict:
    """Probabilistic selection: train on fixed pairs with feedback, test on all
    pairings without feedback.

    Training runs in blocks until every pair meets its criterion (share of
    choices of the better stimulus within the block) or ``max_blocks`` is
    reached; pass ``criteria=None`` to train for exactly ``max_blocks``.
    ``test_params`` lets the test phase be run in a different state from
    training (e.g. medication withdrawn after learning).

    Returns training trials used, per-pair training accuracy, the trial-level
    training record, and test accuracies. "Choose best" is accuracy on novel
    pairs containing the best stimulus (``pairs[0][0]``); "avoid worst" on
    novel pairs containing the worst (``pairs[0][1]``).
    """
    names = sorted(probs)
    index = {s: i for i, s in enumerate(names)}
    learner = Learner(params, len(names), model=model)
    per_pair = block_trials // len(pairs)

    rec_pair, rec_choice, rec_reward = [], [], []
    reached = criteria is None
    blocks = 0
    while blocks < max_blocks:
        order = np.repeat(np.arange(len(pairs)), per_pair)
        rng.shuffle(order)
        better = np.zeros(len(pairs))
        for k in order:
            a, b = pairs[k]
            c = learner.choose([index[a], index[b]], rng)
            r = float(rng.random() < probs[names[c]])
            learner.update(c, r)
            better[k] += c == index[a]
            rec_pair.append(int(k)); rec_choice.append(c); rec_reward.append(r)
        blocks += 1
        if criteria is not None and np.all(better / per_pair >= np.asarray(criteria)):
            reached = True
            break

    rec_pair, rec_choice, rec_reward = map(np.asarray, (rec_pair, rec_choice, rec_reward))
    train_acc = {
        "".join(pairs[k]): float(np.mean(rec_choice[rec_pair == k] == index[pairs[k][0]]))
        for k in range(len(pairs))
    }

    if test_params is not None:
        learner.params = test_params
    best, worst = pairs[0]
    test = {}
    for i, s in enumerate(names):
        for t in names[i + 1:]:
            hi, lo = (s, t) if probs[s] >= probs[t] else (t, s)
            picks = [learner.choose([index[hi], index[lo]], rng) == index[hi] for _ in range(test_reps)]
            test[hi + lo] = float(np.mean(picks))
    trained = {"".join(p) for p in pairs}
    choose = [v for k, v in test.items() if best in k and k not in trained]
    avoid = [v for k, v in test.items() if worst in k and k not in trained]

    return {
        "n_training_trials": int(rec_pair.size),
        "reached_criterion": bool(reached),
        "train_accuracy": train_acc,
        "train_pair": rec_pair, "train_choice": rec_choice, "train_reward": rec_reward,
        "test_accuracy": test,
        "choose_best": float(np.mean(choose)),
        "avoid_worst": float(np.mean(avoid)),
        "test_trained_top_pair": test["".join(pairs[0])],
        "learner": learner,
    }


def volatility_schedule(
    n_block: int = 90, p_stable: float = 0.75, p_volatile: float = 0.80,
    switch_every: int = 20, volatile_first: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Outcome probability for option A, and a volatile-block mask.

    Design of Browning et al. (2015): one stable block and one volatile block
    in which the more likely option switches every ``switch_every`` trials.
    """
    stable = np.full(n_block, p_stable)
    flips = (np.arange(n_block) // switch_every) % 2 == 1
    volatile = np.where(flips, 1.0 - p_volatile, p_volatile)
    blocks = (volatile, stable) if volatile_first else (stable, volatile)
    mask = np.concatenate([np.full(n_block, volatile_first), np.full(n_block, not volatile_first)])
    return np.concatenate(blocks), mask


#: Subjective value of a maximal outcome in the volatility task. Hand-set.
VOLATILITY_STAKES = 5.0


def simulate_volatility_task(
    params: LearnerParams,
    rng: np.random.Generator,
    volatile_first: bool = False,
    n_block: int = 90,
    stakes: float = VOLATILITY_STAKES,
) -> dict:
    """Two-option task in which exactly one option yields the outcome per trial.

    Because one of the two options always produces the outcome, a single
    probability is tracked and updated on every trial whatever was chosen.
    Each option also shows a magnitude (uniform on 1-99, drawn independently),
    and choice weighs probability by magnitude. Outcomes are aversive, as in
    Browning et al.: the learner picks the option with the lower expected loss.

    ``stakes`` is the subjective size of a full-magnitude outcome relative to
    the "correct"/"incorrect" feedback of the selection task, on which the
    inverse temperature is calibrated. It is a free constant of this task,
    hand-set; the validation script reports how the result depends on it.
    """
    p_true, volatile = volatility_schedule(n_block=n_block, volatile_first=volatile_first)
    n = p_true.size
    learner = Learner(params, 1, model="q")
    outcome = (rng.random(n) < p_true).astype(float)      # 1 = option A carries the outcome
    mag = rng.integers(1, 100, size=(n, 2)) / 100.0
    choice = np.empty(n, dtype=int)
    alpha = np.empty(n)
    belief = np.empty(n)
    for t in range(n):
        p = learner.value[0]
        belief[t] = p
        loss = np.array([p * mag[t, 0], (1.0 - p) * mag[t, 1]])
        p_a = 1.0 / (1.0 + math.exp(-params.beta * stakes * (loss[1] - loss[0])))
        p_a = (1.0 - params.lapse) * p_a + params.lapse / 2.0
        choice[t] = 0 if rng.random() < p_a else 1
        alpha[t] = learner.update(0, outcome[t])["alpha"]
    return {
        "outcome": outcome, "magnitude": mag, "choice": choice, "alpha": alpha,
        "belief": belief, "volatile": volatile, "p_true": p_true,
    }


# ---------------------------------------------------------------------------
# Summary measures that need no model fitting
# ---------------------------------------------------------------------------

def stay_switch_by_feedback(pair: np.ndarray, choice: np.ndarray, reward: np.ndarray,
                            first_n: Optional[int] = None) -> dict:
    """Trial-to-trial feedback sensitivity within each stimulus pair.

    For consecutive presentations of the same pair: win-stay and lose-shift
    rates, plus the two conditional probabilities reported by Frank et al.
    (2004, supplement 2.3.4) — P(previous feedback positive | stayed) and
    P(previous feedback negative | switched).
    """
    pair, choice, reward = (np.asarray(x)[:first_n] for x in (pair, choice, reward))
    stay, prev_win = [], []
    for k in np.unique(pair):
        idx = np.flatnonzero(pair == k)
        stay.extend(choice[idx[1:]] == choice[idx[:-1]])
        prev_win.extend(reward[idx[:-1]] > 0.5)
    stay, prev_win = np.asarray(stay, bool), np.asarray(prev_win, bool)

    def rate(mask: np.ndarray, given: np.ndarray) -> float:
        return float(mask[given].mean()) if given.any() else float("nan")

    return {
        "win_stay": rate(stay, prev_win),
        "lose_shift": rate(~stay, ~prev_win),
        "p_prev_positive_given_stay": rate(prev_win, stay),
        "p_prev_negative_given_switch": rate(~prev_win, ~stay),
    }


def last_outcome_following(choice: np.ndarray, outcome: np.ndarray) -> float:
    """Share of trials on which the choice avoids the option that carried the
    last (aversive) outcome. Rises with the learning rate."""
    choice, outcome = np.asarray(choice), np.asarray(outcome)
    last_bad = np.where(outcome[:-1] > 0.5, 0, 1)
    return float(np.mean(choice[1:] != last_bad))


def fit_delta_rule(outcome: np.ndarray, magnitude: np.ndarray, choice: np.ndarray,
                   alphas: Optional[np.ndarray] = None,
                   betas: Optional[np.ndarray] = None) -> dict:
    """Maximum-likelihood fixed learning rate for one block of the volatility task.

    This is the descriptive model the anxiety literature reports (a single
    Rescorla-Wagner rate per block), fitted by grid search. It is *not* the
    generating model, which has a time-varying rate.
    """
    if alphas is None:
        alphas = np.logspace(-2, 0, 40)
    if betas is None:
        betas = np.logspace(-0.5, 2.0, 30)
    outcome, choice = np.asarray(outcome, float), np.asarray(choice)
    p = np.full(alphas.size, 0.5)
    diff = np.empty((outcome.size, alphas.size))
    for t in range(outcome.size):
        diff[t] = (1.0 - p) * magnitude[t, 1] - p * magnitude[t, 0]
        p = p + alphas * (outcome[t] - p)
    sign = np.where(choice == 0, 1.0, -1.0)[:, None, None]
    logit = sign * diff[:, :, None] * betas[None, None, :]
    loglik = -np.logaddexp(0.0, -logit).sum(axis=0)
    i, j = np.unravel_index(int(loglik.argmax()), loglik.shape)
    return {"alpha": float(alphas[i]), "beta": float(betas[j]), "loglik": float(loglik[i, j])}


# ---------------------------------------------------------------------------
# Small statistics helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(fn, *samples: np.ndarray, n_boot: int = 2000, seed: int = 0,
                 paired: bool = False, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for ``fn(*samples)``.

    Independent samples are resampled separately; with ``paired=True`` the
    same indices are used for all of them.
    """
    rng = np.random.default_rng(seed)
    samples = [np.asarray(s) for s in samples]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        if paired:
            idx = rng.integers(0, samples[0].shape[0], samples[0].shape[0])
            draw = [s[idx] for s in samples]
        else:
            draw = [s[rng.integers(0, s.shape[0], s.shape[0])] for s in samples]
        stats[b] = fn(*draw)
    if np.all(np.isnan(stats)):   # statistic undefined, e.g. zero variance
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(stats, [50 * (1 - level), 100 - 50 * (1 - level)])
    return float(lo), float(hi)


def jitter_profile(profile: LearnerProfile, rng: np.random.Generator, scale: float = 1.0) -> LearnerProfile:
    """One individual drawn around a profile (see ``behavior.jitter_phenotype``)."""
    from brainnn.behavior import jitter_phenotype

    return replace(profile, phenotype=jitter_phenotype(profile.phenotype, rng, scale))
