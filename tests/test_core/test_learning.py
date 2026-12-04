"""Tests for the learning layer and the two conditions built on it."""

from dataclasses import replace

import numpy as np
import pytest

from brainnn import anxiety as A
from brainnn import learning as L
from brainnn import parkinsons as P
from brainnn.core.phenotypes import NEUROTYPICAL, get_phenotype
from brainnn.core.state import BrainState


# ---------------------------------------------------------------------------
# State -> parameter mappings
# ---------------------------------------------------------------------------

def test_burst_peak_is_the_brainstate_burst():
    m = L.LearningMapping()
    state = BrainState(phenotype=NEUROTYPICAL)
    state.reset()
    state.receive_stimulus(m.burst_unit, surprise=0.0)
    assert L.burst_peak(L.LearnerProfile(NEUROTYPICAL)) == pytest.approx(state.dopamine)
    assert L.burst_peak(L.LearnerProfile(NEUROTYPICAL)) == pytest.approx(
        NEUROTYPICAL.tonic_dopamine + m.burst_unit * NEUROTYPICAL.phasic_gain)


def test_dips_are_bounded_by_tone_and_by_the_medication_floor():
    off = L.LearnerProfile(P.PARKINSONS)
    on = L.apply_medication(off, P.LEVODOPA)
    assert 0.0 < L.dip_trough(off) < P.PARKINSONS.tonic_dopamine
    assert L.dip_trough(on) >= on.da_floor > 0.0
    assert L.dip_trough(on) > L.dip_trough(L.LearnerProfile(NEUROTYPICAL)) > L.dip_trough(off)


def test_plain_medications_still_apply_to_a_profile():
    from brainnn.core.phenotypes import METHYLPHENIDATE

    prof = L.apply_medication(L.LearnerProfile(get_phenotype("adhd_combined")), METHYLPHENIDATE)
    assert prof.da_floor == 0.0
    assert prof.phenotype.tonic_dopamine > get_phenotype("adhd_combined").tonic_dopamine


def test_dopamine_state_sets_the_learning_rate_asymmetry():
    ctl, off, on = (L.derive_learner(P.group_profile(g)) for g in P.GROUPS)
    assert off.alpha_loss > ctl.alpha_loss > on.alpha_loss
    assert off.alpha_gain < ctl.alpha_gain
    assert on.alpha_gain > off.alpha_gain
    # controls are close to symmetric; patients are not
    assert abs(np.log(ctl.alpha_gain / ctl.alpha_loss)) < 0.15
    assert off.alpha_gain / off.alpha_loss < 0.8 and on.alpha_gain / on.alpha_loss > 1.5


def test_precision_sets_inverse_temperature_and_lapses_set_random_choice():
    sharp = L.derive_learner(replace(NEUROTYPICAL, acetylcholine_baseline=0.8))
    dull = L.derive_learner(replace(NEUROTYPICAL, acetylcholine_baseline=0.4))
    assert sharp.beta > dull.beta
    assert L.derive_learner(NEUROTYPICAL).lapse == NEUROTYPICAL.lapse_rate


def test_phasic_ne_responsiveness_is_an_inverted_u_in_tonic_ne():
    r = [L.ne_responsiveness(replace(NEUROTYPICAL, ne_tonic=x)) for x in (0.2, 0.5, 0.8)]
    assert r[1] > r[0] and r[1] > r[2]
    assert r[1] == pytest.approx(NEUROTYPICAL.ne_phasic_gain)


# ---------------------------------------------------------------------------
# The learner
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model", ["q", "opal"])
def test_learner_converges_on_a_simple_bandit(model):
    params = replace(L.derive_learner(NEUROTYPICAL), beta=6.0, lapse=0.0)
    late = []
    for seed in range(20):
        res = L.simulate_bandit(params, L.reversal_schedule(300, 0.8), np.random.default_rng(seed), model=model)
        late.append(res["correct"][-100:].mean())
    assert np.mean(late) > 0.85


def test_single_value_learner_tracks_the_reward_probability():
    params = replace(L.derive_learner(NEUROTYPICAL), ne_lr_gain=0.0)
    learner = L.Learner(params, 1, model="q")
    rng = np.random.default_rng(0)
    trace = []
    for _ in range(2000):
        learner.update(0, float(rng.random() < 0.7))
        trace.append(learner.value[0])
    # alpha_gain and alpha_loss differ slightly, so the fixed point is p*ag / (p*ag + (1-p)*al)
    expected = 0.7 * params.alpha_gain / (0.7 * params.alpha_gain + 0.3 * params.alpha_loss)
    assert np.mean(trace[500:]) == pytest.approx(expected, abs=0.02)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        L.Learner(L.derive_learner(NEUROTYPICAL), 2, model="nope")


def _selection_bias(params, model, n=150, seed=0):
    bias = []
    for i in range(n):
        res = L.simulate_selection_task(params, np.random.default_rng([seed, i]), model=model,
                                        criteria=None, max_blocks=4)
        bias.append(res["choose_best"] - res["avoid_worst"])
    return float(np.mean(bias))


def test_learning_rate_asymmetry_gives_choose_avoid_bias_in_the_opponent_actor():
    """Go-dominant learning favours choosing the best; NoGo-dominant, avoiding the worst."""
    base = replace(L.derive_learner(NEUROTYPICAL), beta=3.0, lapse=0.0)
    go = replace(base, alpha_gain=0.30, alpha_loss=0.05)
    nogo = replace(base, alpha_gain=0.05, alpha_loss=0.30)
    assert _selection_bias(go, "opal") > 0.05
    assert _selection_bias(nogo, "opal") < -0.05


def test_the_same_asymmetry_has_the_opposite_effect_in_a_single_value_learner():
    """With one value per option a gain-biased learner compresses the top of
    the scale, so it discriminates the worst option better, not the best."""
    base = replace(L.derive_learner(NEUROTYPICAL), beta=3.0, lapse=0.0)
    gain = replace(base, alpha_gain=0.30, alpha_loss=0.05)
    loss = replace(base, alpha_gain=0.05, alpha_loss=0.30)
    assert _selection_bias(gain, "q") < _selection_bias(loss, "q")


def test_choice_time_dopamine_weighting_shifts_preference_towards_go():
    params = L.derive_learner(NEUROTYPICAL)
    learner = L.Learner(replace(params, rho=0.5), 2, model="opal")
    learner.go[:] = (2.0, 1.0)
    learner.nogo[:] = (1.0, 2.0)
    neutral = L.Learner(params, 2, model="opal")
    neutral.go[:], neutral.nogo[:] = learner.go, learner.nogo
    assert learner.preference()[0] > neutral.preference()[0]


def test_selection_task_bookkeeping():
    res = L.simulate_selection_task(L.derive_learner(NEUROTYPICAL), np.random.default_rng(0))
    assert res["n_training_trials"] % 60 == 0 and 60 <= res["n_training_trials"] <= 360
    assert len(res["test_accuracy"]) == 15
    assert set(res["train_accuracy"]) == {"AB", "CD", "EF"}
    assert 0.0 <= res["choose_best"] <= 1.0 and 0.0 <= res["avoid_worst"] <= 1.0


def test_stay_switch_by_feedback():
    pair = np.zeros(5, dtype=int)
    choice = np.array([0, 0, 1, 1, 0])
    reward = np.array([1, 0, 1, 0, 1])
    m = L.stay_switch_by_feedback(pair, choice, reward)
    assert m["win_stay"] == pytest.approx(1.0)       # after wins on trials 0, 2: stayed both times
    assert m["lose_shift"] == pytest.approx(1.0)     # after losses on trials 1, 3: switched both times
    assert m["p_prev_negative_given_switch"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Adaptive learning rate
# ---------------------------------------------------------------------------

def _block_rates(params, n=120):
    stable, volatile = [], []
    for seed in range(n):
        task = L.simulate_volatility_task(params, np.random.default_rng(seed), volatile_first=bool(seed % 2))
        stable.append(task["alpha"][~task["volatile"]].mean())
        volatile.append(task["alpha"][task["volatile"]].mean())
    return float(np.mean(stable)), float(np.mean(volatile))


def test_adaptive_learning_rate_rises_under_volatility():
    stable, volatile = _block_rates(L.derive_learner(NEUROTYPICAL))
    assert volatile > stable * 1.03


def test_without_ne_coupling_the_learning_rate_does_not_adapt():
    stable, volatile = _block_rates(replace(L.derive_learner(NEUROTYPICAL), ne_gain=0.0), n=20)
    assert volatile == pytest.approx(stable, rel=0.02)


def test_volatility_schedule():
    p, vol = L.volatility_schedule()
    assert p.size == 180 and vol.sum() == 90
    assert np.all(p[~vol] == 0.75)
    assert set(np.round(p[vol], 2)) == {0.2, 0.8}
    assert np.count_nonzero(np.diff(p[vol])) == 4      # a switch every 20 trials in 90


def test_fit_delta_rule_recovers_a_fixed_learning_rate():
    rng = np.random.default_rng(0)
    fits = []
    for _ in range(30):
        n = 400
        p_true = L.reversal_schedule(n, 0.8, reversal_every=40)[:, 0]
        outcome = (rng.random(n) < p_true).astype(float)
        mag = rng.integers(1, 100, size=(n, 2)) / 100.0
        p, choice = 0.5, np.empty(n, dtype=int)
        for t in range(n):
            pa = 1 / (1 + np.exp(-8.0 * ((1 - p) * mag[t, 1] - p * mag[t, 0])))
            choice[t] = 0 if rng.random() < pa else 1
            p += 0.3 * (outcome[t] - p)
        fits.append(L.fit_delta_rule(outcome, mag, choice)["alpha"])
    assert np.median(fits) == pytest.approx(0.3, abs=0.08)


# ---------------------------------------------------------------------------
# Parkinson's disease
# ---------------------------------------------------------------------------

def test_medication_is_applied_on_top_of_the_individual():
    off = P.individual_profile("pd_off", np.random.default_rng(3))
    on = P.individual_profile("pd_on", np.random.default_rng(3))
    assert on.phenotype.tonic_dopamine == pytest.approx(
        min(1.0, off.phenotype.tonic_dopamine + P.LEVODOPA.d_tonic_dopamine))
    assert on.da_floor > off.da_floor == 0.0
    with pytest.raises(KeyError):
        P.individual_profile("nope", None)


@pytest.fixture(scope="module")
def pd_study():
    return P.simulate_study(n_participants=250, seed=0)


def test_parkinsons_group_check_runs(pd_study):
    summary = P.summarise(pd_study, n_boot=200)
    check = P.check_against_literature(summary)
    assert set(summary["groups"]) == set(P.GROUPS)
    assert isinstance(check["interaction_ok"], bool)
    assert check["literature_interaction_d_approx"] == pytest.approx(0.98, abs=0.01)


def test_training_does_not_separate_the_groups(pd_study):
    """Non-trivial: learning rates differ by group, training accuracy barely does."""
    acc = [pd_study[g]["train_accuracy"].mean() for g in P.GROUPS]
    assert max(acc) - min(acc) < 0.05


def test_study_sized_power_is_a_fraction(pd_study):
    power = P.study_sized_power(pd_study, n_studies=200)
    assert 0.0 <= power["fraction_significant"] <= 1.0


# ---------------------------------------------------------------------------
# Anxiety
# ---------------------------------------------------------------------------

def test_anxiety_moves_only_tonic_ne():
    assert A.anxious(NEUROTYPICAL, 0.0) is NEUROTYPICAL
    hi = A.anxious(NEUROTYPICAL, 1.0)
    assert hi.ne_tonic > NEUROTYPICAL.ne_tonic
    assert replace(hi, ne_tonic=NEUROTYPICAL.ne_tonic, name=NEUROTYPICAL.name) == NEUROTYPICAL


def test_anxiety_blunts_the_ne_response_to_surprise():
    lo, hi = (L.derive_learner(A.anxious(NEUROTYPICAL, a)) for a in (0.0, 1.0))
    assert hi.ne_gain < lo.ne_gain


def test_anxiety_reduces_the_volatility_adjustment_actually_used():
    """Checked on the learning rate the model used, without individual noise."""
    lo = _block_rates(L.derive_learner(A.anxious(NEUROTYPICAL, 0.0)))
    hi = _block_rates(L.derive_learner(A.anxious(NEUROTYPICAL, 1.0)))
    assert np.log(lo[1] / lo[0]) > np.log(hi[1] / hi[0]) > -0.01


def test_anxiety_group_check_runs():
    pop = A.simulate_population(n_participants=30, seed=0)
    corr = A.correlations(pop)
    check = A.check_against_literature(corr)
    assert pop["anxiety"].shape == (30,)
    assert -1.0 <= check["r_adjustment"] <= 1.0
    lo, hi = check["literature_r_ci95"]
    assert lo < A.LITERATURE["r_adjustment"] < hi < 0
    assert A.literature_volatility_dz() == pytest.approx(0.74, abs=0.01)
