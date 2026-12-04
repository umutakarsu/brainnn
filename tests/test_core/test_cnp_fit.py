"""Tests for the data-grounding code: stop-signal loader, SSRT, the Wald /
lapse-mixture fit, and the opt-in data-derived phenotypes.

No real participant data is needed: the loader is tested on a tiny synthetic
events file and the fit on simulated data with known parameters.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from brainnn.behavior import (
    CNP_GROUP_DISTRIBUTIONS, RTParams, StopSignalSession,
    bootstrap_ci, compare_groups, derive_group_distribution, fit_wald,
    fitted_rt_params, hedges_g, heldout_loglik, load_cnp_stopsignal,
    load_stopsignal_events, sample_group_parameters, sample_wald_lapse,
    simulate_fitted_group, simulate_group, simulate_session, ssrt_integration,
    steady_state_gain, wald_lapse_logpdf,
)
from brainnn.core.phenotypes import (
    DATA_DERIVED_PHENOTYPES, PHENOTYPES, get_phenotype,
)

ROOT = Path(__file__).resolve().parents[2]

HEADER = ("onset\tduration\ttrial_type\tPresentedStimulusArrowDirection\tReactionTime\t"
          "SubjectResponseButton\tSubjectResponseButtonCode\tSubjectResponseCorrectness\t"
          "TrialOutcome\tStopSignalDelay\tLadderNumber\tLadderTime\tLadderMovement")

ROWS = [
    # onset dur type dir RT button code correctness outcome SSD ladder ladderTime move
    "0.0\t1.5\tGO\tLEFT\t0.400\tLEFT\t5\tCorrectResponse\tSuccessfulGo\t0\t0\t0\t0",
    "0\t0.5\tNULL\tBLANKSCREEN\t0\tn/a\t0\tn/a\tn/a\t0\t0\t0\t0",
    "2.0\t1.5\tGO\tRIGHT\t0.500\tRIGHT\t28\tCorrectResponse\tSuccessfulGo\t0\t0\t0\t0",
    "4.0\t1.5\tGO\tRIGHT\t0.100\tRIGHT\t28\tCorrectResponse\tSuccessfulGo\t0\t0\t0\t0",
    "6.0\t1.5\tGO\tLEFT\t0.450\tRIGHT\t28\tIncorrectResponse\tJUNK\t0\t0\t0\t0",
    "8.0\t1.5\tGO\tLEFT\t0\tn/a\t0\tIncorrectResponse\tUnuccessfulGo\t0\t0\t0\t0",
    "10.0\t1.5\tSTOP\tLEFT\t0\tn/a\t0\tIncorrectResponse\tSuccessfulStop\t0.2519\t1\t250\t1",
    # responded before the signal: measured SSD is 0, scheduled SSD is 300 ms
    "12.0\t1.5\tSTOP\tRIGHT\t0.280\tRIGHT\t28\tCorrectResponse\tUnsuccessfulStop\t0\t1\t300\t-1",
]


def _write_events(path: Path, rows=ROWS, header=HEADER) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "\n".join(rows) + "\n")
    return path


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def test_loader_parses_trial_types(tmp_path):
    f = _write_events(tmp_path / "sub-01_task-stopsignal_events.tsv")
    s = load_stopsignal_events(f)
    assert s.participant_id == "sub-01"
    assert s.n_go == 5                              # NULL rows are not trials
    np.testing.assert_allclose(s.go_rt_correct, [0.4, 0.5, 0.1])
    np.testing.assert_allclose(s.go_rt_error, [0.45])   # wrong button ("JUNK")
    assert s.n_go_omission == 1
    assert s.go_accuracy == pytest.approx(3 / 5)
    assert s.go_omission_rate == pytest.approx(1 / 5)


def test_loader_drops_anticipations_from_the_rt_sample(tmp_path):
    s = load_stopsignal_events(_write_events(tmp_path / "sub-01_task-stopsignal_events.tsv"))
    np.testing.assert_allclose(s.valid_go_rt(), [0.4, 0.5])   # 100 ms trial removed


def test_loader_uses_scheduled_ssd_not_measured(tmp_path):
    """Measured StopSignalDelay is 0 when the response beat the signal."""
    s = load_stopsignal_events(_write_events(tmp_path / "sub-01_task-stopsignal_events.tsv"))
    np.testing.assert_allclose(s.stop_ssd, [0.250, 0.300])
    assert s.stop_responded.tolist() == [False, True]
    assert np.isnan(s.stop_rt[0]) and s.stop_rt[1] == pytest.approx(0.280)


def test_loader_rejects_files_missing_columns(tmp_path):
    f = tmp_path / "sub-01_task-stopsignal_events.tsv"
    f.write_text("onset\tduration\ttrial_type\n0\t1.5\tGO\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_stopsignal_events(f)


def test_dataset_loader_filters_groups_and_skips_missing_files(tmp_path):
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tdiagnosis\tage\tgender\n"
        "sub-01\tCONTROL\t30\tF\n"
        "sub-02\tADHD\t25\tM\n"
        "sub-03\tSCHZ\t40\tM\n"       # other diagnosis: not requested
        "sub-04\tCONTROL\t22\tF\n"    # no events file: skipped
    )
    for sub in ("sub-01", "sub-02", "sub-03"):
        _write_events(tmp_path / sub / "func" / f"{sub}_task-stopsignal_events.tsv")
    recs = load_cnp_stopsignal(tmp_path)
    assert [r["participant_id"] for r in recs] == ["sub-01", "sub-02"]
    assert [r["diagnosis"] for r in recs] == ["CONTROL", "ADHD"]
    assert recs[0]["age"] == 30.0 and recs[1]["gender"] == "M"
    assert recs[0]["session"].n_go == 5


# ---------------------------------------------------------------------------
# SSRT
# ---------------------------------------------------------------------------

def test_ssrt_integration_matches_hand_calculation():
    # 8 go responses + 2 omissions (replaced by the slowest RT, 0.9).
    go = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.35])
    s = StopSignalSession(
        participant_id="x", go_rt_correct=go[:7], go_rt_error=go[7:], n_go=10,
        n_go_omission=2,
        stop_ssd=np.array([0.2, 0.3, 0.2, 0.3]),
        stop_responded=np.array([True, False, True, False]),
        stop_rt=np.array([0.4, np.nan, 0.45, np.nan]),
    )
    out = ssrt_integration(s)
    assert out["p_respond"] == pytest.approx(0.5)
    assert out["mean_ssd"] == pytest.approx(0.25)
    # sorted go: .3 .35 .4 .5 .6 .7 .8 .9 .9 .9 -> 5th of 10 is 0.6
    assert out["ssrt"] == pytest.approx(0.6 - 0.25)


# ---------------------------------------------------------------------------
# Wald likelihood and fit recovery
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lapse", [(0.0, 0.0), (0.15, 0.6)])
def test_wald_density_integrates_to_one(lapse):
    t = np.linspace(0.0, 30.0, 600_001)
    dens = np.exp(wald_lapse_logpdf(t, 6.0, 2.3, 0.15, *lapse))
    assert np.sum(dens) * (t[1] - t[0]) == pytest.approx(1.0, abs=1e-3)


def test_wald_density_is_zero_before_non_decision_time():
    assert np.isneginf(wald_lapse_logpdf(np.array([0.10, 0.15]), 6.0, 2.3, 0.15)).all()


def test_fit_wald_recovers_known_parameters():
    rng = np.random.default_rng(0)
    rt = sample_wald_lapse(5000, 6.0, 2.3, 0.15, rng=rng)
    f = fit_wald(rt)
    assert f.drift == pytest.approx(6.0, rel=0.08)
    assert f.boundary == pytest.approx(2.3, rel=0.10)
    assert f.non_decision_s == pytest.approx(0.15, abs=0.02)
    assert f.mean_rt_s == pytest.approx(rt.mean(), rel=0.01)
    assert f.n_params == 3 and f.lapse_rate == 0.0


def test_fit_wald_recovers_lapse_parameters():
    rng = np.random.default_rng(1)
    rt = sample_wald_lapse(8000, 7.0, 2.5, 0.12, 0.15, 0.6, rng=rng)
    f = fit_wald(rt, lapses=True)
    assert f.drift == pytest.approx(7.0, rel=0.10)
    assert f.boundary == pytest.approx(2.5, rel=0.12)
    assert f.non_decision_s == pytest.approx(0.12, abs=0.025)
    assert f.lapse_rate == pytest.approx(0.15, abs=0.05)
    assert f.lapse_depth == pytest.approx(0.6, abs=0.06)
    # and the lapse model is the one BIC prefers on lapse data
    assert f.bic < fit_wald(rt).bic


def test_lapse_model_not_preferred_without_lapses():
    rng = np.random.default_rng(2)
    rt = sample_wald_lapse(2000, 6.0, 2.3, 0.15, rng=rng)
    assert fit_wald(rt).bic < fit_wald(rt, lapses=True).bic


def test_fit_wald_input_validation():
    with pytest.raises(ValueError):
        fit_wald(np.array([0.4, 0.5]))
    with pytest.raises(ValueError):
        fit_wald(np.full(20, -1.0))


def test_heldout_loglik_is_finite_for_impossible_trials():
    lp = wald_lapse_logpdf(np.array([0.05, 0.5]), 6.0, 2.3, 0.15)
    assert np.isneginf(lp[0])
    assert np.isfinite(heldout_loglik(lp))


# ---------------------------------------------------------------------------
# Effect-size helpers
# ---------------------------------------------------------------------------

def test_hedges_g_and_bootstrap_interval():
    rng = np.random.default_rng(3)
    a, b = rng.normal(1.0, 1.0, 200), rng.normal(0.0, 1.0, 200)
    g = hedges_g(a, b)
    lo, hi = bootstrap_ci(hedges_g, a, b, n_boot=500, seed=0)
    assert lo < g < hi
    assert 0.6 < lo and hi < 1.5
    # the correction shrinks |d| slightly
    from brainnn.behavior import cohens_d
    assert abs(g) < abs(cohens_d(a, b))


# ---------------------------------------------------------------------------
# Data-derived phenotypes are opt-in and leave defaults untouched
# ---------------------------------------------------------------------------

def test_hand_set_phenotypes_are_unchanged_by_default():
    assert set(PHENOTYPES) == {"neurotypical", "adhd_combined", "adhd_inattentive"}
    assert not set(PHENOTYPES) & set(DATA_DERIVED_PHENOTYPES)
    assert RTParams().rt_model == "hyperbolic"


def test_default_simulation_still_reproduces_committed_validation():
    """The numbers in checkpoints/adhd_validation.json predate this change."""
    ref = json.loads((ROOT / "checkpoints" / "adhd_validation.json").read_text())
    g = simulate_group("neurotypical", ref["n_participants"], ref["n_trials"], seed=1)
    want = ref["groups"]["neurotypical"]
    assert g["tau"].mean() == pytest.approx(want["tau"]["mean"], rel=1e-6)
    assert g["mu"].mean() == pytest.approx(want["mu"]["mean"], rel=1e-6)


def test_data_derived_phenotypes_resolve_and_are_stationary():
    for key in ("cnp_control", "cnp_adhd"):
        p = get_phenotype(key)
        assert p.lapse_rate == 0.0 and p.fatigue_rate == 0.0
    with pytest.raises(KeyError):
        get_phenotype("no_such_group")


def test_fitted_rt_params_reproduce_the_fitted_model_through_trial_rt():
    """The model pathway (BrainState -> trial_rt) must generate the same
    distribution the likelihood assumes, or the fit would not describe it."""
    pheno = get_phenotype("cnp_control")
    params = fitted_rt_params(6.0, 2.3, 0.15, pheno)
    assert params.rt_model == "diffusion" and params.motor_noise_ms == 0.0
    assert params.diff_drift_scale * steady_state_gain(pheno) == pytest.approx(6.0)
    s = simulate_session(pheno, n_trials=5000, seed=4, params=params,
                         reward_every=0, burn_in=60)
    assert np.ptp(s["precision"]) < 1e-9           # constant gain
    f = fit_wald(s["rt"] / 1000.0)
    assert f.drift == pytest.approx(6.0, rel=0.08)
    assert f.boundary == pytest.approx(2.3, rel=0.10)
    assert f.non_decision_s == pytest.approx(0.15, abs=0.02)


def test_group_distribution_round_trip():
    rng = np.random.default_rng(5)
    drift = np.exp(rng.normal(1.8, 0.3, 4000))
    boundary = np.exp(rng.normal(0.8, 0.4, 4000))
    t0 = rng.normal(0.25, 0.03, 4000)
    dist = derive_group_distribution(drift, boundary, t0)
    draw = sample_group_parameters(dist, 4000, rng)
    assert np.log(draw[:, 0]).mean() == pytest.approx(1.8, abs=0.03)
    assert np.log(draw[:, 1]).std() == pytest.approx(0.4, abs=0.03)
    assert draw[:, 2].mean() == pytest.approx(0.25, abs=0.005)
    assert (draw[:, 2] >= 0).all()


def test_cnp_constants_match_the_committed_fit():
    path = ROOT / "checkpoints" / "adhd_cnp_fit.json"
    if not path.exists():
        pytest.skip("checkpoints/adhd_cnp_fit.json not present")
    fit = json.loads(path.read_text())["group_distributions"]
    for key, grp in (("cnp_control", "CONTROL"), ("cnp_adhd", "ADHD")):
        np.testing.assert_allclose(CNP_GROUP_DISTRIBUTIONS[key]["mean"], fit[grp]["mean"], atol=5e-5)
        np.testing.assert_allclose(CNP_GROUP_DISTRIBUTIONS[key]["cov"], fit[grp]["cov"], atol=5e-6)
        assert CNP_GROUP_DISTRIBUTIONS[key]["n"] == fit[grp]["n"]


def test_simulate_fitted_group_has_realistic_spread_and_no_large_group_effect():
    ctrl = simulate_fitted_group("cnp_control", n_participants=120, n_trials=96, seed=1)
    adhd = simulate_fitted_group("cnp_adhd", n_participants=120, n_trials=96, seed=2)
    assert ctrl["tau"].shape == (120,)
    # Between-participant spread of tau is tens of ms, as in the data — not the
    # ~10 ms of the hand-set neurotypical group.
    assert 25.0 < ctrl["tau"].std() < 90.0
    assert 380.0 < ctrl["mean_rt"].mean() < 600.0
    d = compare_groups(adhd, ctrl)
    assert abs(d["tau"]) < 0.6 and abs(d["mean_rt"]) < 0.6
