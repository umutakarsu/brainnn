"""Tests for the sleep-deprivation state model."""

import math

import numpy as np
import pytest

from brainnn import sleep as S
from brainnn.core.phenotypes import get_phenotype


# --- two-process model ------------------------------------------------------

def test_process_s_is_a_steady_state_of_a_regular_schedule():
    p = S.TwoProcessParams()
    s_wake, s_bed = S.process_s(0), S.process_s(p.habitual_wake_h)
    assert 0 < s_wake < s_bed < 1
    # a night's sleep returns pressure to the waking level
    assert s_bed * math.exp(-(24 - p.habitual_wake_h) / p.tau_decay_h) == pytest.approx(s_wake)


def test_schedule_of_normal_nights_stays_at_steady_state():
    assert S.process_s_schedule([8.0] * 4, 5.0) == pytest.approx(S.process_s(5.0))
    assert S.process_s_schedule([], 5.0) == pytest.approx(S.process_s(5.0))


def test_restricted_nights_raise_process_s_and_a_missed_night_matches_tsd():
    assert S.process_s_schedule([4.0] * 5, 4.0) > S.process_s(4.0)
    # one night with no time in bed is 24 h of extra wakefulness
    assert S.process_s_schedule([0.0], 3.0) == pytest.approx(S.process_s(27.0))


def test_no_excess_pressure_during_a_normal_day():
    assert all(S.excess_pressure(h) == 0.0 for h in range(0, 17))
    assert S.excess_pressure(24) > S.excess_pressure(18) > 0.0


def test_circadian_modulation_makes_early_morning_worst():
    """24 h awake (08:00) is worse than 32 h awake (16:00) despite less time awake."""
    assert S.excess_pressure(24) > S.excess_pressure(32)


def test_two_process_model_predicts_no_daytime_excess_under_partial_restriction():
    """Documented limitation: four hours of sleep discharge most of Process S."""
    assert all(S.excess_pressure_schedule([4.0] * 5, h) == 0.0 for h in (4, 8, 12))


# --- pressure -> phenotype --------------------------------------------------

def test_rested_phenotype_is_unchanged():
    nt = get_phenotype("neurotypical")
    assert S.sleep_deprived(nt, 8) is nt


def test_deprivation_moves_parameters_in_the_expected_direction():
    nt = get_phenotype("neurotypical")
    sd = S.sleep_deprived(nt, 24)
    assert sd.ne_tonic < nt.ne_tonic
    assert sd.acetylcholine_baseline < nt.acetylcholine_baseline
    assert sd.fatigue_ceiling > nt.fatigue_ceiling
    # the discrete lapse state is no longer what sleep loss acts on
    assert sd.lapse_rate == nt.lapse_rate and sd.lapse_depth == nt.lapse_depth
    mild = S.sleep_deprived(nt, 19, caffeine=1.0)
    assert S.sleep_deprived(nt, 19).ne_tonic < mild.ne_tonic < nt.ne_tonic


def test_gain_is_calibrated_to_the_published_drift_ratio():
    """Ratcliff & Van Dongen 2011, Table 3: deprived / nondeprived drift 0.500 / 0.770."""
    assert S.calibration_drift_ratio(S.CALIBRATED_GAIN) == pytest.approx(
        S.RATCLIFF_DRIFT_RATIO, abs=0.005)


def test_pvt_parameters_are_the_published_rested_values():
    assert S.PVT.drift / S.PVT.drift_sd == pytest.approx(0.770 / 0.292)
    assert S.PVT.boundary / S.PVT.drift == pytest.approx(0.092 / 0.770)  # mean decision time, s
    assert (S.PVT.non_decision_ms, S.PVT.non_decision_range_ms) == (175.0, 103.0)


# --- PVT ---------------------------------------------------------------------

def test_pvt_metrics():
    rt = np.array([200.0] * 9 + [1000.0])
    m = S.pvt_metrics(rt)
    assert m["lapses"] == 1
    assert m["lapse_probability"] == pytest.approx(0.1)
    assert m["mean_rt"] == pytest.approx(280.0)
    assert m["median_rt"] == pytest.approx(200.0)
    assert m["mean_speed"] == pytest.approx((9 * 5.0 + 1.0) / 10)
    assert m["slowest10_speed"] == pytest.approx(1.0)
    assert m["fastest10_rt"] == pytest.approx(200.0)


def test_pvt_fills_ten_minutes_with_about_nine_stimuli_per_minute():
    nt = get_phenotype("neurotypical")
    rt, onsets = S.simulate_pvt(nt, 5, seed=3, return_onsets=True)
    assert rt.size == onsets.size
    assert 75 <= rt.size <= 115
    assert onsets[-1] < S.PVT_DURATION_S
    assert np.all(np.diff(onsets) >= 2.0)
    assert rt.min() >= 100.0 and rt.max() <= S.PVT_TIMEOUT_MS
    # a shorter test has proportionally fewer trials
    assert S.simulate_pvt(nt, 5, seed=3, duration_s=300.0).size < 0.6 * rt.size


def test_pvt_is_deterministic_given_a_seed():
    nt = get_phenotype("neurotypical")
    assert np.array_equal(S.simulate_pvt(nt, 20, seed=5), S.simulate_pvt(nt, 20, seed=5))


def test_rested_distribution_has_a_slow_tail_from_drift_variability():
    """Across-trial drift variability gives occasional lapses even when rested."""
    nt = get_phenotype("neurotypical")
    rt = np.concatenate([S.simulate_pvt(nt, 5, seed=s) for s in range(60)])
    assert 250 < np.median(rt) < 340
    assert 0.0 < np.mean(rt >= S.LAPSE_MS) < 0.15
    no_var = S.PVTParams(drift_sd=0.0)
    rt0 = np.concatenate([S.simulate_pvt(nt, 5, seed=s, params=no_var) for s in range(60)])
    assert np.mean(rt0 >= S.LAPSE_MS) < 0.2 * np.mean(rt >= S.LAPSE_MS)


def test_lapses_increase_in_a_typical_participant_not_only_in_vulnerable_ones():
    """The v0.1 failure: lapses were gated by vulnerability."""
    nt = get_phenotype("neurotypical")
    lapses = lambda h, v: np.mean(  # noqa: E731
        [S.pvt_metrics(S.simulate_pvt(nt, h, seed=s, vulnerability=v))["lapses"] for s in range(40)])
    rested = lapses(5, 1.0)
    assert lapses(23, 0.6) > rested + 2
    assert lapses(23, 1.0) > lapses(23, 0.6)


def test_time_on_task_costs_more_when_deprived():
    nt = get_phenotype("neurotypical")

    def late_minus_early(h):
        d = []
        for s in range(60):
            rt, on = S.simulate_pvt(nt, h, seed=s, return_onsets=True)
            d.append(np.mean(rt[on >= 300] >= S.LAPSE_MS) - np.mean(rt[on < 300] >= S.LAPSE_MS))
        return np.mean(d)

    assert late_minus_early(21) > late_minus_early(5)


# --- simulated studies -------------------------------------------------------

@pytest.fixture(scope="module")
def study():
    return S.deprivation_study(n_participants=31, seed=0)


def test_rested_pvt_is_fast_with_few_lapses(study):
    assert 250 < study["median_rt"]["rested"] < 340
    assert study["lapses"]["rested"] < 12
    assert study["lapses"]["deprived"] > study["lapses"]["rested"]


def test_deprivation_impairs_every_metric(study):
    assert all(v["effect_size"] > 0 for v in study.values())


def test_effect_size_is_mean_difference_over_sd_of_differences(study):
    m = study["lapses"]
    assert m["effect_size"] == pytest.approx(m["difference_mean"] / m["difference_sd"])


def test_lapses_and_speed_discriminate_better_than_mean_and_median_rt(study):
    """The Basner & Dinges ordering, now including lapses."""
    check = S.check_against_literature(study)
    assert check["ordering_ok"]
    assert all(check["beats_mean_and_median_rt"].values())


def test_caffeine_reduces_lapses():
    plain = S.deprivation_study(n_participants=20, seed=1)
    caff = S.deprivation_study(n_participants=20, seed=1, caffeine=1.0)
    assert caff["lapses"]["deprived"] < plain["lapses"]["deprived"]


def test_partial_deprivation_shows_no_effect_under_the_two_process_model():
    """Known failure against the published 0.88-1.21: see module docstring."""
    psd = S.partial_deprivation_study(n_participants=20, seed=0)
    assert psd["_excess_pressure"]["restricted"] == [0.0, 0.0, 0.0]
    assert abs(psd["lapses"]["effect_size"]) < 0.6
