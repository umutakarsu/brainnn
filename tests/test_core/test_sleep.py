"""Tests for the sleep-deprivation state model."""

import math

import numpy as np
import pytest

from brainnn import sleep as S
from brainnn.core.phenotypes import get_phenotype


def test_process_s_is_a_steady_state_of_a_regular_schedule():
    p = S.TwoProcessParams()
    s_wake, s_bed = S.process_s(0), S.process_s(p.habitual_wake_h)
    assert 0 < s_wake < s_bed < 1
    # a night's sleep returns pressure to the waking level
    assert s_bed * math.exp(-(24 - p.habitual_wake_h) / p.tau_decay_h) == pytest.approx(s_wake)


def test_no_excess_pressure_during_a_normal_day():
    assert all(S.excess_pressure(h) == 0.0 for h in range(0, 17))
    assert S.excess_pressure(24) > S.excess_pressure(18) > 0.0


def test_circadian_modulation_makes_early_morning_worst():
    """24 h awake (07:30) is worse than 32 h awake (15:30) despite less time awake."""
    assert S.excess_pressure(24) > S.excess_pressure(32)


def test_rested_phenotype_is_unchanged():
    nt = get_phenotype("neurotypical")
    assert S.sleep_deprived(nt, 8) is nt


def test_deprivation_moves_parameters_in_the_expected_direction():
    nt = get_phenotype("neurotypical")
    sd = S.sleep_deprived(nt, 24)
    assert sd.ne_tonic < nt.ne_tonic
    assert sd.lapse_rate > nt.lapse_rate
    assert sd.lapse_depth > nt.lapse_depth
    mild = S.sleep_deprived(nt, 24, caffeine=1.0)
    assert nt.lapse_rate < mild.lapse_rate < sd.lapse_rate


def test_pvt_metrics():
    rt = np.array([200.0] * 9 + [1000.0])
    m = S.pvt_metrics(rt)
    assert m["lapses"] == 1
    assert m["mean_rt"] == pytest.approx(280.0)
    assert m["median_rt"] == pytest.approx(200.0)
    assert m["mean_speed"] == pytest.approx((9 * 5.0 + 1.0) / 10)
    assert m["slowest10_speed"] == pytest.approx(1.0)
    assert m["fastest10_rt"] == pytest.approx(200.0)


@pytest.fixture(scope="module")
def study():
    return S.deprivation_study(n_participants=31, seed=0)


def test_rested_pvt_is_fast_with_almost_no_lapses(study):
    assert 230 < study["mean_rt"]["rested"] < 320
    assert study["lapses"]["rested"] < 1.0


def test_deprivation_impairs_every_metric(study):
    assert all(v["effect_size"] > 0 for v in study.values())


def test_response_speed_discriminates_better_than_mean_rt(study):
    """The part of the Basner & Dinges ordering the model reproduces."""
    assert study["mean_speed"]["effect_size"] > study["mean_rt"]["effect_size"]
    assert study["slowest10_speed"]["effect_size"] > study["mean_rt"]["effect_size"]


def test_caffeine_reduces_lapses():
    plain = S.deprivation_study(n_participants=20, seed=1)
    caff = S.deprivation_study(n_participants=20, seed=1, caffeine=1.0)
    assert caff["lapses"]["deprived"] < plain["lapses"]["deprived"]
