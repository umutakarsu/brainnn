"""Circuit helpers (pure) and a short Brian2 integration test."""

from dataclasses import replace

import numpy as np
import pytest

from brainnn.implant import circuit as C
from brainnn.implant import control as K
from brainnn.implant import experiment as E

def test_episode_schedule_statistics():
    s = C.make_episode_schedule(np.random.default_rng(0), 2000.0, 1.5, 3.0)
    assert set(np.unique(s)) == {0.0, 1.0}
    assert s.mean() == pytest.approx(1.5 / 4.5, abs=0.04)
    assert s[0] == 0.0


def test_geometry_and_slices():
    p = C.CircuitParams()
    sl = p.slices()
    assert [sl[k].stop - sl[k].start for k in C.POPULATIONS] == [p.n_pn, p.n_fsi, p.n_il, p.n_pl]
    assert sl["PL"].stop == p.n_total
    g = C.make_geometry(p, np.random.default_rng(0))
    assert g["il_pos"][:, 0].max() <= 0.0 <= g["pl_pos"][:, 0].min()
    assert np.allclose(np.linalg.norm(g["il_axes"], axis=1), 1.0)


def test_stim_threshold_is_distance_from_mean_potential_to_threshold():
    p = C.CircuitParams()
    assert 5.0 < p.stim_threshold_mv < 13.0
    assert p.pulse_rate_hz == pytest.approx(129.87, abs=0.01)


def test_selectivity_table_steering_is_no_worse_than_any_usable_monopolar():
    p = C.CircuitParams()
    tab = C.selectivity_table(p, C.make_geometry(p, np.random.default_rng(0)))
    assert set(tab) == {"monopolar_0", "monopolar_1", "monopolar_2", "monopolar_3", "steered"}
    assert np.abs(tab["steered"]["weights"]).sum() == pytest.approx(1.0)
    assert tab["steered"]["target"] >= 0.5
    usable = [v["off_target"] for k, v in tab.items() if k != "steered" and np.isfinite(v["amplitude_ua"])]
    assert tab["steered"]["off_target"] <= min(usable) + 1e-9


def test_flat_array_and_ti_summaries():
    assert E.flat_array_profile()["min_over_max_within_2mm"] > 0.9  # four equal corners do not focus
    ti = E.ti_focality()
    assert abs(ti["envelope_peak_x_mm"]) < 1e-6
    assert abs(ti["single_pair_peak_x_mm"]) > 4.0


def test_mean_ci_brackets_the_mean():
    ci = E.mean_ci([1.0, 2.0, 3.0, 4.0])
    assert ci["mean"] == pytest.approx(2.5)
    assert ci["ci_low"] < 2.5 < ci["ci_high"]
    assert ci["n"] == 4


@pytest.mark.brian2
def test_short_simulation_runs_and_stimulation_reaches_the_target_population():
    pytest.importorskip("brian2")
    p = replace(C.CircuitParams(), **E.PATHOLOGICAL)
    i_max = E.max_amplitude(p, seed=0)
    sham = C.run_condition(p, 0, 1.5, warmup_s=0.5)
    again = C.run_condition(p, 0, 1.5, warmup_s=0.5)
    stim = C.run_condition(p, 0, 1.5, K.ConstantController(i_max), warmup_s=0.5)
    assert np.array_equal(sham.spike_t, again.spike_t)  # same seed, same run
    assert np.array_equal(sham.episode, stim.episode)   # conditions are paired
    m_sham, m_stim = C.analyse(sham, (0.5, 5.0)), C.analyse(stim, (0.5, 5.0))
    assert m_sham["energy_uj_per_s"] == 0.0 and m_sham["duty"] == 0.0
    assert m_stim["duty"] == 1.0 and m_stim["energy_uj_per_s"] > 0
    assert m_stim["il_rate_hz"] > m_sham["il_rate_hz"] + 20.0  # about half of IL follows 130 Hz
    assert m_stim["pl_rate_hz"] < m_sham["pl_rate_hz"] + 10.0  # off-target population largely spared
    assert 0.3 < m_sham["pn_rate_hz"] < 15.0   # low rates, not the 170 Hz of the first version
    assert 5.0 < m_sham["fsi_rate_hz"] < 100.0
    assert m_sham["time_in_band"] + m_sham["time_above_band"] + m_sham["time_below_band"] == pytest.approx(1.0)
    # energy accounting: pulses at 129.87 Hz, each sum(I_k^2) R PW
    expected = p.pulse_rate_hz * float(np.sum((stim.pattern * i_max * 1e-6) ** 2)) * 1e3 * 0.2e-3 * 1e6
    assert m_stim["energy_uj_per_s"] == pytest.approx(expected, rel=0.02)
