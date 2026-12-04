"""Tests for the single-dose pharmacokinetic layer."""

import math

import numpy as np
import pytest

from brainnn import pharmacokinetics as PK
from brainnn.core.phenotypes import ADHD_COMBINED, MEDICATIONS

T = np.arange(0.0, 400.0, 0.001)


def test_bateman_peak_time_equals_analytic_tmax():
    ka, ke = 1.3, 0.2
    numeric = T[np.argmax(PK.bateman(T, ka, ke))]
    assert numeric == pytest.approx(PK.bateman_tmax(ka, ke), abs=2e-3)
    assert PK.bateman_tmax(ka, ke) == pytest.approx(math.log(ka / ke) / (ka - ke))


def test_absorption_rate_inverts_the_tmax_formula():
    ke = math.log(2) / 3.0
    ka = PK.absorption_rate_for_tmax(1.9, ke)
    assert ka > ke
    assert PK.bateman_tmax(ka, ke) == pytest.approx(1.9)
    with pytest.raises(ValueError):
        PK.absorption_rate_for_tmax(1.0 / ke + 1.0, ke)


def test_area_under_the_curve_scales_with_dose():
    ka, ke = 1.0, 0.25
    auc1 = np.trapezoid(PK.bateman(T, ka, ke, 1.0), T)
    auc3 = np.trapezoid(PK.bateman(T, ka, ke, 3.0), T)
    assert auc1 == pytest.approx(1.0 / ke, rel=1e-4)  # dose / clearance at unit volume
    assert auc3 == pytest.approx(3.0 * auc1, rel=1e-9)
    c10 = PK.concentration("methylphenidate", T, "oros", dose_mg=18.0)
    c20 = PK.concentration("methylphenidate", T, "oros", dose_mg=36.0)
    assert np.trapezoid(c20, T) == pytest.approx(2.0 * np.trapezoid(c10, T), rel=1e-9)


def test_all_formulations_conserve_mass():
    """With unit volume and complete absorption, AUC = dose / ke for every release model."""
    for med, forms in PK.FORMULATIONS.items():
        for key, f in forms.items():
            auc = np.trapezoid(PK.concentration(med, T, key), T)
            assert auc == pytest.approx(f.dose_mg / f.ke, rel=2e-3), (med, key)


@pytest.mark.parametrize("med,key", [(m, k) for m, fs in PK.FORMULATIONS.items() for k in fs])
def test_simulated_tmax_matches_the_label_value_it_was_derived_from(med, key):
    assert PK.peak(med, key)[0] == pytest.approx(PK.FORMULATIONS[med][key].tmax_h, abs=0.02)


def test_prodrug_peaks_later_than_parent():
    ldx_tmax = PK.peak("lisdexamfetamine")[0]
    assert ldx_tmax > PK.peak("amphetamine")[0]
    # and the intact prodrug peaks before the d-amphetamine it is converted to
    t = T[T < 24]
    assert t[np.argmax(PK.prodrug_concentration("lisdexamfetamine", t))] < ldx_tmax


def test_oros_profile_is_later_and_flatter_than_immediate_release():
    t = T[T < 24]
    ir = PK.concentration("methylphenidate", t, "ir", dose_mg=18.0)
    oros = PK.concentration("methylphenidate", t, "oros", dose_mg=18.0)
    assert t[np.argmax(oros)] > t[np.argmax(ir)] + 3.0
    assert oros.max() < ir.max()
    assert PK.concentration("methylphenidate", 1.0, "oros") > 0.0  # overcoat acts early


def test_emax_is_saturating_and_normalised():
    assert PK.emax_effect(0.0) == 0.0
    assert PK.emax_effect(1.0) == pytest.approx(1.0)
    assert PK.emax_effect(2.0) < 2.0 * PK.emax_effect(1.0)
    assert PK.emax_effect(1e9) == pytest.approx(1.0 + PK.EC50_REL, rel=1e-6)


@pytest.mark.parametrize("med", sorted(PK.FORMULATIONS))
def test_effect_peaks_at_one_and_returns_to_baseline(med):
    assert PK.effect_at(med, PK.peak(med)[0]) == pytest.approx(1.0, abs=1e-6)
    assert PK.effect_at(med, 0.0) == 0.0
    assert PK.effect_at(med, 2000.0) < 1e-9


def test_every_medication_has_pharmacokinetics():
    assert set(PK.FORMULATIONS) == {k for k, m in MEDICATIONS.items() if m is not None}


def test_phenotype_at_equals_plain_phenotype_long_after_the_dose():
    for med in PK.FORMULATIONS:
        for key in PK.FORMULATIONS[med]:
            assert PK.phenotype_at(ADHD_COMBINED, med, 2000.0, key) is ADHD_COMBINED
    assert PK.phenotype_at(ADHD_COMBINED, "methylphenidate", -1.0) is ADHD_COMBINED
    assert PK.phenotype_at(ADHD_COMBINED, None, 2.0) is ADHD_COMBINED


def test_phenotype_at_peak_equals_the_static_medication():
    med = MEDICATIONS["methylphenidate"]
    at_peak = PK.phenotype_at(ADHD_COMBINED, med, PK.peak("methylphenidate")[0])
    static = ADHD_COMBINED.with_medication(med)
    for name in ("tonic_dopamine", "phasic_gain", "ne_tonic", "lapse_rate", "acetylcholine_baseline"):
        assert getattr(at_peak, name) == pytest.approx(getattr(static, name), abs=1e-6)
    half = PK.phenotype_at(ADHD_COMBINED, "methylphenidate", 12.0)
    assert ADHD_COMBINED.tonic_dopamine < half.tonic_dopamine < static.tonic_dopamine


def test_provenance_covers_every_formulation_and_uses_known_statuses():
    statuses = {"label-full-text", "paper-full-text", "abstract", "derived", "from-memory/unverified"}
    assert {row["status"] for row in PK.PROVENANCE} <= statuses
    text = " ".join(row["drug"] for row in PK.PROVENANCE)
    for med, forms in PK.FORMULATIONS.items():
        assert med in text
        for key in forms:
            assert key in text
