"""Single-dose pharmacokinetics for the nine medications of the attention model.

Why this module exists
----------------------
:mod:`brainnn.core.phenotypes` represents each medication as a static set of
parameter deltas. That makes amphetamine and its prodrug lisdexamfetamine
almost the same object, and gives immediate- and extended-release
methylphenidate no way to differ at all. What separates these drugs clinically
is *when* the active molecule is in plasma. This module adds that time axis and
nothing else: it scales the existing ``Medication`` deltas by a number in
roughly [0, 1] that depends on hours since the dose.

Model
-----
- **Plasma concentration.** One compartment, first-order absorption and
  first-order elimination (the Bateman function), per drug and formulation.
- **Lisdexamfetamine.** Sequential first-order chain: gut -> intact prodrug in
  plasma -> d-amphetamine -> eliminated. The conversion step is what delays the
  peak relative to immediate-release amphetamine.
- **OROS methylphenidate (Concerta).** An immediate-release overcoat fraction
  plus zero-order release of the remainder into the gut, both then absorbed and
  eliminated first-order.
- **Concentration -> effect.** A saturating Emax function of concentration
  relative to the peak concentration of the drug's reference formulation at its
  reference dose, normalised so that the effect is 1 at that reference peak.
  The effect multiplies every ``d_*`` field of the ``Medication``.

Honest scope
------------
- Tmax and half-life values come from FDA labels on DailyMed and from Ermer,
  Pennick & Frick (2016), all fetched and read in December 2026; see
  :data:`PROVENANCE`, which lists every number with its source and status.
- Absorption rate constants are not published in the labels. They are
  **derived** here by solving the model's Tmax equation for the label Tmax
  given the label half-life, so "simulated Tmax equals label Tmax" is true by
  construction for Bateman formulations and is not evidence for the model.
- The label half-life is treated as the elimination half-life. For
  extended-release products the terminal slope may in fact be
  absorption-limited (flip-flop kinetics); that is not represented.
- The OROS overcoat fraction (22%) is **from memory and unverified**: the
  Concerta label text read here does not state it.
- **The Emax mapping is illustrative, not fitted.** The choice EC50 = reference
  peak concentration, the normalisation, and the assumption that a plasma
  concentration maps instantaneously onto the model's parameter deltas are
  modelling conveniences. No concentration-effect data were used. Acute
  tolerance (the reason OROS methylphenidate has an ascending profile) is not
  modelled.
- Atomoxetine, viloxazine, guanfacine and bupropion act clinically over weeks
  of repeated dosing. They are represented here only by single-dose plasma
  kinetics, so their simulated "onset" and "duration" describe plasma exposure
  and not the clinical time course. No accumulation or steady state is
  simulated for any drug.
- Doses only matter relative to the reference dose of the same molecule;
  volume of distribution and bioavailability are not modelled, so
  concentrations are in arbitrary units.
- Nothing here is clinical guidance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Optional, Union

import numpy as np
from scipy.optimize import brentq

from brainnn.core.phenotypes import MEDICATIONS, Medication, Phenotype

LN2 = math.log(2.0)

#: EC50 of the Emax function, as a multiple of the reference peak concentration.
#: Illustrative choice, not fitted.
EC50_REL = 1.0
#: Below this effect fraction ``phenotype_at`` returns the phenotype untouched.
NEGLIGIBLE_EFFECT = 1e-6


# ---------------------------------------------------------------------------
# Elementary curves (unit volume, complete absorption)
# ---------------------------------------------------------------------------

def bateman(t, ka: float, ke: float, dose: float = 1.0):
    """Plasma concentration after a first-order-absorbed oral dose.

    ``C(t) = dose * ka / (ka - ke) * (exp(-ke t) - exp(-ka t))`` for t >= 0.
    """
    t = np.asarray(t, dtype=float)
    tp = np.clip(t, 0.0, None)
    if abs(ka - ke) < 1e-12:
        c = dose * ka * tp * np.exp(-ke * tp)
    else:
        c = dose * ka / (ka - ke) * (np.exp(-ke * tp) - np.exp(-ka * tp))
    return np.where(t >= 0.0, c, 0.0)


def bateman_tmax(ka: float, ke: float) -> float:
    """Analytic time of the Bateman peak: ``ln(ka / ke) / (ka - ke)``."""
    if abs(ka - ke) < 1e-12:
        return 1.0 / ke
    return math.log(ka / ke) / (ka - ke)


def absorption_rate_for_tmax(tmax_h: float, ke: float) -> float:
    """Solve ``bateman_tmax(ka, ke) == tmax_h`` for the root with ka > ke.

    Raises ValueError if the requested Tmax is not reachable with ka > ke
    (the Bateman peak cannot be later than ``1 / ke`` on that branch).
    """
    if tmax_h >= 1.0 / ke:
        raise ValueError(f"Tmax {tmax_h} h is not reachable with ka > ke (limit {1.0 / ke:.2f} h)")
    return float(brentq(lambda ka: bateman_tmax(ka, ke) - tmax_h, ke * (1.0 + 1e-9), 1e4))


def prodrug_chain(t, ka: float, kc: float, ke: float, dose: float = 1.0):
    """Gut -> prodrug -> active -> out. Returns ``(prodrug, active)`` concentrations."""
    t = np.asarray(t, dtype=float)
    tp = np.clip(t, 0.0, None)
    prodrug = bateman(t, ka, kc, dose)
    ea, ec, ee = np.exp(-ka * tp), np.exp(-kc * tp), np.exp(-ke * tp)
    active = dose * ka * kc * (
        ea / ((kc - ka) * (ke - ka))
        + ec / ((ka - kc) * (ke - kc))
        + ee / ((ka - ke) * (kc - ke))
    )
    return prodrug, np.where(t >= 0.0, active, 0.0)


def _bateman_integral(u, ka: float, ke: float):
    """Integral of the unit Bateman response from 0 to u (0 for u <= 0)."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, None)
    return ka / (ka - ke) * ((1.0 - np.exp(-ke * u)) / ke - (1.0 - np.exp(-ka * u)) / ka)


def zero_order_release(t, ka: float, ke: float, start_h: float, end_h: float, dose: float = 1.0):
    """Concentration when ``dose`` is released into the gut at a constant rate
    between ``start_h`` and ``end_h`` and then absorbed first-order."""
    rate = dose / (end_h - start_h)
    t = np.asarray(t, dtype=float)
    return rate * (_bateman_integral(t - start_h, ka, ke) - _bateman_integral(t - end_h, ka, ke))


# ---------------------------------------------------------------------------
# Formulations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Formulation:
    """Label-level description of one product. Rate constants are derived."""

    medication: str            # key in brainnn.core.phenotypes.MEDICATIONS
    key: str
    label: str
    dose_mg: float             # default single dose simulated
    tmax_h: float              # time of peak plasma concentration of the active moiety
    half_life_h: float         # elimination half-life of the active moiety
    kind: str = "bateman"      # "bateman" | "prodrug" | "oros"
    # prodrug only: half-life of the intact prodrug (its conversion)
    prodrug_half_life_h: Optional[float] = None
    # oros only
    ir_fraction: Optional[float] = None
    release_start_h: Optional[float] = None
    #: published duration of clinical effect, where one was read (hours), else None
    label_duration_h: Optional[float] = None

    @property
    def ke(self) -> float:
        return LN2 / self.half_life_h


FORMULATIONS: dict[str, dict[str, Formulation]] = {
    "methylphenidate": {
        "ir": Formulation("methylphenidate", "ir", "Ritalin (immediate release)", 10.0,
                          tmax_h=1.9, half_life_h=3.0),
        "oros": Formulation("methylphenidate", "oros", "Concerta (OROS extended release)", 18.0,
                            tmax_h=6.8, half_life_h=3.5, kind="oros",
                            ir_fraction=0.22, release_start_h=1.0, label_duration_h=12.0),
    },
    "amphetamine": {
        "ir": Formulation("amphetamine", "ir", "Adderall (immediate release), d-amphetamine", 10.0,
                          tmax_h=3.0, half_life_h=10.4),
    },
    "lisdexamfetamine": {
        "capsule": Formulation("lisdexamfetamine", "capsule", "Vyvanse capsule (prodrug)", 50.0,
                               tmax_h=3.8, half_life_h=10.65, kind="prodrug",
                               prodrug_half_life_h=0.5, label_duration_h=14.0),
    },
    "atomoxetine": {
        "capsule": Formulation("atomoxetine", "capsule", "Strattera capsule", 40.0,
                               tmax_h=1.0, half_life_h=5.2),
    },
    "viloxazine": {
        "er": Formulation("viloxazine", "er", "Qelbree (extended release)", 200.0,
                          tmax_h=5.0, half_life_h=7.02),
    },
    "guanfacine": {
        "er": Formulation("guanfacine", "er", "Intuniv (extended release)", 1.0,
                          tmax_h=6.0, half_life_h=18.0),
        "ir": Formulation("guanfacine", "ir", "Guanfacine immediate release", 1.0,
                          tmax_h=3.0, half_life_h=16.0),
    },
    "clonidine": {
        "er": Formulation("clonidine", "er", "Clonidine extended-release tablet (Kapvay generic)", 0.1,
                          tmax_h=6.5, half_life_h=12.65),
        "ir": Formulation("clonidine", "ir", "Clonidine immediate release", 0.1,
                          tmax_h=2.07, half_life_h=12.57),
    },
    "bupropion": {
        "sr": Formulation("bupropion", "sr", "Wellbutrin SR", 150.0, tmax_h=3.0, half_life_h=21.0),
        "xl": Formulation("bupropion", "xl", "Wellbutrin XL", 150.0, tmax_h=5.0, half_life_h=21.0),
    },
    "modafinil": {
        "tablet": Formulation("modafinil", "tablet", "Provigil tablet", 200.0,
                              tmax_h=3.0, half_life_h=15.0),
    },
}

#: Reference formulation per medication: the first one listed. The Emax
#: function is normalised to this formulation's peak at its default dose.
DEFAULT_FORMULATION = {med: next(iter(forms)) for med, forms in FORMULATIONS.items()}

_DM = "DailyMed SPL, section 12.3 / Pharmacokinetics"
#: Every pharmacokinetic number used above, with where it came from.
#: status is one of: "label-full-text", "paper-full-text", "abstract",
#: "derived", "from-memory/unverified".
PROVENANCE = [
    {"drug": "methylphenidate/ir", "parameter": "Tmax", "value": "1.9 h",
     "source": f"Ritalin label ({_DM}; setid d6fb2750-cdab-4749-ba0d-7534840a5892): 'time to peak "
               "rate in children was 1.9 hours (0.3 to 4.4)'; adults 'on an average of 2 hours'",
     "status": "label-full-text"},
    {"drug": "methylphenidate/ir", "parameter": "half-life", "value": "3.0 h",
     "source": "Concerta label Table 7 (setid 1a88218c-5b18-4220-8f56-526de1a276cd): immediate-release "
               "methylphenidate t1/2 3.0 +/- 0.5 h. The Ritalin label section read gives no half-life.",
     "status": "label-full-text"},
    {"drug": "methylphenidate/oros", "parameter": "Tmax", "value": "6.8 h",
     "source": "Concerta label Table 7: Tmax 6.8 +/- 1.8 h after 18 mg; 'initial maximum at about "
               "1 hour, followed by gradual ascending concentrations over the next 5 to 9 hours'",
     "status": "label-full-text"},
    {"drug": "methylphenidate/oros", "parameter": "half-life", "value": "3.5 h",
     "source": "Concerta label Table 7: t1/2 3.5 +/- 0.4 h", "status": "label-full-text"},
    {"drug": "methylphenidate/oros", "parameter": "immediate-release overcoat fraction", "value": "0.22",
     "source": "Not stated in the Concerta label text read. Recalled figure for the OROS overcoat.",
     "status": "from-memory/unverified"},
    {"drug": "methylphenidate/oros", "parameter": "zero-order release start", "value": "1.0 h",
     "source": "Assumption motivated by the Concerta label's 'initial maximum at about 1 hour'; "
               "the label gives no release schedule.",
     "status": "from-memory/unverified"},
    {"drug": "methylphenidate/oros", "parameter": "zero-order release end", "value": "solved",
     "source": "Solved so that the simulated profile peaks at the label Tmax of 6.8 h",
     "status": "derived"},
    {"drug": "methylphenidate/oros", "parameter": "duration of effect", "value": "12 h",
     "source": "Concerta label, Clinical Studies: improvements 'maintained through 12 hours after dosing'",
     "status": "label-full-text"},
    {"drug": "methylphenidate/oros vs ir", "parameter": "Cmax", "value": "3.7 ng/mL (18 mg OROS); "
     "4.3 ng/mL (10 mg IR)",
     "source": "Concerta label Table 7; Ritalin label. Used only as an untuned cross-check.",
     "status": "label-full-text"},
    {"drug": "amphetamine/ir", "parameter": "Tmax", "value": "3.0 h",
     "source": "Adderall label (setid f22635fe-821d-4cde-aa12-419f8b53db81): 'approximately 3 hours "
               "post-dose for both d-amphetamine and l-amphetamine'",
     "status": "label-full-text"},
    {"drug": "amphetamine/ir", "parameter": "half-life", "value": "10.4 h",
     "source": "Adderall label: d-amphetamine t1/2 9.77 to 11 h; midpoint used. (l-amphetamine "
               "11.5 to 13.8 h is not modelled. Zenzedi dextroamphetamine label, setid "
               "d6394df5-f2c9-47eb-b57e-f3e9cfd94f84: Tmax ~3 h, t1/2 ~12 h.)",
     "status": "derived"},
    {"drug": "lisdexamfetamine/capsule", "parameter": "d-amphetamine Tmax", "value": "3.8 h",
     "source": "Vyvanse label (setid 704e4378-ca83-445c-8b45-3cfa51c1ecad): 3.8 h fasted in healthy "
               "adults (4.7 h after a high-fat meal); ~3.5 h in children. Ermer et al. 2016 "
               "(PMC4823324): mean Tmax 3.0-4.7 h across studies.",
     "status": "label-full-text"},
    {"drug": "lisdexamfetamine/capsule", "parameter": "d-amphetamine half-life", "value": "10.65 h",
     "source": "Vyvanse label: 10 to 11.3 h in healthy adults; midpoint used. Ermer 2016: 8.6-15.0 h.",
     "status": "derived"},
    {"drug": "lisdexamfetamine/capsule", "parameter": "prodrug half-life", "value": "0.5 h",
     "source": "Ermer, Pennick & Frick 2016, Clin Drug Investig 36:341-356 (PMC4823324): intact "
               "prodrug mean t1/2 0.4-0.9 h (Table 3: 0.50 h at 30 mg in children). Vyvanse label: "
               "'typically averaged less than one hour'.",
     "status": "paper-full-text"},
    {"drug": "lisdexamfetamine/capsule", "parameter": "prodrug Tmax", "value": "~1 h (check only)",
     "source": "Vyvanse label: 'approximately 1 hour'; Ermer 2016: 1.0-2.1 h. Not used to set "
               "parameters; compared with the simulated prodrug peak.",
     "status": "label-full-text"},
    {"drug": "lisdexamfetamine/capsule", "parameter": "duration of effect", "value": "14 h",
     "source": "Ermer 2016: efficacy 'at least 13 h post-dose in children and 14 h post-dose in "
               "adults' (last assessment in each study).",
     "status": "paper-full-text"},
    {"drug": "atomoxetine/capsule", "parameter": "Tmax; half-life", "value": "1.0 h; 5.2 h",
     "source": "Strattera label Table 9 (setid 309de576-c318-404a-bc15-660c2b1876fb), CYP2D6 "
               "non-poor metabolizers. Poor metabolizers: 2.5 h; 21.6 h (not modelled).",
     "status": "label-full-text"},
    {"drug": "viloxazine/er", "parameter": "Tmax; half-life", "value": "5.0 h; 7.02 h",
     "source": "Qelbree label (setid aedf408d-0f84-418d-9416-7c39ddb0d29a): median Tmax ~5 h "
               "(range 3-9) after 200 mg; half-life 7.02 +/- 4.74 h",
     "status": "label-full-text"},
    {"drug": "guanfacine/er", "parameter": "Tmax; half-life", "value": "6.0 h; 18 h",
     "source": "Intuniv label Table 15 (setid b972af81-3a37-40be-9fe1-3ddf59852528), adults, 1 mg: "
               "tmax median 6.0 h (4.0-8.0), t1/2 18 +/- 4 h. (~5 h in children and adolescents.)",
     "status": "label-full-text"},
    {"drug": "guanfacine/ir", "parameter": "Tmax; half-life", "value": "3.0 h; 16 h",
     "source": "Intuniv label Table 15, immediate-release guanfacine 1 mg: tmax 3.0 h (1.5-4.0), "
               "t1/2 16 +/- 3 h",
     "status": "label-full-text"},
    {"drug": "clonidine/er", "parameter": "Tmax; half-life", "value": "6.5 h; 12.65 h",
     "source": "Clonidine HCl extended-release tablets label, Table 7, fasted (setid "
               "0100c70d-7fde-46a1-8374-940550a27e43; generic of Kapvay). The Kapvay-branded label "
               "was not found on DailyMed.",
     "status": "label-full-text"},
    {"drug": "clonidine/ir", "parameter": "Tmax; half-life", "value": "2.07 h; 12.57 h",
     "source": "Same label, Table 7, immediate-release fasted",
     "status": "label-full-text"},
    {"drug": "bupropion/sr", "parameter": "Tmax", "value": "3.0 h",
     "source": "Wellbutrin SR label (setid cbc8c074-f080-4489-a5ae-207b5fadeba3): peak 'usually "
               "achieved within 3 hours'",
     "status": "label-full-text"},
    {"drug": "bupropion/xl", "parameter": "Tmax", "value": "5.0 h",
     "source": "Wellbutrin XL label (setid a435da9d-f6e8-4ddc-897d-8cd2bf777b21): median time to "
               "peak 'approximately 5 hours'",
     "status": "label-full-text"},
    {"drug": "bupropion/sr, xl", "parameter": "half-life", "value": "21 h",
     "source": "Wellbutrin XL label: mean elimination half-life 21 (+/- 9) h. Active metabolites "
               "(hydroxybupropion t1/2 ~20 h, peak ~7 h, ~7x parent Cmax) are not modelled.",
     "status": "label-full-text"},
    {"drug": "modafinil/tablet", "parameter": "Tmax", "value": "3.0 h",
     "source": "Provigil label (setid e16c26ad-7bc2-d155-3a5d-da83ad6492c8): peak at 2-4 hours; "
               "midpoint used",
     "status": "derived"},
    {"drug": "modafinil/tablet", "parameter": "half-life", "value": "15 h",
     "source": "Provigil label: 'effective elimination half-life of modafinil after multiple doses "
               "is about 15 hours'",
     "status": "label-full-text"},
    {"drug": "all", "parameter": "absorption rate constants ka", "value": "solved",
     "source": "Solved from label Tmax and half-life with the Bateman Tmax formula (for "
               "lisdexamfetamine: from the d-amphetamine Tmax given the prodrug half-life)",
     "status": "derived"},
    {"drug": "all", "parameter": "Emax EC50", "value": "1.0 x reference Cmax",
     "source": "Illustrative choice. Not fitted to any concentration-effect data.",
     "status": "from-memory/unverified"},
    {"drug": "all", "parameter": "default doses", "value": "see FORMULATIONS",
     "source": "Doses that appear in the label pharmacokinetic studies read (10 mg Ritalin, 18 mg "
               "Concerta, 10 mg Adderall, 50 mg Vyvanse, 200 mg Qelbree, 1 mg Intuniv, 0.1 mg "
               "clonidine, 150 mg bupropion, 200 mg modafinil); 40 mg atomoxetine is an arbitrary "
               "value inside the label's 10-120 mg proportional range. Only ratios to the "
               "reference dose of the same drug affect the model.",
     "status": "label-full-text"},
]


# ---------------------------------------------------------------------------
# Lookup and derived rate constants
# ---------------------------------------------------------------------------

def _medication_key(medication: Union[str, Medication]) -> str:
    if isinstance(medication, str):
        key = medication
    else:
        key = next((k for k, m in MEDICATIONS.items()
                    if m is not None and m.name == medication.name), None)
        if key is None:
            raise KeyError(f"No pharmacokinetics for medication {medication.name!r}")
    if key not in FORMULATIONS:
        raise KeyError(f"No pharmacokinetics for {key!r}. Options: {sorted(FORMULATIONS)}")
    return key


def get_formulation(medication: Union[str, Medication], formulation: Optional[str] = None) -> Formulation:
    key = _medication_key(medication)
    forms = FORMULATIONS[key]
    name = formulation or DEFAULT_FORMULATION[key]
    if name not in forms:
        raise KeyError(f"Unknown formulation {name!r} for {key}. Options: {sorted(forms)}")
    return forms[name]


def _numeric_peak(curve, horizon_h: float = 72.0, step_h: float = 0.002) -> tuple[float, float]:
    t = np.arange(0.0, horizon_h + step_h, step_h)
    c = curve(t)
    i = int(np.argmax(c))
    return float(t[i]), float(c[i])


@lru_cache(maxsize=None)
def rate_constants(medication: str, formulation: str) -> dict:
    """Derived rate constants (1/h) for a formulation. All are solved from the
    label Tmax and half-life; none is a published value."""
    f = FORMULATIONS[medication][formulation]
    ke = f.ke
    if f.kind == "bateman":
        return {"ka": absorption_rate_for_tmax(f.tmax_h, ke), "ke": ke}
    if f.kind == "prodrug":
        kc = LN2 / f.prodrug_half_life_h

        def miss(ka: float) -> float:
            peak, _ = _numeric_peak(lambda t: prodrug_chain(t, ka, kc, ke)[1], 24.0)
            return peak - f.tmax_h

        # ka must differ from kc and ke; search the branch between them.
        ka = float(brentq(miss, ke * 1.5, kc * 0.999, xtol=1e-4))
        return {"ka": ka, "k_conversion": kc, "ke": ke}
    if f.kind == "oros":
        ir = FORMULATIONS[medication]["ir"]
        ka = absorption_rate_for_tmax(ir.tmax_h, ir.ke)

        def miss(end_h: float) -> float:
            peak, _ = _numeric_peak(
                lambda t: _oros_curve(t, ka, ke, f.ir_fraction, f.release_start_h, end_h), 24.0)
            return peak - f.tmax_h

        end_h = float(brentq(miss, f.release_start_h + 0.5, f.tmax_h, xtol=1e-4))
        return {"ka": ka, "ke": ke, "release_end_h": end_h}
    raise ValueError(f"unknown formulation kind {f.kind!r}")


def _oros_curve(t, ka, ke, ir_fraction, start_h, end_h, dose=1.0):
    return (bateman(t, ka, ke, dose * ir_fraction)
            + zero_order_release(t, ka, ke, start_h, end_h, dose * (1.0 - ir_fraction)))


def concentration(
    medication: Union[str, Medication],
    hours_since_dose,
    formulation: Optional[str] = None,
    dose_mg: Optional[float] = None,
):
    """Plasma concentration of the active moiety (arbitrary units: mg per unit volume)."""
    f = get_formulation(medication, formulation)
    k = rate_constants(f.medication, f.key)
    dose = f.dose_mg if dose_mg is None else float(dose_mg)
    t = np.asarray(hours_since_dose, dtype=float)
    if f.kind == "bateman":
        c = bateman(t, k["ka"], k["ke"], dose)
    elif f.kind == "prodrug":
        c = prodrug_chain(t, k["ka"], k["k_conversion"], k["ke"], dose)[1]
    else:
        c = _oros_curve(t, k["ka"], k["ke"], f.ir_fraction, f.release_start_h, k["release_end_h"], dose)
    c = np.clip(c, 0.0, None)
    return float(c) if c.ndim == 0 else c


def prodrug_concentration(medication: Union[str, Medication], hours_since_dose,
                          formulation: Optional[str] = None, dose_mg: Optional[float] = None):
    """Concentration of the intact prodrug (lisdexamfetamine only)."""
    f = get_formulation(medication, formulation)
    if f.kind != "prodrug":
        raise ValueError(f"{f.medication}/{f.key} is not a prodrug formulation")
    k = rate_constants(f.medication, f.key)
    dose = f.dose_mg if dose_mg is None else float(dose_mg)
    return prodrug_chain(hours_since_dose, k["ka"], k["k_conversion"], k["ke"], dose)[0]


@lru_cache(maxsize=None)
def peak(medication: str, formulation: Optional[str] = None) -> tuple[float, float]:
    """(Tmax in h, Cmax) of a formulation at its default dose, found numerically."""
    key = _medication_key(medication)
    return _numeric_peak(lambda t: concentration(key, t, formulation))


def reference_cmax(medication: Union[str, Medication]) -> float:
    """Peak concentration of the drug's reference formulation at its default dose."""
    return peak(_medication_key(medication), None)[1]


# ---------------------------------------------------------------------------
# Concentration -> effect -> phenotype
# ---------------------------------------------------------------------------

def emax_effect(relative_concentration, ec50_rel: float = EC50_REL):
    """Saturating effect of concentration, normalised to 1 at the reference peak.

    ``E(c) = (1 + ec50) * c / (ec50 + c)`` with ``c`` in units of the reference
    Cmax. E(0) = 0, E(1) = 1, and E saturates at ``1 + ec50``. Illustrative.
    """
    c = np.clip(np.asarray(relative_concentration, dtype=float), 0.0, None)
    e = (1.0 + ec50_rel) * c / (ec50_rel + c)
    return float(e) if e.ndim == 0 else e


def effect_at(
    medication: Union[str, Medication],
    hours_since_dose,
    formulation: Optional[str] = None,
    dose_mg: Optional[float] = None,
):
    """Fraction of the static ``Medication`` deltas in force at a time after one dose."""
    c = concentration(medication, hours_since_dose, formulation, dose_mg)
    return emax_effect(np.asarray(c) / reference_cmax(medication))


def scaled_medication(medication: Medication, effect: float) -> Medication:
    """Copy of ``medication`` with every ``d_*`` delta multiplied by ``effect``."""
    scaled = {f.name: getattr(medication, f.name) * effect
              for f in fields(medication) if f.name.startswith("d_")}
    return replace(medication, **scaled)


def phenotype_at(
    phenotype: Phenotype,
    medication: Union[str, Medication, None],
    hours_since_dose: float,
    formulation: Optional[str] = None,
    dose_mg: Optional[float] = None,
) -> Phenotype:
    """``phenotype`` as it would be ``hours_since_dose`` after a single oral dose.

    Before the dose, with no medication, or once the effect has decayed to a
    negligible level, the phenotype is returned unchanged (the same object).
    """
    if medication is None or medication == "none":
        return phenotype
    key = _medication_key(medication)
    med = MEDICATIONS[key] if isinstance(medication, str) else medication
    effect = float(effect_at(key, float(hours_since_dose), formulation, dose_mg))
    if effect < NEGLIGIBLE_EFFECT:
        return phenotype
    return phenotype.with_medication(scaled_medication(med, effect))


# ---------------------------------------------------------------------------
# Summaries used by the validation script
# ---------------------------------------------------------------------------

def time_above(values: np.ndarray, t: np.ndarray, threshold: float) -> dict:
    """First and last grid time at which ``values`` exceeds ``threshold``."""
    above = np.nonzero(values > threshold)[0]
    if above.size == 0:
        return {"onset_h": None, "offset_h": None, "duration_h": 0.0}
    on, off = float(t[above[0]]), float(t[above[-1]])
    return {"onset_h": on, "offset_h": off, "duration_h": off - on}


def profile_summary(medication: str, formulation: Optional[str] = None,
                    horizon_h: float = 72.0, step_h: float = 0.01) -> dict:
    """Tmax, and how long concentration and effect stay above half of their peak.

    Durations are censored at ``horizon_h``.
    """
    f = get_formulation(medication, formulation)
    t = np.arange(0.0, horizon_h + step_h, step_h)
    c = concentration(medication, t, f.key)
    e = effect_at(medication, t, f.key)
    return {
        "medication": f.medication, "formulation": f.key, "label": f.label, "dose_mg": f.dose_mg,
        "label_tmax_h": f.tmax_h, "label_half_life_h": f.half_life_h,
        "simulated_tmax_h": float(t[int(np.argmax(c))]),
        "cmax_relative_to_reference": float(c.max() / reference_cmax(medication)),
        "peak_effect": float(e.max()),
        "concentration_above_half_peak": time_above(c, t, 0.5 * float(c.max())),
        "effect_above_half_peak": time_above(e, t, 0.5 * float(e.max())),
        "effect_above_0.5": time_above(e, t, 0.5),
        "label_duration_h": f.label_duration_h,
        "rate_constants_per_h": dict(rate_constants(f.medication, f.key)),
    }
