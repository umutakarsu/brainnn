"""The IC-LEM in-silico experiment: calibration on sham data, then paired comparisons.

Design
------
1. **Calibration** uses sham runs only, on seeds that are not reused for
   evaluation.  It fixes the target band (central 95% of the smoothed PN rate in
   the healthy regime), the biomarker thresholds, and the artifact scale.
2. **Controller settings follow fixed rules** from those calibration numbers
   (see ``make_controller``); they are not adjusted after looking at outcomes.
3. **Evaluation**: for each seed the pathological circuit is run under sham,
   each closed-loop controller, and for each controller two controls that
   deliver the same energy:
   * ``<name>_continuous``  constant amplitude equal to the RMS of the
     closed-loop amplitude (same sum of I^2);
   * ``<name>_yoked``       the closed-loop amplitude trace replayed with a
     circular time shift: identical duty, charge, energy and switch count, but
     no contingency on the brain state (random intermittent stimulation).
   The network, noise seed and episode schedule are identical within a seed.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import circuit as C
from . import control as K
from . import field as F

HEALTHY = {"topdown_scale": 1.0, "episode_ge": 2.0}
PATHOLOGICAL = {"topdown_scale": 0.25, "episode_ge": 5.0}
CONTROLLERS = ("onoff", "dual", "pi", "pi_log")  # pi_log was added post hoc, see make_controller
ARTIFACT_TO_LFP_SD = 100.0  # artifact at full amplitude, in units of the healthy LFP s.d. (chosen)
RECRUIT_FRACTION = 0.5      # full amplitude statically recruits this fraction of the target (chosen)
RAMP_TIME_S = 0.25          # dual-threshold ramp, zero to full amplitude (chosen)
PI_INTEGRAL_TIME_S = 0.5    # ki = kp / this (chosen)


def max_amplitude(p: C.CircuitParams, seed: int) -> float:
    """Full-scale amplitude (uA) for this seed's geometry: recruits half of IL at rest."""
    geom = C.make_geometry(p, np.random.default_rng(seed))
    return C.selectivity_table(p, geom, RECRUIT_FRACTION)["steered"]["amplitude_ua"]


def calibrate(seeds, duration_s: float, base: C.CircuitParams | None = None) -> dict:
    """Sham-only calibration.  Returns the target band, thresholds and artifact gain."""
    base = base or C.CircuitParams()
    pooled = {"healthy": {"pn": [], "bio": [], "lfp": []}, "pathological": {"pn": [], "bio": [], "lfp": []}}
    for name, regime in (("healthy", HEALTHY), ("pathological", PATHOLOGICAL)):
        p = replace(base, **regime)
        for seed in seeds:
            r = C.run_condition(p, seed, duration_s)
            start = int(r.warmup_s * p.fs_sense)
            pooled[name]["pn"].append(C.population_rate(r, "PN")[start:])
            pooled[name]["bio"].append(r.biomarker[start:])
            pooled[name]["lfp"].append(r.lfp[start:])
    cat = {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in pooled.items()}
    upper = float(np.percentile(cat["healthy"]["bio"], 97.5))
    lfp_sd = float(cat["healthy"]["lfp"].std())
    i_max = float(np.mean([max_amplitude(base, s) for s in seeds]))
    return {
        "calibration_seeds": list(seeds),
        "target_band_hz": [float(x) for x in np.percentile(cat["healthy"]["pn"], [2.5, 97.5])],
        "biomarker_upper": upper,
        "biomarker_lower": upper / 2.0,
        "biomarker_pathological_p95": float(np.percentile(cat["pathological"]["bio"], 95)),
        "healthy_lfp_sd": lfp_sd,
        "artifact_gain": ARTIFACT_TO_LFP_SD * lfp_sd / i_max,
        "corr_biomarker_pn_rate_pathological": float(
            np.corrcoef(cat["pathological"]["bio"], cat["pathological"]["pn"])[0, 1]),
        "healthy_pn_rate_hz": float(cat["healthy"]["pn"].mean()),
        "pathological_pn_rate_hz": float(cat["pathological"]["pn"].mean()),
    }


def make_controller(name: str, cal: dict, i_max: float, tick_s: float):
    """Closed-loop controllers with settings derived by rule from the calibration."""
    upper, lower = cal["biomarker_upper"], cal["biomarker_lower"]
    if name == "onoff":
        return K.OnOffController(upper, i_max)
    if name == "dual":
        return K.DualThresholdController(lower, upper, i_max, RAMP_TIME_S, tick_s)
    if name == "pi":
        kp = i_max / (cal["biomarker_pathological_p95"] - upper)
        return K.PIController(upper, kp, kp / PI_INTEGRAL_TIME_S, i_max, tick_s)
    if name == "pi_log":
        # Post hoc: added after a 2-seed smoke test showed the raw-power PI staying on between
        # episodes (integrator wind-up on a skewed biomarker).  Same gain rule, log10 error.
        kp = i_max / float(np.log10(cal["biomarker_pathological_p95"] / upper))
        return K.PIController(upper, kp, kp / PI_INTEGRAL_TIME_S, i_max, tick_s, log=True)
    raise ValueError(name)


def run_seed(seed: int, duration_s: float, cal: dict, base: C.CircuitParams | None = None,
             controllers=CONTROLLERS, warmup_s: float = 1.0) -> dict:
    """All conditions for one seed.  Returns {condition: metrics}."""
    base = base or C.CircuitParams()
    p = replace(base, artifact_gain=cal["artifact_gain"], **PATHOLOGICAL)
    band = tuple(cal["target_band_hz"])
    tick_s = p.control_tick_ms / 1000.0
    i_max = max_amplitude(p, seed)
    out = {"healthy": C.analyse(C.run_condition(replace(base, **HEALTHY), seed, duration_s, warmup_s=warmup_s), band),
           "sham": C.analyse(C.run_condition(p, seed, duration_s, warmup_s=warmup_s), band)}
    rng = np.random.default_rng(seed + 7919)
    for name in controllers:
        res = C.run_condition(p, seed, duration_s, make_controller(name, cal, i_max, tick_s), warmup_s)
        out[name] = C.analyse(res, band)
        trace = res.amplitude[int(round(warmup_s / tick_s)):]
        rms = K.energy_matched_amplitude(trace)
        out[f"{name}_continuous"] = C.analyse(
            C.run_condition(p, seed, duration_s, K.ConstantController(rms), warmup_s), band)
        shift = int(rng.integers(len(trace) // 5, 4 * len(trace) // 5))
        out[f"{name}_yoked"] = C.analyse(
            C.run_condition(p, seed, duration_s, K.ReplayController(trace, shift), warmup_s), band)
    return out


def run_ablation_seed(seed: int, duration_s: float, cal: dict, base: C.CircuitParams | None = None) -> dict:
    """On/off controller with the artifact left on the sensing channel (no blanking)."""
    base = base or C.CircuitParams()
    p = replace(base, artifact_gain=cal["artifact_gain"], artifact_blanking=False, **PATHOLOGICAL)
    tick_s = p.control_tick_ms / 1000.0
    ctrl = make_controller("onoff", cal, max_amplitude(p, seed), tick_s)
    return C.analyse(C.run_condition(p, seed, duration_s, ctrl), tuple(cal["target_band_hz"]))


# ───────────────────────────── statistics ─────────────────────────────

def mean_ci(x, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean and 95% percentile-bootstrap confidence interval over seeds."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(x))}


def summarise(per_seed: list[dict]) -> dict:
    """Per-condition means with CIs, and paired differences of each controller against its controls."""
    conditions = list(per_seed[0].keys())
    metrics = list(per_seed[0][conditions[0]].keys())
    summary = {c: {m: mean_ci([s[c][m] for s in per_seed]) for m in metrics} for c in conditions}
    paired = {}
    for name in CONTROLLERS:
        if name not in per_seed[0]:
            continue
        for ref in ("sham", f"{name}_continuous", f"{name}_yoked"):
            paired[f"{name} - {ref}"] = {
                m: mean_ci([s[name][m] - s[ref][m] for s in per_seed])
                for m in ("time_in_band", "time_above_band", "time_below_band", "pn_rate_episode_hz",
                          "energy_uj_per_s")
            }
    return {"conditions": summary, "paired_differences": paired}


# ───────────────────────────── field-only analyses ─────────────────────────────

def selectivity_over_seeds(seeds, base: C.CircuitParams | None = None) -> dict:
    """Static selectivity of each contact pattern across geometry seeds."""
    base = base or C.CircuitParams()
    rows: dict[str, dict[str, list]] = {}
    for seed in seeds:
        geom = C.make_geometry(base, np.random.default_rng(seed))
        for name, s in C.selectivity_table(base, geom, RECRUIT_FRACTION).items():
            d = rows.setdefault(name, {"amplitude_ua": [], "off_target": [], "energy_per_pulse_uj": []})
            for k in d:
                d[k].append(s[k])
    return {name: {k: mean_ci(v) for k, v in d.items()} for name, d in rows.items()}


def flat_array_profile(sigma: float = F.TISSUE_SIGMA) -> dict:
    """The original four-corner 'phased array': potential along y = 0 is nearly flat."""
    contacts = [(-3, -3, 0), (3, -3, 0), (-3, 3, 0), (3, 3, 0)]
    x = np.linspace(-2, 2, 81)
    v = F.potential(np.column_stack([x, np.zeros_like(x), np.zeros_like(x)]), contacts, np.ones(4), sigma)
    return {"min_over_max_within_2mm": float(v.min() / v.max())}


def ti_focality(sigma: float = F.TISSUE_SIGMA) -> dict:
    """Temporal interference versus a single pair, for electrodes 10 mm apart around a deep target.

    Two pairs on opposite sides (x = -5 and x = +5 mm), each oriented along y.
    Reports where the envelope modulation and the single-pair field peak along
    the x axis between the pairs, and the width of the envelope peak.
    """
    pair_a = np.array([(-5.0, -3.0, 0.0), (-5.0, 3.0, 0.0)])
    pair_b = np.array([(5.0, -3.0, 0.0), (5.0, 3.0, 0.0)])
    x = np.linspace(-4.5, 4.5, 181)
    pts = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    n = (0.0, 1.0, 0.0)
    env = F.ti_envelope(pts, pair_a, pair_b, 1000.0, 1000.0, n, sigma)
    single = np.abs(F.lead_field_gradient(pts, pair_a, np.broadcast_to(n, pts.shape), sigma)
                    @ np.array([1000.0, -1000.0]))
    above = x[env >= env.max() / 2]
    return {
        "envelope_peak_x_mm": float(x[np.argmax(env)]),
        "envelope_peak_mv_per_mm": float(env.max()),
        "envelope_fwhm_mm": float(above.max() - above.min()),
        "single_pair_peak_x_mm": float(x[np.argmax(single)]),
        "single_pair_field_at_target_mv_per_mm": float(single[len(x) // 2]),
        "single_pair_field_max_mv_per_mm": float(single.max()),
    }
