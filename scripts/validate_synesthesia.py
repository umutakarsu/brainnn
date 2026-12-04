"""Validate the grapheme-colour synesthesia model against the Synesthesia Battery
and the Witthoft, Winawer & Eagleman (2015) dataset.

Simulated people differ in three mechanism knobs (pruning failure, feedback
gain, initial wiring density). For each regime the script measures

  (i)   Battery consistency score (3 picks per letter, cutoff 1.0)
  (ii)  a Stroop-like colour-naming congruency effect and the Battery's speeded
        match / no-match accuracy
  (iii) population letter-colour regularities with and without coloured-letter
        exposure (magnet set, colour-word initials)
  (iv)  idiosyncrasy: colour distance between people vs within a person

and compares with the real data where a real number exists. Every block of the
output JSON carries a ``provenance`` note saying whether the result is built in
by the training signal, set by hand-chosen parameters, or emergent.

The dataset is read from $BRAINNN_SYNESTHESIA_DATA (or data/synesthesia/
witthoft2015 under the repo); without it the real-data comparisons are skipped.

Writes checkpoints/synesthesia_validation.json.

Run:
    python scripts/validate_synesthesia.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brainnn.synesthesia import grapheme_color as G  # noqa: E402
from brainnn.synesthesia import witthoft as W  # noqa: E402
from brainnn.synesthesia.battery import SYNESTHETE_CUTOFF, consistency_score  # noqa: E402

N_PER_REGIME = 200
N_SWEEP = 60
N_EXPOSURE = 200
SYN_REGIMES = ["pruning_failure", "disinhibition", "hyperconnectivity"]

# Numbers taken from the papers, not recomputed here (see provenance in the JSON).
LITERATURE = {
    "battery_cutoff": 1.0,
    "battery_controls_typical_score": 2.0,
    "battery_uniform_random_score": 3.0,
    "witthoft_median_consistency": 0.676,
    "witthoft_median_speeded_congruency_accuracy": 0.9032,
    "eagleman2007_speeded_accuracy_synesthetes": 0.94,
    "eagleman2007_speeded_accuracy_controls": 0.67,
    "witthoft_n": 6588,
    "witthoft_magnet_synesthetes": 400,
    "provenance": (
        "Eagleman et al. 2007 (PMC4118597) and Witthoft et al. 2015 (PLoS ONE "
        "10.1371/journal.pone.0118996) full texts, read through an automated page "
        "summariser; n and the magnet count were also recomputed from the Zenodo data."
    ),
}

# Colour-word initials: a hypothesis about exposure, not derived from the dataset.
COLOR_WORD_INITIALS = {"B": "blue", "G": "green", "R": "red", "Y": "yellow",
                       "O": "orange", "P": "purple", "W": "white"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def summarize(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "median": float(np.median(x)),
            "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90))}


def category_units(colors: G.ColorLayer, grid) -> np.ndarray:
    """Colour category of every colour unit's preferred colour."""
    return W.label_rgb(colors.preferred.numpy(), grid)


def exposure_rgb(names: list[str | None], colors: G.ColorLayer, grid) -> np.ndarray:
    """(26, 3) RGB for named colours, snapped to a colour unit carrying that label."""
    unit_cat = category_units(colors, grid)
    pref = colors.preferred.numpy()
    out = np.full((26, 3), np.nan)
    for i, name in enumerate(names):
        if name is None:
            continue
        cat = W.COLOR_NAMES.index(name)
        cand = np.flatnonzero(unit_cat == cat)
        if len(cand) == 0:
            raise RuntimeError(f"no colour unit is labelled {name}")
        d = np.abs(pref[cand] - W.CATEGORY_RGB[cat]).sum(-1)
        out[i] = pref[cand[d.argmin()]]
    return out


def simulate(pool, params, seeds, exposure_for=None, grid=None) -> dict:
    """Develop one person per seed and run every task on them."""
    rec = {k: [] for k in ["score", "retest", "stroop", "stroop_acc_cost", "speeded_acc",
                           "palette", "labels", "density"]}
    for seed in seeds:
        m = G.GraphemeColorModel(pool, params, seed=int(seed))
        m.develop(exposure_for(seed) if exposure_for else None)
        picks = m.pick_colors()
        palette = picks.mean(1)
        second = m.pick_colors().mean(1)
        trials = m.congruency_trials(palette)
        st = G.stroop_effect(trials)
        rec["score"].append(float(consistency_score(picks)))
        rec["retest"].append(float(np.abs(palette - second).sum(-1).mean()))
        rec["stroop"].append(st["rt_effect"])
        rec["stroop_acc_cost"].append(st["acc_congruent"] - st["acc_incongruent"])
        rec["speeded_acc"].append(G.speeded_congruency_accuracy(trials))
        rec["palette"].append(palette)
        # category of the letter's typical (noise-free) concurrent
        winner = m.concurrent_drive(torch.arange(26), noisy=False).argmax(-1)
        rec["labels"].append(W.label_rgb(m.colors.preferred[winner].numpy(), grid))
        rec["density"].append(m.lateral.density)
    return {k: np.array(v) for k, v in rec.items()}


def between_person_distance(palettes: np.ndarray, rng, n_pairs: int = 20000) -> float:
    """Mean city-block RGB distance between two different people's colour for the same letter."""
    n = palettes.shape[0]
    a, b = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    keep = a != b
    d = np.abs(palettes[a[keep]] - palettes[b[keep]]).sum(-1)
    return float(np.nanmean(d))


def same_category_matrix(labels: np.ndarray) -> np.ndarray:
    """(26, 26) share of people giving two letters the same colour category."""
    out = np.full((26, 26), np.nan)
    valid = labels != W.NO_COLOR
    for i in range(26):
        for j in range(26):
            both = valid[:, i] & valid[:, j]
            if both.sum():
                out[i, j] = (labels[both, i] == labels[both, j]).mean()
    return out


def mantel(a: np.ndarray, b: np.ndarray, rng, n_perm: int = 5000) -> dict:
    """Spearman correlation of two letter-pair matrices with a letter-permutation p-value."""
    iu = np.triu_indices(26, 1)
    r = stats.spearmanr(a[iu], b[iu]).statistic
    null = np.empty(n_perm)
    for k in range(n_perm):
        p = rng.permutation(26)
        null[k] = stats.spearmanr(a[np.ix_(p, p)][iu], b[iu]).statistic
    return {"spearman_r": float(r), "p_permutation": float((np.sum(null >= r) + 1) / (n_perm + 1)),
            "n_pairs": int(len(iu[0]))}


def letter_similarity(pool, model_labels, data, rng, n_perm: int = 5000) -> dict:
    """Do letter pairs that share a colour in the model share one in real synesthetes?"""
    not_magnet = W.magnet_matches(data.labels) < W.MAGNET_MATCH_CRITERION
    real_same = same_category_matrix(data.labels[not_magnet])
    proto = pool.mean(1)
    proto = proto / proto.norm(dim=-1, keepdim=True)
    code_sim = (proto @ proto.T).numpy()
    glyphs = G.render_glyphs().flatten(1)
    glyphs = glyphs / glyphs.norm(dim=-1, keepdim=True)
    pixel_sim = (glyphs @ glyphs.T).numpy()
    model_same = same_category_matrix(model_labels)
    iu = np.triu_indices(26, 1)
    top = np.argsort(-model_same[iu])[:8]
    return {
        "provenance": (
            "EMERGENT, not trained: no colours are shown in these simulations. Tests "
            "whether letter pairs that the model gives the same colour (because their "
            "glyph codes are similar) are the pairs real synesthetes give the same "
            "colour category. Real subjects with >=10 magnet matches excluded. "
            "p-values permute letter identities (Mantel test, one-sided)."),
        "model_vs_real": mantel(model_same, real_same, rng, n_perm),
        "encoder_code_similarity_vs_real": mantel(code_sim, real_same, rng, n_perm),
        "pixel_overlap_vs_real": mantel(pixel_sim, real_same, rng, n_perm),
        "model_vs_encoder_code_similarity": mantel(model_same, code_sim, rng, n_perm),
        "model_top_pairs": [
            {"pair": W.LETTERS[iu[0][k]] + W.LETTERS[iu[1][k]],
             "model_same_share": float(model_same[iu][k]),
             "real_same_share": float(real_same[iu][k])} for k in top],
        "real_same_share_mean": float(np.nanmean(real_same[iu])),
        "model_same_share_mean": float(np.nanmean(model_same[iu])),
    }


def regime_summary(rec: dict, rng) -> dict:
    stroop = rec["stroop"]
    within_pick = rec["score"] / 3.0  # mean city-block distance between two picks of a letter
    between = between_person_distance(rec["palette"], rng)
    return {
        "n": int(len(stroop)),
        "consistency_score": summarize(rec["score"]),
        "fraction_below_cutoff": float((rec["score"] < SYNESTHETE_CUTOFF).mean()),
        "speeded_congruency_accuracy": summarize(rec["speeded_acc"]),
        "stroop_rt_effect_s": summarize(stroop),
        "stroop_fraction_positive": float((stroop > 0).mean()),
        "stroop_cohens_dz": float(stroop.mean() / stroop.std(ddof=1)),
        "stroop_accuracy_cost": float(rec["stroop_acc_cost"].mean()),
        "adult_wiring_density": float(rec["density"].mean()),
        "within_person_pick_distance": float(within_pick.mean()),
        "within_person_retest_palette_distance": float(rec["retest"].mean()),
        "between_person_palette_distance": between,
        "between_over_within": float(between / max(rec["retest"].mean(), 1e-9)),
        "distinct_categories_per_person": float(
            np.mean([len(set(row.tolist())) for row in rec["labels"]])),
        "mean_modal_share_per_letter": float(
            W.letter_color_frequencies(rec["labels"])[:, :11].max(1).mean()),
    }


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #

def real_data_summary(data: W.WitthoftData, rng) -> dict:
    labels = data.labels
    matches = W.magnet_matches(labels)
    freq = W.letter_color_frequencies(labels)
    complete = (labels != W.NO_COLOR).all(1)
    modal = freq[:, :11].argmax(1)
    return {
        "provenance": "recomputed here from the Zenodo archive (EaglemanColoredAlphabets.mat)",
        "n_subjects": int(data.n_subjects),
        "n_with_all_26_letters": int(complete.sum()),
        "fraction_letters_without_color": float((labels == W.NO_COLOR).mean()),
        "magnet_matches_ge10": int((matches >= W.MAGNET_MATCH_CRITERION).sum()),
        "magnet_matches_ge10_fraction": float((matches >= W.MAGNET_MATCH_CRITERION).mean()),
        "magnet_matches_mean": float(matches.mean()),
        "magnet_matches_mean_among_ge10": float(matches[matches >= 10].mean()),
        "magnet_matches_histogram": np.bincount(matches, minlength=27).tolist(),
        "modal_color_per_letter": {
            W.LETTERS[i]: {"color": W.COLOR_NAMES[modal[i]], "share": float(freq[i, modal[i]])}
            for i in range(26)},
        "mean_modal_share_per_letter": float(freq[:, :11].max(1).mean()),
        "between_person_palette_distance": between_person_distance(data.rgb, rng, 200000),
        "distinct_categories_per_person": float(
            np.mean([len(set(row.tolist())) for row in labels[complete]])),
        "color_word_initial_shares": {
            letter: float(freq[W.LETTERS.index(letter), W.COLOR_NAMES.index(name)])
            for letter, name in COLOR_WORD_INITIALS.items()},
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    data = W.load_witthoft()
    grid = data.label_grid if data is not None else None
    if data is None:
        print("Witthoft dataset not found - real-data comparisons skipped.")

    enc, enc_acc = G.train_grapheme_encoder(seed=0)
    pool = G.grapheme_code_pool(enc)
    colors = G.ColorLayer()
    print(f"letter encoder accuracy on noisy glyphs: {enc_acc:.3f}")

    out: dict = {
        "literature": LITERATURE,
        "model": {
            "letter_encoder_accuracy": enc_acc,
            "grapheme_code_dim": int(pool.shape[-1]),
            "n_color_units": colors.n_units,
            "regimes": {k: asdict(v) for k, v in G.REGIMES.items()},
            "provenance": (
                "All parameter values are hand-set. They were adjusted once during "
                "development (noise level, code dimension, control point) while watching "
                "the consistency score; they were not fitted to the dataset."),
        },
    }
    if data is not None:
        out["real_data"] = real_data_summary(data, rng)

    # ---- (i), (ii), (iv): regimes without any coloured-letter exposure ------- #
    seeds = np.arange(N_PER_REGIME)
    recs = {name: simulate(pool, G.REGIMES[name], seeds + 10_000 * k, grid=grid)
            for k, name in enumerate(G.REGIMES)}
    out["regimes_no_exposure"] = {name: regime_summary(r, rng) for name, r in recs.items()}
    out["regimes_no_exposure"]["provenance"] = (
        "No letter-colour pairs are shown, so the mapping is not built in. Whether a "
        "regime falls below the cutoff depends on hand-set noise and knob values (see "
        "sweeps). Emergent: a stable mapping forms at all from random initial weights; "
        "it differs between people; the Stroop sign and speeded accuracy follow from it; "
        "the mechanisms differ. The Stroop sign is close to guaranteed by an excitatory "
        "letter->colour connection.")
    print(f"\n{'regime':18s} {'score':>6s} {'<1.0':>5s} {'speeded':>8s} {'stroop ms':>10s} "
          f"{'within':>7s} {'between':>8s} {'cats':>5s}")
    for name in G.REGIMES:
        s = out["regimes_no_exposure"][name]
        print(f"{name:18s} {s['consistency_score']['median']:6.2f} "
              f"{s['fraction_below_cutoff']:5.2f} {s['speeded_congruency_accuracy']['mean']:8.2f} "
              f"{1000 * s['stroop_rt_effect_s']['mean']:10.0f} "
              f"{s['within_person_retest_palette_distance']:7.2f} "
              f"{s['between_person_palette_distance']:8.2f} "
              f"{s['distinct_categories_per_person']:5.1f}")

    # ---- mechanism dose-response sweeps -------------------------------------- #
    sweeps = {
        "pruning_failure_rate": [0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],
        "feedback_gain": [1, 2, 4, 8, 16, 32, 64],
        "initial_density": [0.05, 0.1, 0.25, 0.5, 0.75, 1.0],
    }
    out["sweeps_from_control"] = {"provenance": (
        "One knob varied from the control point, others fixed. Emergent: the shape "
        "and ceiling of each curve.")}
    for knob, values in sweeps.items():
        rows = []
        for v in values:
            r = simulate(pool, G.regime("control", **{knob: v}), np.arange(N_SWEEP) + 50_000,
                         grid=grid)
            rows.append({"value": v, "median_score": float(np.median(r["score"])),
                         "fraction_below_cutoff": float((r["score"] < 1).mean()),
                         "speeded_accuracy": float(r["speeded_acc"].mean()),
                         "stroop_rt_effect_s": float(r["stroop"].mean())})
        out["sweeps_from_control"][knob] = rows
        print(f"\nsweep {knob}: " + "  ".join(
            f"{r['value']}:{r['median_score']:.2f}/{r['fraction_below_cutoff']:.2f}" for r in rows))

    # Hebbian learning switched off: wiring and gain alone.
    r = simulate(pool, G.regime("pruning_failure", hebbian=False), np.arange(N_SWEEP) + 60_000,
                 grid=grid)
    out["no_hebbian_learning"] = {
        "regime": "pruning_failure with hebbian=False",
        "median_score": float(np.median(r["score"])),
        "fraction_below_cutoff": float((r["score"] < 1).mean()),
        "provenance": "Ablation: random initial weights, never trained.",
    }
    print(f"\nno Hebbian learning (pruning_failure wiring): median score "
          f"{out['no_hebbian_learning']['median_score']:.2f}")

    # ---- (iii) exposure: magnet set ------------------------------------------ #
    magnet_names = [W.COLOR_NAMES[c] for c in W.MAGNET_LABELS]
    magnet_rgb = exposure_rgb(magnet_names, colors, grid)
    out["magnet_exposure"] = {"provenance": (
        "BUILT IN: these people are shown the magnet colours during Hebbian learning, "
        "so matching the magnet set is the training signal coming back out. Only the "
        "dose needed, the non-expression in controls and the unexposed baseline are "
        "informative."), "dose_response": []}
    for name in ["pruning_failure", "control"]:
        for frac in [0.0, 0.02, 0.05, 0.1, 0.2, 0.5]:
            ex = G.Exposure(magnet_rgb, fraction=frac) if frac > 0 else None
            r = simulate(pool, G.REGIMES[name], np.arange(N_SWEEP) + 70_000,
                         exposure_for=(lambda s, ex=ex: ex), grid=grid)
            mm = W.magnet_matches(r["labels"])
            out["magnet_exposure"]["dose_response"].append({
                "regime": name, "paired_fraction": frac,
                "mean_magnet_matches": float(mm.mean()),
                "fraction_ge10_matches": float((mm >= 10).mean()),
                "median_score": float(np.median(r["score"])),
                "fraction_below_cutoff": float((r["score"] < 1).mean())})
            print(f"magnet exposure {name:16s} fraction {frac:4.2f}: matches {mm.mean():5.1f}/26, "
                  f">=10 in {100 * (mm >= 10).mean():3.0f}%, median score {np.median(r['score']):.2f}")

    # ---- (iii) population with the real magnet prevalence + colour-word initials #
    word_names = [COLOR_WORD_INITIALS.get(letter) for letter in W.LETTERS]
    word_rgb = exposure_rgb(word_names, colors, grid)
    mixed_names = [w if w is not None else m for w, m in zip(word_names, magnet_names)]
    mixed_rgb = exposure_rgb(mixed_names, colors, grid)
    p_magnet = LITERATURE["witthoft_magnet_synesthetes"] / LITERATURE["witthoft_n"]
    pop_rng = np.random.default_rng(1)
    had_magnets = pop_rng.random(4 * N_EXPOSURE) < p_magnet
    had_words = pop_rng.random(4 * N_EXPOSURE) < 0.5

    def exposure_for(seed):
        i = int(seed) - 80_000
        if had_magnets[i] and had_words[i]:
            return G.Exposure(mixed_rgb, fraction=0.2)
        if had_magnets[i]:
            return G.Exposure(magnet_rgb, fraction=0.2)
        if had_words[i]:
            return G.Exposure(word_rgb, fraction=0.2)
        return None

    r = simulate(pool, G.REGIMES["pruning_failure"], np.arange(4 * N_EXPOSURE) + 80_000,
                 exposure_for=exposure_for, grid=grid)
    mm = W.magnet_matches(r["labels"])
    freq = W.letter_color_frequencies(r["labels"])
    modal = freq[:, :11].argmax(1)
    block = {
        "provenance": (
            "BUILT IN for the 7 colour-word letters and for magnet-exposed people. "
            "Exposure assumptions (hypotheses, not fitted): magnet set for the real "
            "prevalence 400/6588 of people; colour-word initials (B blue, G green, R red, "
            "Y yellow, O orange, P purple, W white) for an arbitrary 50% of people; "
            "paired fraction 0.2. Everything else in the table is unexplained by design."),
        "n": int(len(mm)),
        "fraction_exposed_to_magnets": float(had_magnets.mean()),
        "fraction_ge10_magnet_matches": float((mm >= 10).mean()),
        "mean_magnet_matches": float(mm.mean()),
        "mean_magnet_matches_among_exposed": float(mm[had_magnets].mean()) if had_magnets.any() else None,
        "mean_magnet_matches_among_unexposed": float(mm[~had_magnets].mean()),
        "modal_color_per_letter": {
            W.LETTERS[i]: {"color": W.COLOR_NAMES[modal[i]], "share": float(freq[i, modal[i]])}
            for i in range(26)},
        "color_word_initial_shares": {
            letter: float(freq[W.LETTERS.index(letter), W.COLOR_NAMES.index(name)])
            for letter, name in COLOR_WORD_INITIALS.items()},
    }
    if data is not None:
        real_freq = W.letter_color_frequencies(data.labels)
        real_modal = real_freq[:, :11].argmax(1)
        same = modal == real_modal
        block["letters_with_real_modal_color"] = [W.LETTERS[i] for i in np.flatnonzero(same)]
        block["n_letters_with_real_modal_color"] = int(same.sum())
        block["frequency_table_correlation_with_real"] = float(
            np.corrcoef(freq[:, :11].ravel(), real_freq[:, :11].ravel())[0, 1])
        no_exp = W.letter_color_frequencies(recs["pruning_failure"]["labels"])
        block["no_exposure_baseline"] = {
            "n_letters_with_real_modal_color": int(
                (no_exp[:, :11].argmax(1) == real_modal).sum()),
            "frequency_table_correlation_with_real": float(
                np.corrcoef(no_exp[:, :11].ravel(), real_freq[:, :11].ravel())[0, 1]),
        }
    out["population_with_exposure"] = block
    print(f"\npopulation with exposure: >=10 magnet matches in {100 * block['fraction_ge10_magnet_matches']:.1f}% "
          f"(exposed {100 * block['fraction_exposed_to_magnets']:.1f}%); "
          f"real modal colour reproduced for {block.get('n_letters_with_real_modal_color', 'n/a')} letters")

    # ---- emergent test: do similar-looking letters share colours? ------------ #
    if data is not None:
        syn = np.concatenate([recs[n]["labels"] for n in SYN_REGIMES])
        out["letter_similarity_test"] = letter_similarity(pool, syn, data, rng)
        t = out["letter_similarity_test"]
        print(f"letter-pair colour sharing, model vs real: rho = {t['model_vs_real']['spearman_r']:.3f} "
              f"(p = {t['model_vs_real']['p_permutation']:.4f}); pixel overlap vs real: "
              f"rho = {t['pixel_overlap_vs_real']['spearman_r']:.3f} "
              f"(p = {t['pixel_overlap_vs_real']['p_permutation']:.4f})")

    # ---- sensitivity to how strongly the grapheme code is decorrelated -------- #
    out["code_decorrelation_sensitivity"] = {"provenance": (
        "The grapheme code's decorrelation exponent (default 0.5) is a hand-set "
        "modelling choice; this block repeats the key measures at 0 (raw code) and 1 "
        "(letters nearly orthogonal) in the pruning_failure regime."), "rows": []}
    for alpha in [0.0, 0.5, 1.0]:
        enc_a, _ = G.train_grapheme_encoder(seed=0, decorrelation=alpha)
        pool_a = G.grapheme_code_pool(enc_a)
        r = simulate(pool_a, G.REGIMES["pruning_failure"], np.arange(N_SWEEP) + 90_000, grid=grid)
        ex = G.Exposure(magnet_rgb, fraction=0.2)
        rm = simulate(pool_a, G.REGIMES["pruning_failure"], np.arange(N_SWEEP) + 91_000,
                      exposure_for=lambda s: ex, grid=grid)
        row = {
            "decorrelation": alpha,
            "median_score": float(np.median(r["score"])),
            "fraction_below_cutoff": float((r["score"] < 1).mean()),
            "distinct_categories_per_person": float(
                np.mean([len(set(x.tolist())) for x in r["labels"]])),
            "magnet_matches_at_fraction_0.2": float(W.magnet_matches(rm["labels"]).mean()),
        }
        if data is not None:
            row["letter_similarity_model_vs_real"] = letter_similarity(
                pool_a, r["labels"], data, rng, n_perm=2000)["model_vs_real"]
        out["code_decorrelation_sensitivity"]["rows"].append(row)
        print(f"decorrelation {alpha}: score {row['median_score']:.2f}, categories "
              f"{row['distinct_categories_per_person']:.1f}, magnet matches "
              f"{row['magnet_matches_at_fraction_0.2']:.1f}, letter-sim rho "
              f"{row.get('letter_similarity_model_vs_real', {}).get('spearman_r', float('nan')):.3f}")

    path = ROOT / "checkpoints" / "synesthesia_validation.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
