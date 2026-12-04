"""Parkinson's disease ON and OFF dopaminergic medication, as parameter sets.

Mechanism
---------
Parkinson's disease is modelled as dopaminergic *denervation*: low tonic
dopamine **and** small phasic bursts (``PARKINSONS``). This differs on purpose
from the ADHD phenotypes, where low tone disinhibits bursts through
autoreceptors; with the cells gone there is little left to disinhibit. Frank
et al. simulated the disease the same way ("we decreased tonic and phasic"
dopamine).

Medication (``LEVODOPA``, standing for L-DOPA with or without a D2 agonist)
raises tone, partly restores bursts, and adds firing-independent stimulation
that dips cannot remove. Frank et al.: medication increased "both tonic and
phasic" levels, and D2 agonists bind "irrespective of phasic changes in
dopamine firing", filling in the dips.

:mod:`brainnn.learning` turns those states into learning rates. No learning
parameter is set here.

Prediction tested
-----------------
Frank, Seeberger & O'Reilly (2004, Science 306:1940-1943), probabilistic
selection task. Training pairs AB (80/20), CD (70/30), EF (60/40), in blocks
of 60 trials until 65% A, 60% C and 50% E are chosen within a block. Test:
all pairings without feedback, six presentations each. "Choose A" is accuracy
on AC, AD, AE, AF; "Avoid B" on BC, BD, BE, BF. Patients off medication were
relatively better at avoiding B, patients on medication at choosing A
(interaction F(1,26) = 4.3), and seniors did not differ between the two.

Provenance of the numbers in ``LITERATURE``: design, criteria, sample sizes,
exclusions, training trials and trial-to-trial statistics were read from the
supplement and main text (PDFs on the senior author's lab site). The paper
gives test accuracies only as a bar chart, so no accuracy values are encoded.
The maximum number of training blocks is not stated in what was read; six is
an assumption.

What is built in
----------------
Low dopamine -> stronger NoGo learning and medication -> weaker NoGo learning
are the mapping itself, so *some* asymmetry between the groups is guaranteed.
Whether that asymmetry shows up as better avoidance or as better approach at
test is not: it depends on the architecture (see ``architecture_contrast`` in
the validation script). Effect size, where controls fall, training
performance, exclusion rates and the trial-to-trial pattern are not set by
the mapping either.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from brainnn import learning as L
from brainnn.behavior import cohens_d
from brainnn.core.phenotypes import NEUROTYPICAL

PARKINSONS = replace(
    NEUROTYPICAL,
    name="Parkinson's disease (off medication)",
    description=(
        "Dopaminergic denervation: low tonic dopamine and small phasic bursts. "
        "Other systems are left at the reference values."
    ),
    tonic_dopamine=0.22,
    phasic_gain=0.60,
)

LEVODOPA = L.DopamineMedication(
    name="Levodopa / dopamine agonist",
    drug_class="Dopamine replacement",
    brand_names="Sinemet, Madopar; pramipexole, ropinirole",
    description=(
        "raises dopaminergic tone and partly restores phasic release; much of "
        "the added stimulation does not follow cell firing, so pauses in "
        "firing no longer produce a full dip."
    ),
    d_tonic_dopamine=+0.25,
    d_phasic_gain=+0.30,
    d_da_floor=+0.20,
)

GROUPS = ("control", "pd_off", "pd_on")


def group_profile(group: str) -> L.LearnerProfile:
    """Group-centre profile (no individual differences)."""
    return individual_profile(group, None)


def individual_profile(group: str, rng: Optional[np.random.Generator],
                       heterogeneity: float = 1.0) -> L.LearnerProfile:
    """One participant. Individual variation is applied to the unmedicated
    brain; medication is then added on top, as it is in a patient."""
    if group not in GROUPS:
        raise KeyError(f"unknown group {group!r}; options: {GROUPS}")
    profile = L.LearnerProfile(NEUROTYPICAL if group == "control" else PARKINSONS)
    if rng is not None and heterogeneity > 0:
        profile = L.jitter_profile(profile, rng, heterogeneity)
    if group == "pd_on":
        profile = L.apply_medication(profile, LEVODOPA)
    return profile


def simulate_group(
    group: str,
    n_participants: int = 200,
    seed: int = 0,
    model: str = "opal",
    heterogeneity: float = 1.0,
    mapping: L.LearningMapping = L.LearningMapping(),
    **task_kwargs,
) -> dict:
    """Run a group through the probabilistic selection task.

    Groups are independent samples (the published comparison of ON and OFF
    patients on this task was between participants).
    """
    offset = {"control": 0, "pd_off": 1, "pd_on": 2}[group]
    keys = ("choose_a", "avoid_b", "test_ab", "n_training_trials", "reached_criterion",
            "train_accuracy", "train_ab", "p_prev_positive_given_stay",
            "p_prev_negative_given_switch", "win_stay", "lose_shift",
            "alpha_gain", "alpha_loss")
    out = {k: [] for k in keys}
    for i in range(n_participants):
        rng = np.random.default_rng([seed, offset, i])
        params = L.derive_learner(individual_profile(group, rng, heterogeneity), mapping)
        res = L.simulate_selection_task(params, rng, model=model, **task_kwargs)
        t2t = L.stay_switch_by_feedback(res["train_pair"], res["train_choice"],
                                        res["train_reward"], first_n=100)
        out["choose_a"].append(res["choose_best"])
        out["avoid_b"].append(res["avoid_worst"])
        out["test_ab"].append(res["test_trained_top_pair"])
        out["n_training_trials"].append(res["n_training_trials"])
        out["reached_criterion"].append(res["reached_criterion"])
        out["train_accuracy"].append(np.mean(list(res["train_accuracy"].values())))
        out["train_ab"].append(res["train_accuracy"]["AB"])
        for k in ("p_prev_positive_given_stay", "p_prev_negative_given_switch", "win_stay", "lose_shift"):
            out[k].append(t2t[k])
        out["alpha_gain"].append(params.alpha_gain)
        out["alpha_loss"].append(params.alpha_loss)
    out = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    # Exclusion rule of Frank et al.: must choose A over B more than half the time at test.
    out["included"] = out["test_ab"] > 0.5
    out["bias"] = out["choose_a"] - out["avoid_b"]
    out["group"] = group
    return out


def simulate_study(n_participants: int = 200, seed: int = 0, model: str = "opal", **kwargs) -> dict:
    return {g: simulate_group(g, n_participants, seed, model, **kwargs) for g in GROUPS}


def _inc(group: dict, key: str) -> np.ndarray:
    return group[key][group["included"]]


def summarise(study: dict, n_boot: int = 2000) -> dict:
    """Group means and the effect sizes the published test is about."""
    mean_ci = lambda x: [float(np.mean(x)), *L.bootstrap_ci(np.mean, x, n_boot=n_boot)]  # noqa: E731
    out = {"groups": {}}
    for g in GROUPS:
        grp = study[g]
        out["groups"][g] = {
            "n": int(grp["included"].size),
            "excluded_fraction": float(1.0 - grp["included"].mean()),
            "choose_a": mean_ci(_inc(grp, "choose_a")),
            "avoid_b": mean_ci(_inc(grp, "avoid_b")),
            "bias_choose_minus_avoid": mean_ci(_inc(grp, "bias")),
            "bias_dz": float(_inc(grp, "bias").mean() / _inc(grp, "bias").std(ddof=1)),
            "training_trials": float(_inc(grp, "n_training_trials").mean()),
            "reached_criterion": float(grp["reached_criterion"].mean()),
            "train_accuracy": float(_inc(grp, "train_accuracy").mean()),
            "train_ab": float(_inc(grp, "train_ab").mean()),
            "p_prev_positive_given_stay": float(np.nanmean(_inc(grp, "p_prev_positive_given_stay"))),
            "p_prev_negative_given_switch": float(np.nanmean(_inc(grp, "p_prev_negative_given_switch"))),
            "alpha_gain": float(grp["alpha_gain"].mean()),
            "alpha_loss": float(grp["alpha_loss"].mean()),
        }
    on, off, ctl = study["pd_on"], study["pd_off"], study["control"]

    def d_with_ci(key: str, a: dict, b: dict) -> list:
        x, y = _inc(a, key), _inc(b, key)
        return [cohens_d(x, y), *L.bootstrap_ci(cohens_d, x, y, n_boot=n_boot)]

    nan_d = lambda x, y: cohens_d(x[~np.isnan(x)], y[~np.isnan(y)])  # noqa: E731
    out["effects"] = {
        # The interaction: (choose - avoid) on medication minus off medication.
        "interaction_d_on_vs_off": d_with_ci("bias", on, off),
        "interaction_difference": float(_inc(on, "bias").mean() - _inc(off, "bias").mean()),
        "choose_a_d_on_vs_off": d_with_ci("choose_a", on, off),
        "avoid_b_d_off_vs_on": d_with_ci("avoid_b", off, on),
        "avoid_b_d_off_vs_control": d_with_ci("avoid_b", off, ctl),
        "choose_a_d_on_vs_control": d_with_ci("choose_a", on, ctl),
        "training_trials_d_on_vs_off": d_with_ci("n_training_trials", on, off),
        "negative_feedback_switch_d_off_vs_on": nan_d(
            _inc(off, "p_prev_negative_given_switch"), _inc(on, "p_prev_negative_given_switch")),
        "positive_feedback_stay_d_on_vs_off": nan_d(
            _inc(on, "p_prev_positive_given_stay"), _inc(off, "p_prev_positive_given_stay")),
    }
    return out


def study_sized_power(study: dict, n_on: int = 9, n_off: int = 9, n_studies: int = 2000,
                      seed: int = 0) -> dict:
    """How often would a study of the published size detect the interaction?

    Draws ``n_on`` and ``n_off`` included participants from the simulated
    pool and tests the difference in (choose - avoid) with a two-sample
    t-test, two-sided, alpha = .05.
    """
    from scipy import stats

    rng = np.random.default_rng(seed)
    on, off = _inc(study["pd_on"], "bias"), _inc(study["pd_off"], "bias")
    sig = crossover = 0
    for _ in range(n_studies):
        a, b = rng.choice(on, n_on), rng.choice(off, n_off)
        t, p = stats.ttest_ind(a, b)
        sig += bool(p < 0.05 and t > 0)
        crossover += bool(a.mean() > 0 > b.mean())
    return {"n_on": n_on, "n_off": n_off, "n_studies": n_studies,
            "fraction_significant": sig / n_studies,
            "fraction_full_crossover": crossover / n_studies}


#: Read from the paper's main text and supplement (see module docstring).
LITERATURE = {
    "source": "Frank, Seeberger & O'Reilly 2004, Science 306:1940-1943, and supplement",
    "task": {"pairs": {"AB": 0.80, "CD": 0.70, "EF": 0.60}, "block_trials": 60,
             "criteria": {"AB": 0.65, "CD": 0.60, "EF": 0.50}, "test_presentations": 6},
    "n_analysed": {"control": 11, "pd_on": 9, "pd_off": 9},
    "n_excluded_at_test": {"control": 4, "pd_on": 3, "pd_off": 0},
    "interaction_F_1_26": 4.33,
    "pattern": "OFF: avoid B > choose A; ON: choose A > avoid B; seniors: no difference",
    "training_trials_mean_sem": {"pd_off": (200, 40), "pd_on": (273, 33), "control": (250, 48)},
    "training_group_difference": "none, F(2,26) = 0.75",
    # Supplement 2.3.4, first 100 training trials, percent (SEM).
    "p_prev_positive_given_stay": {"control": 55.4, "pd_off": 57.7, "pd_on": 54.1},
    "p_prev_negative_given_switch": {"control": 58.2, "pd_off": 62.0, "pd_on": 49.4},
    "trial_to_trial": "negative feedback: OFF > ON, F(1,26) = 5.62; positive: no difference",
    "not_encoded": "test accuracies (reported only as a bar chart)",
    "assumed": "max_blocks = 6 (not stated in the text that was read)",
}


def literature_interaction_d() -> float:
    """Rough standardised size of the published interaction.

    For a two-group contrast F = t^2 and d = t * sqrt(1/n1 + 1/n2). The
    published F uses an error term pooled over three groups, so this is an
    approximation, and with nine per group its uncertainty is large.
    """
    n = LITERATURE["n_analysed"]
    return float(np.sqrt(LITERATURE["interaction_F_1_26"]) * np.sqrt(1 / n["pd_on"] + 1 / n["pd_off"]))


def check_against_literature(summary: dict) -> dict:
    """Does the simulated study reproduce the published pattern?"""
    g, e = summary["groups"], summary["effects"]
    bias = {k: g[k]["bias_choose_minus_avoid"] for k in GROUPS}
    lit_trials = LITERATURE["training_trials_mean_sem"]
    lo, hi = e["interaction_d_on_vs_off"][1:]
    lit_d = literature_interaction_d()
    return {
        "interaction_expected": "(choose A - avoid B) larger ON than OFF",
        "interaction_ok": bool(e["interaction_d_on_vs_off"][1] > 0),
        "off_avoids_better_than_chooses": bool(bias["pd_off"][2] < 0),
        "on_chooses_better_than_avoids": bool(bias["pd_on"][1] > 0),
        "full_crossover": bool(bias["pd_off"][2] < 0 and bias["pd_on"][1] > 0),
        "control_between_patient_groups": bool(bias["pd_off"][0] < bias["control"][0] < bias["pd_on"][0]),
        "control_shows_no_bias": bool(bias["control"][1] <= 0 <= bias["control"][2]),
        "interaction_d": e["interaction_d_on_vs_off"][0],
        "literature_interaction_d_approx": lit_d,
        "literature_d_inside_simulated_ci": bool(lo <= lit_d <= hi),
        "training_trials_within_2sem_of_published": {
            k: bool(abs(g[k]["training_trials"] - lit_trials[k][0]) <= 2 * lit_trials[k][1]) for k in GROUPS
        },
        "negative_feedback_switch_off_gt_on": bool(e["negative_feedback_switch_d_off_vs_on"] > 0),
        "source": LITERATURE["source"],
    }


# ---------------------------------------------------------------------------
# Open data: Brown, Richardson & Cavanagh (2020), OpenNeuro ds003506 (CC0)
# ---------------------------------------------------------------------------

#: Stimulus codes in the dataset's behavioural files (code/BEH/*_VVbeh.mat).
DS003506_CODES = {"A": 1, "B": 2, "C": 3, "D": 4, "W": 5, "X": 6, "Y": 7, "Z": 8}


def load_ds003506(data_dir: str | Path) -> list[dict]:
    """Per-session summaries from the ds003506 behavioural files.

    The task is not the probabilistic selection task: participants learn two
    pairs by free choice (A/B and C/D) and two under instruction (W/X, Y/Z),
    then choose among all pairings without feedback. Only the free-choice
    stimuli are used here. "Choose A" is P(pick A) on AC and AD; "Avoid B" is
    P(avoid B) on BC and BD.

    Expects ``participants.tsv`` and ``code/BEH`` under ``data_dir``.
    """
    import scipy.io as sio

    data_dir = Path(data_dir)
    rows = [line.split("\t") for line in (data_dir / "participants.tsv").read_text().strip().splitlines()]
    header, rows = rows[0], rows[1:]
    out = []
    for row in rows:
        info = dict(zip(header, row))
        for session, med_key in ((1, "sess1_Med"), (2, "sess2_Med")):
            path = data_dir / "code" / "BEH" / f"{info['Original_ID']}_sess{session}_VVbeh.mat"
            if not path.exists():
                continue
            mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
            train, test = np.atleast_2d(mat["TRAIN"]), np.atleast_1d(mat["TEST"])

            def picked(pair: str, target: str, avoid: bool = False) -> list[float]:
                code = DS003506_CODES[target]
                vals = [float(t.choice == code) for t in test
                        if set(str(t.condi)) == set(pair) and t.choice in (DS003506_CODES[pair[0]], DS003506_CODES[pair[1]])]
                return [1.0 - v for v in vals] if avoid else vals

            choose = picked("AC", "A") + picked("AD", "A")
            avoid = picked("BC", "B", avoid=True) + picked("BD", "B", avoid=True)
            free = train[np.isin(train[:, 0], (1, 2))]
            state = "CTL" if info["Group"] == "CTL" else info[med_key].strip().upper()
            out.append({
                "participant": info["participant_id"], "group": info["Group"], "session": session,
                "state": state,
                "choose_a": float(np.mean(choose)) if choose else float("nan"),
                "avoid_b": float(np.mean(avoid)) if avoid else float("nan"),
                "n_choose": len(choose), "n_avoid": len(avoid),
                "test_ab": float(np.mean(picked("AB", "A"))) if picked("AB", "A") else float("nan"),
                "n_train_free": int(free.shape[0]),
                "train_accuracy_free": float(free[:, 1].mean()),
                # reward rates for optimal / non-optimal choices, per free pair
                "reward_rate": {
                    f"cond{c}_{'opt' if o else 'non'}": float(train[(train[:, 0] == c) & (train[:, 1] == o), 3].mean())
                    if np.any((train[:, 0] == c) & (train[:, 1] == o)) else float("nan")
                    for c in (1, 2) for o in (1, 0)
                },
            })
    return out


def ds003506_medication_contrast(sessions: list[dict], n_boot: int = 5000) -> dict:
    """Within-patient ON minus OFF contrast of (choose A - avoid B)."""
    by = {}
    for s in sessions:
        if s["group"] == "PD" and s["state"] in ("ON", "OFF"):
            by.setdefault(s["participant"], {})[s["state"]] = s
    pairs = [(v["ON"], v["OFF"]) for v in by.values() if len(v) == 2]
    arr = lambda state, key: np.array([p[state][key] for p in pairs])  # noqa: E731
    on = arr(0, "choose_a") - arr(0, "avoid_b")
    off = arr(1, "choose_a") - arr(1, "avoid_b")
    diff = on - off
    ok = ~np.isnan(diff)
    diff = diff[ok]
    ctl = np.array([s["choose_a"] - s["avoid_b"] for s in sessions if s["group"] == "CTL"])
    return {
        "n_patients_both_sessions": int(ok.sum()),
        "choose_a": {"ON": float(np.nanmean(arr(0, "choose_a"))), "OFF": float(np.nanmean(arr(1, "choose_a"))),
                     "CTL": float(np.nanmean([s["choose_a"] for s in sessions if s["group"] == "CTL"]))},
        "avoid_b": {"ON": float(np.nanmean(arr(0, "avoid_b"))), "OFF": float(np.nanmean(arr(1, "avoid_b"))),
                    "CTL": float(np.nanmean([s["avoid_b"] for s in sessions if s["group"] == "CTL"]))},
        "bias": {"ON": float(np.nanmean(on)), "OFF": float(np.nanmean(off)), "CTL": float(np.nanmean(ctl))},
        "interaction_difference": [float(diff.mean()), *L.bootstrap_ci(np.mean, diff, n_boot=n_boot)],
        "interaction_dz": float(diff.mean() / diff.std(ddof=1)),
        "train_accuracy_free": {
            "ON": float(arr(0, "train_accuracy_free").mean()), "OFF": float(arr(1, "train_accuracy_free").mean()),
            "CTL": float(np.mean([s["train_accuracy_free"] for s in sessions if s["group"] == "CTL"]))},
    }
