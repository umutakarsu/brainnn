# brainnn

**Can a brain-computer interface decoder adapt to the user's mental state?**

*Neuromodulator-conditioned neural decoding — a research prototype extending Yu & Dayan (2005) to modern BCI, with its results reported as they came out, including the negative ones.*

---

![Cross-subject transfer results](docs/img/loso_results.png)

> **40.0% zero-shot accuracy on unseen subjects** (chance = 25%), on the standard BNCI2014_001 4-class motor imagery benchmark.
> Trained on 8 subjects, evaluated on a 9th subject the model has never seen — using no subject-ID input at test time.

**Where things stand**

- **Cross-subject decoding works, modestly.** The transformer reaches 40.0% on unseen subjects; a standard EEGNet baseline with Euclidean alignment reaches 51.3% under a stricter protocol, and is the number to beat.
- **Neuromodulator conditioning has not helped in two tests.** With states estimated from the same EEG, true, shuffled and constant states all give 39.7%. With an independently measured state (pupil size, 53 subjects), conditioning gains 2.1 points, but shuffling the state within class does as well, so the gain is label leakage rather than trial-specific state. A simulation with a known state suggests the first test could not have detected a modest effect; the pupil signal in the second was a weak index of arousal. The idea is unsupported so far, not refuted.
- **The attention model reproduces published behavioural signatures in part.** ADHD phenotypes give the reaction-time ordering τ > σ > μ with τ overproduced, and the first comparison with adult participant data (UCLA CNP) shows no ADHD-control difference to explain. Sleep deprivation gives the published sensitivity ordering of PVT metrics, with effect sizes about twice too large and no effect of partial sleep restriction.

---

## What this is

Current brain-computer interfaces treat the brain as a static input source: they train a decoder, freeze it, and hope neural signals stay the same. **They don't.** A tired brain sends different signals than a focused brain. A stressed brain differs from a relaxed one. Real-world BCIs need to adapt to the user's *cognitive state* — not just their neural data.

This project asks: **what if we conditioned the decoder on the user's inferred neuromodulator state?**

- **Acetylcholine (ACh)** encodes *expected uncertainty* — how noisy the signal is expected to be.
- **Norepinephrine (NE)** encodes *unexpected uncertainty and arousal* — surprise and vigilance.
- **Dopamine (DA)** encodes *value-of-attention* — cost-benefit gating of "is this worth attending to?"

Framework: [Yu & Dayan (2005), *Neuron*](https://doi.org/10.1016/j.neuron.2005.04.026).

An [independent literature synthesis](neuromod_bci_synthesis.md) confirmed that **no prior work conditions a BCI decoder on a 3-dimensional neuromodulator estimate** — the question is open. That synthesis establishes novelty, not that the approach works; see the ablation below.

## Key result

| Metric | Value | Meaning |
|---|---|---|
| **Zero-shot cross-subject accuracy (mean)** | **40.0%** | Chance = 25%. Model generalises across brains. |
| Best-fold accuracy | 58.0% | Subject 8 held out. Comparable to weak per-subject baselines. |
| Worst-fold accuracy | 25.9% | Subject 5. Chance-level — reveals the individual-difference limit. |
| Standard deviation | 12.8% | Large — cross-subject transfer is inherently variable. |
| Model size | 664K params | Small (comparable to a MobileNet block). |
| Training time | 13.8 min | Full 9-fold LOSO on CPU. |
| Dataset | BNCI2014_001 | 9 subjects × 22-ch EEG × 4-class motor imagery @ 250 Hz. |

### How this compares with a standard baseline

The transformer is not the strongest model on this benchmark. A compact CNN ([EEGNet, Lawhern et al. 2018](https://doi.org/10.1088/1741-2552/aace8c); the implementation in [`decoder/eegnet.py`](src/brainnn/decoder/eegnet.py), about 2K parameters) under a stricter protocol does better:

| Model (LOSO, BNCI2014_001) | Mean held-out accuracy | SD across subjects |
|---|---:|---:|
| EEG transformer, 664K params (this repo's headline number) | 40.0% | 12.8% |
| EEGNet | 47.1% | 15.2% |
| EEGNet + Euclidean alignment | 51.3% | 14.4% |

Euclidean alignment helps on 7 of 9 subjects. The EEGNet rows hold one training subject out per fold to choose the stopping epoch, so they train on 7 subjects rather than 8 and never select on test labels; input is decimated to 125 Hz; single seed. Euclidean alignment uses the held-out subject's own unlabelled trials, so that row is transductive rather than strictly zero-shot. The gap is consistent with the transformer overfitting its training subjects. For any downstream claim the stronger baseline is the one to beat, and the transformer is kept mainly because the dashboard's attention and logit-lens views depend on it.

Reproduce: `python scripts/run_eegnet_loso.py` (about 30 min on CPU) writes `checkpoints/eegnet_loso.json`.

### Second ablation, with a measured state

The first ablation estimated the state from the same EEG it conditioned. This one uses a state measured independently: pupil size. On [OpenNeuro ds003838](https://openneuro.org/datasets/ds003838) (EEG with pupillometry during a digit-span task; 53 of 64 usable subjects after a pupil-quality rule fixed before any model was trained), an EEGNet decodes memory trials from passive-listening trials, with a FiLM layer trained jointly with the backbone and conditioned on pupil size in the 2 s before the sequence starts ([`scripts/run_pupil_film_ablation.py`](scripts/run_pupil_film_ablation.py); 5 folds over subjects, 3 seeds).

| Condition | Balanced accuracy [95% CI], chance 50% |
|---|---:|
| No conditioning | 58.9% [57.5, 60.3] |
| Constant state | 58.7% [57.3, 60.2] |
| True pupil state | 60.5% [59.1, 62.0] |
| State shuffled across trials | 58.4% [57.0, 59.8] |
| State shuffled within class | 61.0% [59.6, 62.4] |

True state beats shuffled state by 2.1 points [1.3, 3.0], in all five folds. But shuffling the state *within class* does just as well, and true minus within-class-shuffled is −0.5 points [−0.9, −0.1]. The gain is therefore class information carried by the pupil, not trial-specific state: memory and listening blocks are announced in advance and differ in how variable pre-trial pupil size is (a quadratic pupil-only classifier reaches 56.7%, a linear one is at chance). The design could have detected a trial-specific benefit of about 0.6 points. A positive control on synthetic data with a built-in state effect shows the pipeline does find one when it exists (89.4% against 79.0% shuffled).

So this is a second negative, and a tighter one, for this state signal and this task. It still does not settle the idea, because the pupil measure turned out to be a weak index of tonic arousal here: it barely carries over from one sequence to the next (lag-1 autocorrelation 0.17) and shows no reliable relation to posterior alpha or to recall. A decisive test needs a state that is manipulated or slow-moving, and a label that the state cannot leak. Limits: 15 training epochs instead of the planned 25, no artifact removal, and only the first 32 of 63 channels.

### Could that test have detected an effect? A simulated answer

[`brainnn.eeg.forward_sim`](src/brainnn/eeg/forward_sim.py) simulates motor-imagery EEG from cortical sources through an MNE forward model, with a per-trial arousal state that is known because it is generated. Against the real dataset it matches amplitude, aperiodic exponent, covariance structure and within-subject accuracy (EEGNet 61.8% against 63.5% real), but is harder across subjects (36.4% against 46.7%) and gets the lateralisation of the beta rhythm wrong.

In this simulator the state's influence on the signal can be dialled up, and conditioning on the *true* state tested (8 seeds):

| State effect size | No conditioning | Gain from true state [95% CI] | Gain from EEG-derived proxies |
|---|---:|---:|---:|
| 0 (negative control) | 40.6% | +0.4 [−2.4, +3.1] | +0.4 [−2.0, +2.8] |
| 1 (assumed size) | 39.5% | +0.6 [−1.8, +3.1] | +0.3 [−1.9, +2.4] |
| 2 | 37.4% | +2.1 [−0.6, +4.7] | −1.0 [−3.3, +1.3] |
| 4 | 32.4% | +3.8 [+1.2, +6.4] | +1.3 [−1.0, +3.6] |

Conditioning helps only when the state distorts the signal at four times the size assumed, loses about half of that gain when the state is measured at r = 0.9, and the proxies used in the real-data ablation show no detectable gain at any size. So the real-data null is what this simulator predicts for any modest state effect read through those proxies: that test could not have detected the effect, which is different from showing there is none. Two cautions. This is a simulation of an assumption about how arousal changes EEG, not evidence about the brain, and its resolution is about ±2.5 points. And an artificial positive control, where the state flips the labels outright, was learned in only 2 of 4 seeds, so this conditioning architecture is not a dependable detector even of a strong effect.

The older `eeg.synthetic` generator is deprecated: measured, its "desynchronization" added 41% power instead of removing it, and its advertised phase-amplitude coupling was absent.

## The dashboard

An interactive Streamlit dashboard walks through the full pipeline — raw EEG, frequency content, baseline prediction, attention heatmaps, per-layer "logit lens" trajectory, neuromodulator-conditioned prediction, and a focused-vs-tired state comparison. The conditioning head in the dashboard is untrained, so that last panel shows the layout of the comparison, not an effect: both states currently give identical predictions.

![Attention map — where the transformer looks](docs/img/attention_map.png)

*Per-layer, per-head attention over time patches. Motor imagery activity is expected 0.5–3.5 s post-cue — the trained model concentrates attention there.*

![Logit lens — per-layer prediction confidence](docs/img/logit_lens.png)

*Applying the classifier head at every transformer depth. Shows the trajectory of the model's belief as it deepens.*

Run locally:
```bash
streamlit run bci_dashboard.py
```

## Architecture

```
Input EEG (batch, 22 channels, 751 timepoints @ 250 Hz)
        │
        ├─→ Spatial conv (channels → learned spatial filters)
        │
        ├─→ Temporal conv (time → 45 patch tokens)
        │
        ├─→ + sinusoidal positional encoding
        ├─→ + CLS token  (+ optional subject embedding)
        │
        ├─→ 3-layer transformer (4 heads, embed_dim=128, layer scale)
        │
        └─→ CLS features (128-dim)
                │
                ├─→ (optional) FiLM conditioning on (ACh, NE, DA)
                │      MLP: neuromod → (γ, β)
                │      features_out = features × (1 + γ) + β
                │
                └─→ Linear head → 4 class logits
```

Two orthogonal axes of conditioning:

1. **Value axis (dopamine)** — modulates which per-head features get amplified vs suppressed.
2. **Precision axis (ACh + NE)** — modulates noise floor on attention scores (upstream noise injector).

This split follows the pharmacological dissociation Peter Dayan pointed out in personal correspondence (see below).

## What's in this repo

```
src/brainnn/
├── bci/
│   ├── datasets.py            — BNCI2014_001 loader via MOABB
│   ├── models.py              — EEG transformer with per-layer attention export
│   ├── training.py            — Leave-one-subject-out cross-validation
│   └── neuromod_decoder.py    — FiLM conditioning + shuffle-control ablation
├── core/
│   ├── state.py               — BrainState with ACh/NE/DA (Dayan-corrected)
│   └── config.py              — Dataclass configs
└── attention/                 — Original SynapseFlow attention (pre-refactor)

bci_dashboard.py               — Interactive Streamlit visualization
scripts/run_full_loso.py       — Full LOSO training orchestrator
neuromod_bci_synthesis.md      — Literature review (novelty confirmed)
docs/img/                      — Dashboard screenshots
```

## Reproduce the results

```bash
# 1. Install
git clone https://github.com/umutakarsu/brainnn
cd brainnn
pip install -e .
pip install mne moabb braindecode streamlit plotly

# 2. Full LOSO training (~14 min on CPU)
python scripts/run_full_loso.py
# → writes checkpoints/loso_results.json + eeg_transformer_subj1-8.pt

# 3. Launch the interactive dashboard
streamlit run bci_dashboard.py
# → open http://localhost:8501
```

First run downloads BNCI2014_001 (~800 MB) via MOABB. Subsequent runs are instant.

## Story — how this project came together

**The refactor motivated by Peter Dayan.** In personal correspondence, [Peter Dayan](https://www.mpg.de/12227303/human-development-dayan) — director of MPI Tübingen and the originator of the dopamine-as-reward-prediction-error theory — reviewed my initial attention model and gave the following correction:

> *"Some people have argued that dopamine acts to manipulate precision — which is like your SNR. However, I am not so sure that this is the right way to think about this neuromodulator. There are other neuromodulators that are more directly involved in uncertainty and precision (acetylcholine and norepinephrine) — as in arousal. Where dopamine is more likely involved is in the cost-benefit analysis that is associated with choosing to pay attention."*
> — Peter Dayan, personal correspondence (2026)

The [refactor commit](https://github.com/umutakarsu/brainnn/commit/4ee2ba4) splits the original single-neuromodulator model into two axes: precision (ACh/NE) and value (DA). This is now the design used throughout the codebase.

**Literature review confirmed novelty.** A subsequent independent literature synthesis (using [OpenScience](https://github.com/synthetic-sciences/openscience) with 5 parallel review passes across arXiv, PubMed, and CrossRef) found *no prior work conditions a BCI decoder on a 3-dimensional neuromodulator estimate*. The full synthesis with citations is in [`neuromod_bci_synthesis.md`](neuromod_bci_synthesis.md).

**Falsifiability designed in from the start.** Following [Frank, Seeberger & O'Reilly (2004, *Science*)](https://doi.org/10.1126/science.1102941)'s double-dissociation logic, the module includes a `shuffled_neuromod()` control that breaks trial↔state pairing. If the true and shuffled conditioning give the same accuracy, the FiLM head is adding capacity without information — the paper claim fails. If true ≫ shuffled, the conditioning is doing real work.

**Ablation result: null.** `python scripts/run_film_ablation.py` trains the base transformer per LOSO fold, freezes it, fits the FiLM head on its features, and evaluates zero-shot on the held-out subject (3 head seeds per fold; numbers in [`checkpoints/film_ablation.json`](checkpoints/film_ablation.json)).

| Condition | Mean held-out accuracy |
|---|---:|
| Base model, no conditioning | 39.6% |
| FiLM head, constant neutral state (head retrained only) | 39.7% |
| FiLM head, each trial's own state | 39.7% |
| FiLM head, states shuffled across trials | 39.7% |
| FiLM head, states shuffled within class | 39.7% |

True minus shuffled is +0.0 points (SD across folds 0.3, positive in 5 of 9 folds). With the current setup the conditioning carries no usable information: by the test's own logic, the claim fails as implemented. Three things limit what this null says about the idea itself. The state is not measured — it is two hand-built EEG proxies (per-trial variance and relative alpha power) plus a constant for dopamine, computed from the same epoch the decoder already sees. The base model is frozen and already fits its training subjects closely, which leaves the FiLM head little to learn from. And motor imagery within a session has no manipulated or labelled state for conditioning to track. A fair test needs an independent state signal (pupillometry, or a dataset with fatigue or workload labels) and conditioning trained jointly with the backbone.

## The ADHD model (v0.3)

The attention module began as a single-parameter-set "ADHD simulation" — which meant it could not actually contrast ADHD against anything. v0.3 makes it a model of a condition: the same machinery produces neurotypical and ADHD behaviour, differing only in parameters, and the output is tested against published data.

![ADHD validation — RT distributions and effect sizes](docs/img/adhd_validation.png)

*Left: simulated reaction-time distributions. ADHD phenotypes gain a heavy right tail rather than shifting uniformly. Right: Cohen's d against the neurotypical group for each ex-Gaussian parameter, with the meta-analytic bands in grey.*

**Mechanism.** Three phenotypes (neurotypical, ADHD-combined, ADHD-inattentive) in [`core/phenotypes.py`](src/brainnn/core/phenotypes.py), built on the tonic/phasic dopamine account ([Grace 1991](https://doi.org/10.1016/0306-4522(91)90196-U); applied to ADHD by [Sikström & Söderlund 2007](https://doi.org/10.1037/0033-295X.114.4.1047)): low tonic dopamine disinhibits phasic bursts via autoreceptor feedback, so immediate reward pulls disproportionately hard. Dopamine is now `tonic + phasic` with the components tracked separately. Attentional **lapses** — stochastic per-step collapses of precision — were intended as the mechanism that generates the slow tail, but an ablation shows they are not what does it (see below). Nine medications are expressed as deltas on the phenotype parameters, grouped by mechanism — stimulants (methylphenidate, amphetamine, lisdexamfetamine), norepinephrine reuptake inhibitors (atomoxetine, viloxazine), alpha-2 agonists (guanfacine, clonidine), and off-label agents (bupropion, modafinil) — each with brand names and a plain-language mechanism note in the dashboard. The model has no pharmacokinetics, so drugs that are the same molecule at the synapse (amphetamine and its prodrug lisdexamfetamine) land nearly identically; directions are grounded in pharmacology, magnitudes are illustrative. One emergent prediction worth noting: clonidine barely reduces the simulated τ and, applied to the inattentive phenotype, deepens hypoarousal — because it lowers tonic NE, which the Yerkes-Dodson precision term penalises. That matches the clinical picture (clonidine suits hyperactive and sleep-disturbed presentations better than sluggish ones) and was not hand-coded.

**Prediction tested.** The most replicated behavioural signature of ADHD is increased reaction-time variability concentrated in the slow tail. In the ex-Gaussian decomposition the group difference is largest in **τ** (tail), moderate in **σ** (spread), smallest in **μ** (centre) — [Leth-Steensen et al. 2000](https://doi.org/10.1016/S0001-6918(00)00019-6); [Kofler et al. 2013](https://doi.org/10.1016/j.cpr.2013.06.001) meta-analysis. [`behavior.py`](src/brainnn/behavior.py) turns the state trajectory into reaction times, fits an ex-Gaussian by MLE per simulated participant, and compares groups.

| Group (80 participants × 300 trials) | μ | σ | τ | d(τ) | d(σ) | d(μ) | ordering |
|---|---:|---:|---:|---:|---:|---:|---|
| Neurotypical | 374 | 32 | 32 | — | — | — | — |
| ADHD — combined | 396 | 39 | 121 | +2.27 | +0.61 | +0.54 | τ > σ > μ ✓ |
| ADHD — inattentive | 413 | 42 | 152 | +2.48 | +1.04 | +0.87 | τ > σ > μ ✓ |

**What this does and does not show.** Both phenotypes reproduce the published *ordering*. The *magnitude* of τ is overproduced — simulated ADHD/control τ ratios run ~4× against ~1.5–2.5× in published data, so d(τ) lands roughly twice the meta-analytic band. An ablation locates the cause: with `lapse_rate` set to 0 for every phenotype, ADHD-combined τ barely moves (122 → 113 ms, d(τ) 2.60 → 2.50; 60 participants × 300 trials). The tail is produced by trial-to-trial `precision_jitter`, which is set higher for the ADHD phenotypes, passed through a decision time that is hyperbolic in precision — not by the discrete lapse mechanism. So the model currently reproduces the signature through continuous precision variability, and the lapse account it was built to test is not what the validation supports. A single-boundary diffusion rule is now available as an opt-in (`RTParams(rt_model="diffusion")`), where the skew comes from within-trial noise instead of jitter. With the phenotypes left untouched it brings the τ ratio into the published range (1.9× combined, 2.5× inattentive) but breaks the ordering for the combined phenotype (d(τ) 1.54, d(μ) 1.51, d(σ) 1.33), because lower drift shifts the whole distribution rather than only the tail. It is not the default: making it work needs the phenotypes re-derived so that lapses, not a drift gap, carry the group difference. Parameters were hand-set to reproduce the qualitative pattern, not fitted to participant data, and reproducing an ordering is weak evidence on its own. These caveats are encoded in [`LITERATURE_PATTERN`](src/brainnn/behavior.py) and shown on the dashboard. Tuning was stopped after four passes rather than overfit to the target bands.

**Two bugs fixed on the way.** The phasic norepinephrine burst was being overwritten by the very next `update()` — it survived zero timesteps, which contradicts the Yu & Dayan framing of NE as a transient unexpected-uncertainty signal. And the `focus` weights summed to 1.2, so hyperfocus fired far too readily. The first behavioural run also exposed that fatigue marched monotonically to 1.0, producing a *left*-skewed RT distribution; it now plateaus at a phenotype-specific ceiling.

Reproduce: `python scripts/validate_adhd.py` writes `checkpoints/adhd_validation.json` and the figure above.

**Checked against participant data (adults).** [`scripts/fit_adhd_cnp.py`](scripts/fit_adhd_cnp.py) fits the diffusion rule to go-trial reaction times from the UCLA CNP stop-signal task ([OpenNeuro ds000030](https://openneuro.org/datasets/ds000030); 40 adults with ADHD and 124 controls after exclusions, about 94 trials each, groups matched on age and sex).

| Measure | ADHD (n = 40) | Control (n = 124) | Hedges g [95% CI] |
|---|---:|---:|---:|
| μ (ms) | 427 | 407 | +0.18 [−0.18, +0.55] |
| σ (ms) | 61 | 60 | +0.05 [−0.27, +0.40] |
| τ (ms) | 84 | 82 | +0.03 [−0.31, +0.39] |
| Mean RT (ms) | 511 | 489 | +0.20 [−0.16, +0.58] |
| Stop-signal RT (ms) | 202 | 193 | +0.13 [−0.26, +0.54] |

In this sample the groups do not differ detectably: the τ ratio is 1.02 (95% CI 0.81 to 1.28), no fitted parameter (drift, boundary, non-decision time) separates them, and adding a lapse mixture does not improve held-out likelihood, in a test that a synthetic cohort with real lapses does pass. So these data support neither the drift account nor the lapse account, and the hand-set phenotypes' d(τ) of about 2.5 is not grounded in them. The upper bound on g(τ) here, 0.39, lies below the lower bound of the meta-analytic interval for children (0.64).

Scope: these are adults in a scanner on a short choice task, not children on a continuous-performance test, where the published effect is established; 40 participants cannot exclude effects below about g = 0.4; medication status was not examined. Individual fits are loose at 94 trials (parameter-recovery correlations 0.74 to 0.88, and per-person lapse parameters are not recoverable), so the three diffusion parameters describe the shape of a distribution rather than separate mechanisms. What the data do settle is between-person spread: control τ has an SD of 56 ms, against about 10 ms in the hand-set model, which is a large part of why its effect sizes were inflated. Fitted group distributions are available through `simulate_fitted_group("cnp_control" | "cnp_adhd")`; the defaults are unchanged.

Reproduce: `python scripts/download_cnp_stopsignal.py` then `python scripts/fit_adhd_cnp.py`, which writes `checkpoints/adhd_cnp_fit.json`.

## Sleep deprivation as a state (v0.2)

The same machinery, with a *state* instead of a condition: [`sleep.py`](src/brainnn/sleep.py) turns hours awake into sleep pressure with the two-process model (homeostatic rise plus a circadian term, carried across nights) and lets pressure lower noradrenergic and cholinergic tone. Each psychomotor vigilance test (PVT) trial is a single-boundary diffusion whose drift varies from trial to trial, the model [Ratcliff & Van Dongen (2011)](https://doi.org/10.1073/pnas.1100483108) fitted to PVT data; sleep pressure lowers mean drift, with one gain calibrated to their published drift ratio. Lapses are then simply the slow end of the drift distribution. Caffeine scales the pressure signal down; each simulated participant has their own vulnerability to sleep loss.

**Prediction tested.** [Basner & Dinges (2011)](https://doi.org/10.1093/sleep/34.5.581), 33 h of total sleep deprivation, N = 31, paired design: lapses and response speed (mean 1/RT, slowest-10% 1/RT) discriminate sleep-deprived from rested performance far better than mean or median RT.

| PVT outcome, paired effect size (20 simulated studies) | v0.1 | v0.2 | Published (95% CI) |
|---|---:|---:|---:|
| Lapses (RT ≥ 500 ms) | 0.58 | 3.33 | 1.86 (1.45, 2.59) |
| Mean response speed | 1.42 | 3.24 | 1.93 (1.55, 2.65) |
| Slowest-10% response speed | 1.48 | 3.75 | 1.86 (1.54, 2.58) |
| Mean RT | 0.83 | 1.89 | 0.64 (0.53, 1.23) |
| Median RT | 1.12 | 1.75 | 0.38 (0.33, 1.83) |

**What this does and does not show.** The sensitivity ordering is now reproduced in 20 of 20 simulated studies, lapses included; in v0.1 it was 0 of 20, because lapses were gated by a vulnerability threshold and three of 31 participants carried half of the increase. The change was to the mechanism (across-trial drift variability, as the fitted model in the literature has it), not to parameter values, and nothing was tuned after the single validation run. What still fails:

- **Magnitudes overshoot about twofold.** The simulated lapse increase is 22.5 per test against a published 11.07, and effect sizes are near 3.3 where the paper reports about 1.9. Rested lapses (6.8 per test) are also too frequent.
- **Partial sleep deprivation produces no deficit.** Five nights of 4 h in bed give effect sizes near 0 against a published 0.88 to 1.21, because excess pressure is defined as zero during a normal waking day. The model has no cumulative sleep debt.
- **Timing is off.** The worst test falls at 23 h awake rather than 25 to 27 h, and lapses do not track wakefulness beyond 15.84 h the way [Van Dongen et al. (2003)](https://doi.org/10.1093/sleep/26.2.117) report.
- **The result leans on an unsourced assumption.** The lapse effect size runs from 11.0 to 2.5 as the between-person spread in vulnerability goes from 0 to 0.75; that spread, and the circadian amplitude and phase, were not taken from data.

Sources read in full: Basner & Dinges 2011 and Ratcliff & Van Dongen 2011. The two-process time constants (18.2 h, 4.2 h) were confirmed through a secondary source only.

Reproduce: `python scripts/validate_sleep.py` writes `checkpoints/sleep_validation.json`.

## Medication time course (v0.1)

[`pharmacokinetics.py`](src/brainnn/pharmacokinetics.py) adds a time axis to the nine medications: one-compartment oral kinetics, a prodrug conversion step for lisdexamfetamine, and overcoat plus zero-order release for extended-release (OROS) methylphenidate. Time to peak and half-life come from FDA labels and Ermer et al. (2016). The mapping from concentration onto model parameters (an Emax curve) is illustrative, not fitted.

Untuned checks are mixed. Peak times match the labels, but by construction. The OROS-to-immediate-release peak concentration ratio comes out at 1.40 where the labels imply 0.86, and durations overshoot: effect above half-peak lasts 14.1 h for OROS methylphenidate (about 12 h published) and 21.7 h for lisdexamfetamine (13 to 14 h). So the module now separates drugs that the static model treated as identical, but its time courses are not yet accurate enough to make claims from. Single dose only: no steady state, active metabolites or acute tolerance.

Reproduce: `python scripts/validate_pharmacokinetics.py` writes `checkpoints/pk_validation.json`.

## Learning and choice: Parkinson's and anxiety (v0.1)

[`learning.py`](src/brainnn/learning.py) adds the layer the model lacked: a reinforcement learner whose parameters are derived from the neuromodulator state rather than set freely. Learning from better-than-expected outcomes scales with dopamine bursts, learning from worse-than-expected outcomes with how deep dopamine dips can go, choice noise with precision, and the learning rate rises with phasic norepinephrine when outcomes become surprising. Two conditions use it. Neither reproduces its published signature at the published size.

**Parkinson's disease, on and off medication.** Parkinson's is modelled as low tonic dopamine with small bursts, levodopa as raised tone plus a floor under dips. *Prediction tested:* [Frank, Seeberger & O'Reilly (2004)](https://doi.org/10.1126/science.1102941), where patients off medication are relatively better at avoiding the worst option, patients on medication at choosing the best, with controls in between.

| Group (1,500 simulated each) | Choose best | Avoid worst | Difference [95% CI] |
|---|---:|---:|---:|
| Control | 0.632 | 0.620 | +0.011 [+0.002, +0.021] |
| Parkinson's, off medication | 0.630 | 0.634 | −0.004 [−0.014, +0.006] |
| Parkinson's, on medication | 0.636 | 0.608 | +0.028 [+0.019, +0.037] |

The direction is right and controls sit between the patient groups, but the effect is d of about 0.2 against roughly 1.0 in the paper (converted from its F statistic), and patients off medication show no avoidance advantage, so there is no crossover. A study the size of the original, 9 per group, would detect the simulated effect 6% of the time. The direction is not guaranteed by the mapping: the same learning rates in a single-value learner reverse the effect, so it depends on the opponent Go/NoGo architecture. Open data from a related task ([OpenNeuro ds003506](https://openneuro.org/datasets/ds003506), 28 patients on and off medication) point the same way at about three times the model's size, with a confidence interval that includes zero.

**Anxiety as volatility mis-estimation.** Trait anxiety raises tonic norepinephrine, which blunts the phasic response to unexpected uncertainty. *Prediction tested:* [Browning et al. (2015)](https://doi.org/10.1038/nn.3961), where more anxious people adjust their learning rate less when the environment becomes volatile (r = −0.42, n = 30). Inside the model the adjustment does shrink with anxiety (r of about −0.2), but on the published measure, a learning rate fitted to 90 choices per block, the relationship disappears (r of about 0; as strong as −0.42 in 2% of simulated studies). The model also predicts a lower average learning rate and noisier choices with anxiety, neither of which the paper found. Not reproduced.

One rule had to be replaced during development and is documented in the module: the first unexpected-uncertainty signal did not raise the learning rate under volatility at all. Reproduce: `python scripts/validate_parkinsons.py`, `python scripts/validate_anxiety.py`.

## Synesthesia (v0.2)

A grapheme-colour model ([`synesthesia/grapheme_color.py`](src/brainnn/synesthesia/grapheme_color.py)): letter glyphs go through the visual encoder, and a one-way Hebbian lateral connection links it to colour units. The connection starts near zero and is trained by a learning rule, then pruned. Three mechanisms from the literature are separate, switchable parameters: failure of developmental pruning, disinhibited feedback, and extra initial wiring.

**Prediction tested.** The [Synesthesia Battery](https://doi.org/10.1016/j.jneumeth.2006.07.012) consistency test, where a score below 1.0 marks a synesthete and controls score around 2, with the largest open dataset for comparison ([Witthoft, Winawer & Eagleman 2015](https://doi.org/10.1371/journal.pone.0118996); 6,588 synesthetes, data at [Zenodo](https://doi.org/10.5281/zenodo.14285)).

| Regime (200 simulated people each, no coloured letters shown) | Median consistency score | Below cutoff 1.0 | Speeded congruency accuracy |
|---|---:|---:|---:|
| Control | 1.78 | 0% | 0.69 |
| Pruning failure | 0.90 | 68% | 0.87 |
| Disinhibited feedback | 1.56 | 5% | 0.76 |
| Extra initial wiring | 1.81 | 0% | 0.71 |
| *Real synesthetes / controls* | *0.676 / about 2* | | *0.94 / 0.67* |

**What this does and does not show.** With no colour exposure at all, simulated people whose letter-to-colour connections escape pruning develop mappings that are consistent within a person and different between people (between-person colour distance 1.13 against 1.05 in the real data). Pruning failure is the only single mechanism that reaches the Battery criterion; that the other two do not follows partly from how pruning is implemented here, so it is a property of this model rather than evidence about the brain. Several things are built in and are not findings: training on the Fisher-Price magnet colours reproduces them, and the sign of the Stroop-like congruency effect is close to guaranteed by the architecture. The model fails on population structure: it uses too few colours per person (5.4 against 8.8), letter pairs share a colour twice as often as in real data, and well-known regularities such as A being red do not appear unless trained in. All parameters are hand-set, and they were adjusted during development with the consistency scores in view.

The dataset holds one colour per letter per person, not the repeated picks, so real consistency scores could not be recomputed; the comparison values above are the published ones. The older multi-layer `SynestheticNet` is not trained by this rule and its weights remain random. Reproduce: `python scripts/validate_synesthesia.py`.

## IC-LEM: closed-loop implant simulation (v0.2)

A spiking model of the amygdala-prefrontal circuit with a simulated implant that senses, decides and stimulates ([`src/brainnn/implant/`](src/brainnn/implant/)). The first version's result was largely built in: stimulation was a hand-set current that silenced the target cells directly. It has been rebuilt as a controlled in-silico experiment:

- **Circuit:** conductance-based neurons (principal cells, fast-spiking interneurons, prefrontal inputs) with synaptic and membrane parameters read from published amygdala models ([Vlachos et al. 2011](https://doi.org/10.1371/journal.pcbi.1001104); [Feng et al. 2019](https://doi.org/10.1523/ENEURO.0388-18.2018)). Prefrontal input excites interneurons, which inhibit principal cells. Without tuning, healthy principal cells fire at 1.3 Hz and interneurons at 14 Hz, inside the ranges those models target.
- **Stimulation** reaches neurons through the electrode's computed field, not a uniform current; focusing uses current steering between contacts.
- **Sensing** is band power of a local-field-potential proxy, with the stimulation artifact and blanking modelled.
- **Controllers:** on/off threshold, dual threshold with ramping, and proportional-integral.

**Question tested.** Does stimulating only when the biomarker calls for it beat the same energy delivered blindly? Each controller is compared with no stimulation, continuous stimulation at matched energy, and its own stimulation pattern replayed at the wrong times (10 seeds × 40 s).

| Condition | Time in healthy band [95% CI] | Energy (µJ/s) |
|---|---:|---:|
| Healthy circuit | 94.5% [93.9, 95.3] | 0 |
| Pathological, no stimulation | 67.6% [61.9, 73.2] | 0 |
| Closed loop, on/off | 63.1% [57.0, 69.2] | 197 |
| Closed loop, dual threshold | 57.3% [50.9, 63.9] | 207 |
| Continuous, energy-matched | 3.8% [3.1, 4.5] | matched |
| Same pattern at the wrong times | 42.7% [35.2, 49.9] | matched |

**What this does and does not show.** Contingent stimulation is much better than the same energy delivered non-contingently: 59 points [53, 66] more time in band than continuous stimulation and 20 [18, 23] more than the replayed pattern. But no controller beats doing nothing; on/off is 4.5 points [3.8, 5.2] *worse* than no stimulation. Stimulating through the weakened top-down pathway lowers principal-cell firing during pathological episodes from 9.5 to 7.0 Hz, which is still well above the healthy band, so time above band barely moves, and the stimulation over-suppresses the quiet periods in between. Closed-loop control wins against open-loop by doing less of that damage, not by treating the episodes. Modelling the artifact matters: without blanking the controller latches on (99% duty, 5% in band).

Current steering recruits the target population with no off-target recruitment in this geometry, at about twice the energy per pulse of the nearest single contact, which recruits 6.7% off-target. The original four-corner "phased array" gives an essentially flat field.

This is a model result under an assumed pathology, an assumed healthy band and an assumed geometry, not evidence of efficacy. The advantage over open loop depends on the lower edge of that band, which was a design choice, and no sensitivity analysis over it has been run. Reproduce: `python scripts/run_iclem.py` writes `checkpoints/iclem_results.json`.

## SynapseFlow sandbox

A simulation of a 10×10 microelectrode array in primary visual cortex driven by sound ([`simulation/sandbox.py`](simulation/sandbox.py); `streamlit run simulation/app.py`). Earlier versions described "seeing sounds as colours" across six brain areas with an invented response model; that has been replaced with published pieces:

- **Stimulation** is charge-balanced biphasic pulse trains with the parameters used in a human visual-cortex implant study (Fernández et al. 2021, *J Clin Invest*: 170 µs per phase, 300 Hz, thresholds 66.8 ± 36.5 µA).
- **Safety limits** depend on electrode size, following Cogan et al. (2016).
- **The percept** uses the Dynaphos phosphene model ([van der Grinten et al. 2024](https://doi.org/10.7554/eLife.85812)) for phosphene location, size, threshold and brightness, cross-checked numerically against the `pulse2percept` library.

Percepts are achromatic phosphenes, not colours. Two findings came out of putting real numbers in. Any stimulation that evokes a phosphene in this model exceeds the roughly 4 nC per phase microelectrode damage threshold from animal studies, a tension that exists in the literature itself, and the sandbox reports it rather than hiding it. And model thresholds run lower than measured (median 45.5 µA against 66.8 µA). Still illustrative: the mapping from audio bands to electrodes, the 14-day amplitude ramp, the array placement, and the learning curve, whose time scale is borrowed from cochlear-implant word scores because no learning time course for a visual-cortex device was found. Not a device design.

## Roadmap

- [x] Cross-subject transformer prototype with LOSO evaluation
- [x] FiLM neuromodulator conditioning (Dayan-corrected)
- [x] Shuffle-control ablation run under LOSO — null result with EEG-derived state proxies
- [x] Forward-model EEG simulator with a known state; shows the first ablation could not have detected a modest effect
- [x] Re-test conditioning with a measured state (pupil) and joint training: gain is class leakage, no trial-specific benefit
- [ ] Test conditioning with a manipulated or slow-moving state and a leak-free label
- [x] Interactive dashboard with attention + logit lens visualization
- [x] Peter Dayan design review
- [x] Independent literature synthesis
- [x] ADHD phenotypes with tonic/phasic dopamine, attentional lapses, and medication modifiers
- [x] Reaction-time validation against the ex-Gaussian ADHD signature (ordering reproduced; τ magnitude overproduced)
- [x] Sleep deprivation as a state, tested against PVT effect sizes (ordering reproduced; magnitudes about 2x too large)
- [x] Single-dose pharmacokinetics for the nine medications (label-based; durations overshoot)
- [x] Reinforcement-learning layer with Parkinson's and anxiety simulations (directions only; published effect sizes not reproduced)
- [x] SynapseFlow sandbox rebuilt on published stimulation, safety and phosphene models
- [x] Grapheme-colour synesthesia model trained by a Hebbian rule, checked against the Synesthesia Battery criterion
- [x] IC-LEM rebuilt with published circuit parameters and energy-matched controls (closed loop beats open loop, not sham)
- [ ] IC-LEM sensitivity analysis over the healthy band, pathology strength and stimulation amplitude
- [ ] Cumulative sleep debt, so that partial sleep restriction produces a deficit
- [x] First fit to participant data (UCLA CNP adults): no detectable group difference; between-person spread now known
- [ ] Test the model on a child sample with a continuous-performance task, where the published effect lives
- [ ] Re-derive phenotypes for the diffusion RT rule so that d(τ) lands in the meta-analytic band with lapses, not jitter or a drift gap, carrying the tail
- [ ] Pupillometry integration to replace EEG-based NE proxy ([Joshi et al. 2016](https://doi.org/10.1016/j.neuron.2015.11.028))
- [ ] Within-subject cognitive-load manipulation validation
- [ ] Scale to Meta Brain2Qwerty-tier public MEG datasets
- [ ] First manuscript draft

## Honesty about neuromodulator markers

Not all three markers are equally grounded. From the module-level docstring in [`neuromod_decoder.py`](src/brainnn/bci/neuromod_decoder.py):

| Neuromodulator | Real-time marker | Status |
|---|---|---|
| **Norepinephrine (NE)** | Pupillometry [Joshi et al. 2016] | Validated. Current code uses EEG-alpha as *distal* proxy. |
| **Acetylcholine (ACh)** | No validated real-time marker | Current code uses signal variance as a *theoretical placeholder*. |
| **Dopamine (DA)** | None [Berke 2018] | Current code uses `0.5` default. DA is a knob to test pharmacologically, not to infer from EEG. |

The paper direction must surface this hierarchy — DA/ACh are *conditioned on*, not *measured*.

## Citation

Not yet published. If you use the code or refer to this work, please cite:

```bibtex
@software{akarsu2026brainnn,
  author = {Akarsu, Umut},
  title  = {brainnn: neuromodulator-conditioned brain-computer interface decoding},
  year   = {2026},
  url    = {https://github.com/umutakarsu/brainnn}
}
```

## License

MIT. See [`LICENSE`](LICENSE).

---

*Built by [Umut Akarsu](https://github.com/umutakarsu). If this is interesting to you, contact me — I am looking for collaborators, mentors, and a home for this in a computational neuroscience or BCI research group starting fall 2026.*
