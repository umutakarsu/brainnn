"""Tests for the forward-model EEG simulator (synthetic only, no downloads)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from brainnn.eeg.forward_sim import (
    BNCI_CH_NAMES, CLASS_NAMES, SMR_NAMES, ForwardEEGSimulator, ForwardSimConfig,
    bursty_rhythm, class_gain_table, load_leadfield, simulate_decoding_dataset,
    to_decoding_epochs,
)

CH = list(BNCI_CH_NAMES)
FS = 250.0


def band_power(x: np.ndarray, lo: float, hi: float, t0: float, t1: float, tmin: float = -2.0) -> np.ndarray:
    """Mean band power per (trial, channel) in a time window."""
    sos = butter(4, (lo, hi), btype="band", fs=FS, output="sos")
    p = sosfiltfilt(sos, x.astype(np.float64), axis=-1) ** 2
    return p[..., int((t0 - tmin) * FS):int((t1 - tmin) * FS)].mean(-1)


def strong_subject(sim: ForwardEEGSimulator, subject: int = 1, depth: float = 0.7):
    """A subject with a deep ERD and equally strong rhythms in every patch."""
    sp = sim.sample_subject(subject)
    return replace(sp, erd_depth=np.full(sim.cfg.n_classes, depth),
                   mu_amp={n: 25.0 for n in SMR_NAMES}, beta_amp={n: 18.0 for n in SMR_NAMES})


@pytest.fixture(scope="module")
def clean_cfg() -> ForwardSimConfig:
    # no artifacts, canonical anatomy and class pattern, no trial-to-trial ERD variation
    return ForwardSimConfig(seed=3, artifacts=False, location_jitter_mm=0.0,
                            orientation_jitter_deg=0.0, erd_trial_sd=0.0, state_effect=0.0,
                            pattern_idiosyncrasy=0.0)


# ---------------------------------------------------------------------------
# Shapes, montage, determinism
# ---------------------------------------------------------------------------

def test_leadfield_matches_bnci_montage():
    lf = load_leadfield()
    assert lf.ch_names == CH and len(CH) == 22
    assert lf.gain.shape[0] == 23 and lf.gain.shape[2] == 3          # 22 EEG + reference
    assert lf.gain.shape[1] == lf.src_pos.shape[0] == lf.src_nn.shape[0]
    assert np.allclose(np.linalg.norm(lf.src_nn, axis=1), 1.0, atol=1e-4)
    # left-hemisphere sources have negative x; C3 is left of C4
    assert lf.src_pos[lf.hemi == 0, 0].mean() < 0 < lf.src_pos[lf.hemi == 1, 0].mean()
    assert lf.ch_pos[CH.index("C3"), 0] < 0 < lf.ch_pos[CH.index("C4"), 0]


def test_output_shapes_and_metadata():
    sim = ForwardEEGSimulator(ForwardSimConfig(seed=0))
    d = sim.simulate(subjects=2, n_sessions=2, n_trials=12)
    assert d.X.shape == (48, 22, 1500) and d.X.dtype == np.float32
    assert d.ch_names == CH and d.class_names == list(CLASS_NAMES)
    for arr in (d.y, d.subject, d.session, d.state, d.trial, d.truth["erd_depth"]):
        assert arr.shape == (48,)
    assert set(d.subject) == {1, 2} and set(d.session) == {0, 1}
    assert np.bincount(d.y[:12]).tolist() == [3, 3, 3, 3]            # balanced within session
    assert d.times[0] == -2.0 and np.isclose(d.times[-1], 4.0 - 1 / FS)
    assert np.isfinite(d.X).all()

    e = to_decoding_epochs(d)
    assert e.X.shape == (48, 22, 751)                                # as load_bnci_subject
    assert np.isclose(e.times[0], 0.5) and np.isclose(e.times[-1], 3.5)
    for s in (1, 2):
        assert np.allclose(e.X[e.subject == s].std(axis=(0, 2)), 1.0, atol=1e-3)


def test_two_class_mode():
    d = ForwardEEGSimulator(ForwardSimConfig(seed=0, n_classes=2)).simulate(1, 1, 8)
    assert d.class_names == ["left_hand", "right_hand"] and set(d.y) == {0, 1}


def test_deterministic_under_seed():
    a = ForwardEEGSimulator(ForwardSimConfig(seed=5)).simulate(2, 1, 8)
    b = ForwardEEGSimulator(ForwardSimConfig(seed=5)).simulate(2, 1, 8)
    c = ForwardEEGSimulator(ForwardSimConfig(seed=6)).simulate(2, 1, 8)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.y, b.y) and np.array_equal(a.state, b.state)
    assert not np.array_equal(a.X, c.X)


def test_subject_independent_of_which_others_are_generated():
    a = ForwardEEGSimulator(ForwardSimConfig(seed=5)).simulate([1, 2, 3], 1, 8)
    b = ForwardEEGSimulator(ForwardSimConfig(seed=5)).simulate([3], 1, 8)
    assert np.array_equal(a.X[a.subject == 3], b.X)


def test_subjects_and_sessions_differ():
    sim = ForwardEEGSimulator(ForwardSimConfig(seed=0))
    s1, s2 = sim.sample_subject(1), sim.sample_subject(2)
    assert s1.mu_freq != s2.mu_freq and s1.exponent != s2.exponent
    assert not np.allclose(s1.patch_topo["hand_L"], s2.patch_topo["hand_L"])
    a, b = sim.simulate_session(s1, 0, 8), sim.simulate_session(s1, 1, 8)
    assert not np.array_equal(a.X, b.X) and not np.array_equal(a.state, b.state)


# ---------------------------------------------------------------------------
# Forward model and rhythms
# ---------------------------------------------------------------------------

def test_hand_patches_project_to_the_right_side(clean_cfg):
    sp = ForwardEEGSimulator(clean_cfg).sample_subject(1)
    ref = lambda v: np.abs(v[:22] - v[22])
    left, right = ref(sp.patch_topo["hand_L"]), ref(sp.patch_topo["hand_R"])
    lch = [CH.index(c) for c in ("FC3", "C5", "C3", "C1", "CP3")]
    rch = [CH.index(c) for c in ("FC4", "C6", "C4", "C2", "CP4")]
    assert left[lch].mean() > 1.5 * left[rch].mean()
    assert right[rch].mean() > 1.5 * right[lch].mean()


def test_rhythms_are_bursty_and_not_phase_locked():
    rng = np.random.default_rng(0)
    x = bursty_rhythm(rng, (400,), 1500, FS, freq=10.5, bandwidth=1.0, burst_sd=0.5, burst_rate=0.8)
    assert abs(x.var() - 1.0) < 0.15                                  # unit power
    env = np.abs(hilbert(x, axis=-1))[:, 100:-100]
    assert env.std() / env.mean() > 0.5                               # a constant sine gives 0
    f, P = welch(x, FS, nperseg=1000)
    assert abs(f[P.mean(0).argmax()] - 10.5) < 0.6
    # random phase: the trial average is far smaller than a single trial
    assert x.mean(0).std() < 0.15 * x.std()


def test_noise_is_spatially_correlated():
    # background and rhythms off: what remains is electrode noise at 22
    # electrodes minus the shared reference electrode's noise
    cfg = ForwardSimConfig(seed=0, artifacts=False, bg_psd_pivot=1e-12, mu_amp=0.0,
                           beta_amp=0.0, alpha_amp=0.0)
    d = ForwardEEGSimulator(cfg).simulate(1, 1, 10)
    C = np.corrcoef(d.X.transpose(1, 0, 2).reshape(22, -1))
    off = C[~np.eye(22, dtype=bool)]
    assert 0.4 < off.mean() < 0.6                                     # theory: 0.5


def test_background_spectrum_is_one_over_f(clean_cfg):
    cfg = replace(clean_cfg, mu_amp=0.0, beta_amp=0.0, alpha_amp=0.0, electrode_noise=0.0)
    sim = ForwardEEGSimulator(cfg)
    sp = sim.sample_subject(1)
    d = sim.simulate_session(sp, 0, 40)
    f, P = welch(d.X.astype(np.float64), FS, nperseg=1000, axis=-1)
    m = (f >= 3) & (f <= 40)
    slope = np.polyfit(np.log10(f[m]), np.log10(P.mean((0, 1))[m]), 1)[0]
    assert abs(-slope - sp.exponent) < 0.1


# ---------------------------------------------------------------------------
# ERD
# ---------------------------------------------------------------------------

def test_class_gain_table():
    cfg = ForwardSimConfig()
    mu, beta, alpha = class_gain_table(cfg)
    col = {n: i for i, n in enumerate(SMR_NAMES)}
    L, R = CLASS_NAMES.index("left_hand"), CLASS_NAMES.index("right_hand")
    FEET, TONGUE = CLASS_NAMES.index("feet"), CLASS_NAMES.index("tongue")
    for t in (mu, beta):                                               # contralateral dominant
        assert t[L, col["hand_R"]] == 1.0 and 0 < t[L, col["hand_L"]] < 1
        assert t[R, col["hand_L"]] == 1.0 and 0 < t[R, col["hand_R"]] < 1
    assert beta[FEET, col["foot_L"]] == 1.0 and mu[FEET, col["foot_R"]] > 0
    assert mu[TONGUE, col["tongue_R"]] > 0
    assert mu[FEET, col["hand_L"]] < 0 and mu[TONGUE, col["hand_R"]] < 0   # surround enhancement
    assert alpha[L] == alpha[R] == 0 and alpha[FEET] > 0 and alpha[TONGUE] > 0
    mu2, _, _ = class_gain_table(ForwardSimConfig(n_classes=2))
    assert mu2.shape == (2, 6) and mu2[0, col["hand_R"]] == 1.0


@pytest.fixture(scope="module")
def erd_session(clean_cfg):
    sim = ForwardEEGSimulator(clean_cfg)
    return sim.simulate_session(strong_subject(sim), 0, 160)


@pytest.mark.parametrize("band", [(8.0, 13.0), (16.0, 26.0)])
def test_erd_lowers_band_power_contralaterally(erd_session, band):
    d = erd_session
    base = band_power(d.X, *band, -1.5, -0.25)
    task = band_power(d.X, *band, 1.0, 3.5)
    c3 = [CH.index("C3"), CH.index("CP3")]                             # left hand area
    c4 = [CH.index("C4"), CH.index("CP4")]                             # right hand area
    L, R = CLASS_NAMES.index("left_hand"), CLASS_NAMES.index("right_hand")
    change = lambda cls, ch: task[d.y == cls][:, ch].mean() / base[d.y == cls][:, ch].mean() - 1.0
    # power goes DOWN during imagery (the old generator's "ERD" raised it)
    assert change(L, c4) < -0.15 and change(R, c3) < -0.15
    # ... and, for mu, more on the contralateral side (beta ERD is modelled as
    # nearly bilateral, erd_ipsi_fraction_beta = 0.8)
    if band[0] < 13:
        assert change(L, c4) < change(L, c3) - 0.05
        assert change(R, c3) < change(R, c4) - 0.05
    else:
        assert change(L, c3) < -0.05 and change(R, c4) < -0.05


def test_no_erd_before_the_cue_and_none_at_zero_depth(clean_cfg):
    sim = ForwardEEGSimulator(clean_cfg)
    sp0 = strong_subject(sim, depth=0.0)
    sp1 = strong_subject(sim, depth=0.7)
    a, b = sim.simulate_session(sp0, 0, 40), sim.simulate_session(sp1, 0, 40)
    pre = slice(0, int(1.0 * FS))                                     # -2 .. -1 s
    assert np.allclose(a.X[..., pre], b.X[..., pre], atol=1e-3)       # identical before the cue
    assert not np.allclose(a.X[..., -250:], b.X[..., -250:], atol=1e-3)
    # depth 0: imagery-window mu power equals baseline up to sampling noise
    base, task = band_power(a.X, 8, 13, -1.5, -0.25), band_power(a.X, 8, 13, 1.0, 3.5)
    assert abs(task.mean() / base.mean() - 1.0) < 0.1
    # hand imagery removes power; feet/tongue imagery also enhances posterior alpha
    hands = np.isin(a.y, [CLASS_NAMES.index("left_hand"), CLASS_NAMES.index("right_hand")])
    task_b = band_power(b.X, 8, 13, 1.0, 3.5)
    assert (task_b[hands].mean(0) < task[hands].mean(0)).all()            # at every channel
    poz, tongue = CH.index("POz"), a.y == CLASS_NAMES.index("tongue")
    assert task_b[tongue, poz].mean() > 1.2 * task[tongue, poz].mean()


def test_erd_is_induced_not_evoked(erd_session):
    """The class difference lives in power, not in a phase-locked template."""
    d = erd_session
    sos = butter(4, (8.0, 13.0), btype="band", fs=FS, output="sos")
    x = sosfiltfilt(sos, d.X[d.y == CLASS_NAMES.index("left_hand"), CH.index("C4")].astype(np.float64), axis=-1)
    assert (x.mean(0) ** 2).mean() < 0.1 * (x ** 2).mean()


# ---------------------------------------------------------------------------
# Latent state
# ---------------------------------------------------------------------------

def test_arousal_has_session_offsets_and_slow_drift():
    sim = ForwardEEGSimulator(ForwardSimConfig(seed=1))
    d = sim.simulate(subjects=6, n_sessions=2, n_trials=60)
    assert 0.5 < d.state.std() < 1.6
    lag1 = []
    for s in np.unique(d.subject):
        for k in (0, 1):
            a = d.state[(d.subject == s) & (d.session == k)]
            lag1.append(np.corrcoef(a[:-1], a[1:])[0, 1])
    assert np.mean(lag1) > 0.6                                        # slow within session
    means = [d.state[(d.subject == s) & (d.session == k)].mean() for s in np.unique(d.subject) for k in (0, 1)]
    assert np.std(means) > 0.2                                        # sessions differ


def _paired_sessions(effect: float, n: int = 60, **kw):
    """Same subject, same noise draws, arousal forced to -1.5 and +1.5."""
    cfg = ForwardSimConfig(seed=2, artifacts=False, state_effect=effect, erd_trial_sd=0.0,
                           pattern_idiosyncrasy=0.0, **kw)
    sim = ForwardEEGSimulator(cfg)
    sp = strong_subject(sim, depth=0.4)
    y = np.tile(np.arange(4), n // 4)
    lo = sim.simulate_session(sp, 0, y=y, arousal=np.full(n, -1.5))
    hi = sim.simulate_session(sp, 0, y=y, arousal=np.full(n, 1.5))
    return lo, hi, sp


def test_state_changes_what_it_claims_to():
    lo, hi, sp = _paired_sessions(1.0)
    # 1. posterior alpha: lower when aroused (baseline window, POz)
    poz = CH.index("POz")
    assert band_power(hi.X, 8, 13, -2, 0)[:, poz].mean() < 0.8 * band_power(lo.X, 8, 13, -2, 0)[:, poz].mean()
    # 2. ERD: deeper when aroused, in the generating parameter and in the signal
    assert (hi.truth["erd_depth"] > lo.truth["erd_depth"]).all()
    c4, L = CH.index("C4"), CLASS_NAMES.index("left_hand")
    def erd(d):
        m = d.y == L
        return band_power(d.X, 8, 13, 1.0, 3.5)[m, c4].mean() / band_power(d.X, 8, 13, -1.5, -0.25)[m, c4].mean() - 1
    assert erd(hi) < erd(lo) - 0.05
    # 3. aperiodic exponent: flatter when aroused
    assert np.allclose(lo.truth["exponent"] - hi.truth["exponent"], 2 * 1.5 * 0.10)
    def slope(d):
        f, P = welch(d.X[..., :500].astype(np.float64), FS, nperseg=500, axis=-1)
        m = ((f >= 2) & (f <= 6)) | ((f >= 30) & (f <= 45))
        return -np.polyfit(np.log10(f[m]), np.log10(P.mean((0, 1))[m]), 1)[0]
    assert slope(lo) > slope(hi) + 0.1
    # 4. noise: more broadband high-frequency power when aroused
    assert (hi.truth["noise_gain"] > lo.truth["noise_gain"]).all()
    assert band_power(hi.X, 60, 100, -2, 4).mean() > 1.2 * band_power(lo.X, 60, 100, -2, 4).mean()


def test_each_state_effect_can_be_switched_off_separately():
    from brainnn.eeg.forward_sim import StateEffects
    only_alpha = StateEffects(alpha_amp=0.25, mu_amp=0.0, erd_depth=0.0, exponent=0.0, noise=0.0)
    lo, hi, _ = _paired_sessions(1.0, n=24, effects=only_alpha)
    assert np.array_equal(lo.truth["erd_depth"], hi.truth["erd_depth"])
    assert np.array_equal(lo.truth["exponent"], hi.truth["exponent"])
    assert not np.array_equal(lo.X, hi.X)
    fz, poz = CH.index("Fz"), CH.index("POz")
    diff = (hi.X.astype(np.float64) - lo.X).std(axis=(0, 2))
    assert diff[poz] > 2 * diff[fz]                                   # the change is posterior


def test_zero_effect_size_makes_signal_independent_of_state():
    lo, hi, _ = _paired_sessions(0.0, n=24)
    assert np.array_equal(lo.X, hi.X)                                 # bit-identical
    assert not np.array_equal(lo.state, hi.state)                     # the label still differs
    for k in ("alpha_gain", "mu_gain", "erd_scale", "noise_gain"):
        assert np.all(lo.truth[k] == 1.0) and np.all(hi.truth[k] == 1.0)

    # and with the natural arousal process: state carries no information about X
    d = simulate_decoding_dataset(ForwardSimConfig(seed=4, state_effect=0.0), subjects=1,
                                  n_sessions=1, n_trials=120, zscore=False)
    logp = np.log(d.X.astype(np.float64).var(-1))                     # (trials, channels)
    r = [abs(np.corrcoef(logp[:, c], d.state)[0, 1]) for c in range(22)]
    assert max(r) < 0.3                                               # chance level for n=120
    d1 = simulate_decoding_dataset(ForwardSimConfig(seed=4, state_effect=2.0), subjects=1,
                                   n_sessions=1, n_trials=120, zscore=False)
    logp1 = np.log(d1.X.astype(np.float64).var(-1))
    assert np.array_equal(d.state, d1.state) and np.array_equal(d.y, d1.y)
    assert max(abs(np.corrcoef(logp1[:, c], d1.state)[0, 1]) for c in range(22)) > 0.4


def test_state_effect_does_not_change_design_or_subjects():
    a = ForwardEEGSimulator(ForwardSimConfig(seed=7, state_effect=0.0))
    b = ForwardEEGSimulator(ForwardSimConfig(seed=7, state_effect=3.0))
    sa, sb = a.sample_subject(2), b.sample_subject(2)
    assert sa.mu_freq == sb.mu_freq and np.array_equal(sa.bg_mix, sb.bg_mix)
    da, db = a.simulate_session(sa, 0, 16), b.simulate_session(sb, 0, 16)
    assert np.array_equal(da.y, db.y) and np.array_equal(da.state, db.state)


# ---------------------------------------------------------------------------
# Legacy generator still works
# ---------------------------------------------------------------------------

def test_legacy_generator_api_unchanged():
    from brainnn.eeg import SyntheticEEGConfig, SyntheticMotorImagery
    with pytest.warns(DeprecationWarning):
        gen = SyntheticMotorImagery(SyntheticEEGConfig(seed=0))
    X, y = gen.generate(10)
    assert X.shape == (10, 22, 256) and y.shape == (10,)
