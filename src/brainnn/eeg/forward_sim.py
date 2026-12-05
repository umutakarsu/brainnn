"""Forward-model motor-imagery EEG simulator with a known latent state.

This replaces the sine-sum generator in ``brainnn.eeg.synthetic`` for any
experiment whose conclusion depends on the signal looking like EEG.

What is simulated
    Sources live on the fsaverage cortical surface and reach the scalp through
    an MNE BEM forward solution for the 22 EEG channels of BNCI2014_001
    (BCI Competition IV-2a), referenced to the left mastoid as in that
    recording. The leadfield is precomputed by
    ``scripts/build_synthetic_leadfield.py`` and shipped as a small ``.npz``.

    - Aperiodic background: spatially smooth cortical activity over the whole
      cortex with a 1/f^chi spectrum, plus extra aperiodic activity at the
      reference site (``ref_site_ratio``; phenomenological, tuned so the
      channel covariance has the dominant common mode seen in the recordings).
    - Sensorimotor rhythms: bursty (narrow-band noise, slowly gated) mu and
      beta in six gyral-crown patches: hand, foot and face/tongue area of each
      hemisphere.
    - Posterior alpha: bursty alpha in occipito-parietal patches.
    - Motor imagery: after the cue the *amplitude* of the mu/beta sources is
      multiplied by ``1 - weight * depth`` (event-related desynchronisation,
      ERD, for positive weights). Hand imagery: contralateral ERD with a
      weaker ipsilateral one. Feet and tongue: ERD in their own patches, mu
      enhancement in the hand areas and a posterior alpha increase, as in the
      group maps of BNCI2014_001. Each subject perturbs this pattern
      (``pattern_idiosyncrasy``), so part of what separates the classes within
      a subject does not transfer to other subjects.
    - Noise: electrode noise at every electrode *including the reference*
      (so it is spatially correlated after referencing), tonic and burst
      EMG, blinks and slow drift. EMG, blinks and drift use phenomenological
      scalp patterns, not the forward model.
    - Subjects differ in patch location and orientation, rhythm frequency and
      amplitude, ERD depth and pattern, aperiodic exponent, background source
      map and gain. Sessions differ in channel gains, noise level and rhythm
      amplitude.

Calibration
    Amplitudes, the class pattern weights, ERD depth and its variability,
    and the anatomical jitter were tuned by hand (simulator seed 0) until
    spectra, ERD maps, covariance eigenspectrum and CSP+LDA accuracy were
    close to BNCI2014_001. ``scripts/check_synthetic_realism.py`` reports the
    comparison on a different seed. The state effects were not calibrated to
    anything; they are assumptions.

Latent state
    Each trial has a scalar ``arousal`` (roughly unit variance): subject
    offset + session offset + within-session AR(1) + time-on-task decline.
    It modulates four quantities, each with its own coefficient in
    :class:`StateEffects`, all scaled by ``ForwardSimConfig.state_effect``
    (0 switches every state effect off; the arousal values themselves are
    unchanged, so they become a pure nuisance label).

What this is not
    The state effects are assumptions with adjustable sizes. The simulator is
    a controlled testbed for decoding methods; results obtained on it say what
    would follow *if* EEG behaved this way, not that it does. Not modelled:
    evoked responses to the cue, non-sinusoidal mu and its harmonics,
    travelling or coupled sources, continuity between trials, eye movements
    other than blinks, line noise, bad channels.

Trials within a session are generated independently given their parameters;
only the arousal trajectory links them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

LEADFIELD_PATH = Path(__file__).resolve().parent / "data" / "fsaverage_bnci22_leadfield.npz"

# EEG channels of BNCI2014_001, in dataset order (checked against the MOABB
# raw files by scripts/build_synthetic_leadfield.py).
BNCI_CH_NAMES = (
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
)
REFERENCE_CH = "M1"  # left mastoid

# Sorted alphabetically, matching brainnn.bci.datasets.load_bnci_subject.
CLASS_NAMES = ("feet", "left_hand", "right_hand", "tongue")

# Patch centres in fsaverage surface-RAS millimetres (approximately MNI).
# Approximate anatomical landmarks written down from memory of the motor
# homunculus, not taken from an atlas or fitted to data: hand area of the
# central region, paracentral lobule (foot), ventral precentral gyrus
# (face/tongue), and occipito-parietal alpha generators. Each subject jitters
# them, and patches use the nearest gyral-crown vertices.
SMR_PATCHES = {
    "hand_L": (-38.0, -24.0, 58.0),
    "hand_R": (38.0, -24.0, 58.0),
    "foot_L": (-7.0, -32.0, 68.0),
    "foot_R": (7.0, -32.0, 68.0),
    "tongue_L": (-56.0, -6.0, 28.0),
    "tongue_R": (56.0, -6.0, 28.0),
}
ALPHA_PATCHES = {
    "occ_L": (-18.0, -88.0, 18.0),
    "occ_R": (18.0, -88.0, 18.0),
    "par_L": (-24.0, -66.0, 50.0),
    "par_R": (24.0, -66.0, 50.0),
}
SMR_NAMES = tuple(SMR_PATCHES)


@dataclass
class StateEffects:
    """Effect of one unit (about 1 SD) of arousal, at ``state_effect = 1``.

    These are modelling assumptions with plausible directions, not measured
    values. Directions: drowsiness raises posterior alpha and steepens the
    aperiodic spectrum; an engaged subject produces a deeper ERD; muscle tone
    (EMG) rises with arousal.
    """

    alpha_amp: float = 0.25   # posterior alpha amplitude x exp(-k a)
    mu_amp: float = 0.10      # resting mu/beta amplitude   x exp(-k a)
    erd_depth: float = 0.25   # ERD depth                   x (1 + k a), clipped
    exponent: float = 0.10    # aperiodic exponent          - k a
    noise: float = 0.15       # electrode + EMG noise       x exp(+k a)


@dataclass
class ForwardSimConfig:
    seed: int = 0
    sfreq: float = 250.0
    tmin: float = -2.0          # epoch start relative to the cue (s)
    tmax: float = 4.0           # epoch end; imagery lasts until here
    n_classes: int = 4

    # --- latent state ---
    state_effect: float = 1.0
    effects: StateEffects = field(default_factory=StateEffects)
    arousal_subject_sd: float = 0.4
    arousal_session_sd: float = 0.5
    arousal_within_sd: float = 0.7
    arousal_ar: float = 0.97    # trial-to-trial autocorrelation within session
    arousal_decline: float = 0.5  # start-to-end drop within a session

    # --- aperiodic background ---
    exponent_mean: float = 1.15
    exponent_sd: float = 0.3
    aperiodic_pivot_hz: float = 15.0
    aperiodic_knee_hz: float = 0.7
    bg_psd_pivot: float = 0.5      # median channel PSD at the pivot, uV^2/Hz
    bg_psd_subject_sd: float = 0.25  # log-normal SD across subjects
    bg_coherence_mm: float = 20.0   # spatial smoothness of background sources
    bg_weight_sd: float = 0.8       # log-normal heterogeneity of the source map
    ref_site_ratio: float = 2.0     # extra aperiodic activity at the reference electrode,
                                    # as a multiple of the background PSD (sources the
                                    # cortical model lacks near the mastoid; phenomenological)

    # --- rhythms (patch dipole moments in nAm, RMS at rest) ---
    mu_amp: float = 19.0
    beta_amp: float = 12.0
    alpha_amp: float = 15.0
    amp_subject_sd: float = 0.3    # log-normal, shared by a subject's rhythms
    amp_patch_sd: float = 0.25      # log-normal, per patch
    foot_amp_scale: float = 0.7     # foot-area rhythms relative to hand/face areas
    mu_freq_mean: float = 10.8
    mu_freq_sd: float = 1.0
    beta_freq_mean: float = 21.0
    beta_freq_sd: float = 2.0
    alpha_freq_mean: float = 10.0
    alpha_freq_sd: float = 0.9
    mu_bandwidth: float = 1.0       # Gaussian SD of the spectral peak (Hz)
    beta_bandwidth: float = 2.5
    burst_sd: float = 0.5           # log-amplitude SD of the slow burst gate
    burst_rate_hz: float = 0.8      # gate bandwidth

    # --- motor imagery ---
    erd_depth_mean: float = 0.5    # amplitude reduction, subject mean
    erd_depth_sd: float = 0.12     # across subjects (truncated to [0.02, 0.8])
    erd_class_sd: float = 0.6      # log-normal, subject x class skill
    pattern_idiosyncrasy: float = 0.5  # SD of a per-subject perturbation of the class
                                    # pattern (every class x patch weight): individual
                                    # imagery patterns that do not transfer across subjects
    erd_trial_sd: float = 0.25      # relative trial-to-trial variation
    erd_beta_fraction: float = 1.0  # beta ERD depth relative to mu
    erd_ipsi_fraction: float = 0.45  # ipsilateral hand mu ERD relative to contra
    erd_ipsi_fraction_beta: float = 0.8  # beta ERD is nearly bilateral in BNCI2014_001
    feet_mu_weight: float = 0.4     # foot-area mu ERD relative to depth (beta: 1)
    tongue_weight: float = 0.35      # face-area mu/beta ERD relative to depth
    ers_hand_feet: float = 0.6      # hand-area mu enhancement during feet imagery
    ers_hand_tongue: float = 1.2    # ... and during tongue imagery
    alpha_ers_feet: float = 0.5     # posterior alpha enhancement during feet imagery
    alpha_ers_tongue: float = 0.9  # ... and during tongue imagery (all x depth)
    erd_onset: float = 0.45         # s after cue (mean), jittered per trial
    erd_onset_sd: float = 0.12
    erd_rise: float = 0.12          # logistic time constant (s)

    # --- anatomy ---
    patch_size: int = 10            # vertices per patch (ico-4, ~6 mm spacing)
    patch_min_radial: float = 0.5   # rhythm patches use gyral-crown vertices only:
                                    # normal within 60 deg of radial. Scalp ERD peaks
                                    # over the hand area, which sulcal-wall (tangential)
                                    # patches at the same location do not reproduce.
    location_jitter_mm: float = 10.0
    orientation_jitter_deg: float = 30.0

    # --- noise and artifacts (uV) ---
    electrode_noise: float = 0.4    # white, per electrode incl. reference
    emg_tonic: float = 0.6          # RMS at the most affected electrode
    emg_burst_prob: float = 0.08
    emg_burst_amp: float = 8.0
    blink_prob: float = 0.08
    blink_amp: float = 25.0         # peak at Fz
    drift_amp: float = 8.0          # RMS of <1 Hz drift
    artifacts: bool = True

    # --- subjects and sessions ---
    subject_gain_sd: float = 0.15    # log-normal overall scalp gain
    session_gain_sd: float = 0.08   # log-normal per-channel gain
    session_noise_sd: float = 0.25  # log-normal noise scale
    session_amp_sd: float = 0.15    # log-normal rhythm amplitude per patch

    def __post_init__(self) -> None:
        if self.n_classes not in (2, 4):
            raise ValueError("n_classes must be 2 (left/right hand) or 4")

    @property
    def n_times(self) -> int:
        return int(round((self.tmax - self.tmin) * self.sfreq))

    @property
    def class_names(self) -> tuple[str, ...]:
        return CLASS_NAMES if self.n_classes == 4 else ("left_hand", "right_hand")


@dataclass
class Leadfield:
    gain: np.ndarray      # (23, n_src, 3) V per A m; last row is the reference
    src_pos: np.ndarray   # (n_src, 3) m
    src_nn: np.ndarray    # (n_src, 3)
    hemi: np.ndarray      # (n_src,)
    ch_names: list[str]
    ch_pos: np.ndarray    # (23, 3) m

    @property
    def normal_gain(self) -> np.ndarray:
        """(23, n_src) gain for surface-normal dipoles, in uV per nAm."""
        return np.einsum("csk,sk->cs", self.gain, self.src_nn) * 1e-3


_LEADFIELD_CACHE: dict[str, Leadfield] = {}


def load_leadfield(path: Path | str = LEADFIELD_PATH) -> Leadfield:
    key = str(path)
    if key not in _LEADFIELD_CACHE:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"{path} not found; run scripts/build_synthetic_leadfield.py")
        d = np.load(path)
        _LEADFIELD_CACHE[key] = Leadfield(
            gain=d["gain"].astype(np.float64), src_pos=d["src_pos"].astype(np.float64),
            src_nn=d["src_nn"].astype(np.float64), hemi=d["hemi"].astype(int),
            ch_names=[str(n) for n in d["ch_names"]], ch_pos=d["ch_pos"].astype(np.float64))
    return _LEADFIELD_CACHE[key]


@dataclass
class SubjectParams:
    subject: int
    patch_topo: dict[str, np.ndarray]   # name -> (23,) uV per nAm, unreferenced
    bg_mix: np.ndarray                  # (23, 23) background mixing, uV/sqrt(Hz) at pivot
    bg_psd: float                       # median channel background PSD at the pivot
    exponent: float
    mu_freq: float
    beta_freq: float
    alpha_freq: float
    mu_amp: dict[str, float]            # per SMR patch, nAm
    beta_amp: dict[str, float]
    alpha_amp: dict[str, float]         # per alpha patch
    erd_depth: np.ndarray               # (n_classes,) mu amplitude reduction
    pattern_mu: np.ndarray              # (n_classes, 6) task weights, see class_gain_table
    pattern_beta: np.ndarray            # (n_classes, 6)
    pattern_alpha: np.ndarray           # (n_classes,)
    gain: float
    arousal_offset: float


@dataclass
class SimulatedEEG:
    """Simulated epochs plus everything that generated them.

    X is in microvolts, shape (n_trials, 22, n_times), referenced to M1.
    ``state`` is the true per-trial arousal. ``truth`` holds the per-trial
    quantities the state acted on.
    """

    X: np.ndarray
    y: np.ndarray
    subject: np.ndarray
    session: np.ndarray
    state: np.ndarray
    trial: np.ndarray
    truth: dict[str, np.ndarray]
    times: np.ndarray
    sfreq: float
    ch_names: list[str]
    class_names: list[str]
    subjects: dict[int, SubjectParams] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)


# ---------------------------------------------------------------------------
# Signal synthesis helpers
# ---------------------------------------------------------------------------

def synth_from_psd(rng: np.random.Generator, psd: np.ndarray, shape: tuple[int, ...],
                   n: int, sfreq: float) -> np.ndarray:
    """Gaussian noise with a given one-sided PSD (units^2/Hz).

    ``psd`` has the rfft frequency axis last and must broadcast against
    ``shape + (n // 2 + 1,)``. The DC bin is zeroed.
    """
    nf = n // 2 + 1
    spec = rng.standard_normal(shape + (nf,)) + 1j * rng.standard_normal(shape + (nf,))
    spec *= np.sqrt(psd * sfreq * n / 4.0)
    spec[..., 0] = 0.0
    return np.fft.irfft(spec, n=n, axis=-1)


def aperiodic_psd(freqs: np.ndarray, exponent: np.ndarray, pivot: float, knee: float) -> np.ndarray:
    """1/f^exponent spectrum equal to 1 at ``pivot``, flat below ``knee``."""
    f = np.sqrt(freqs ** 2 + knee ** 2)
    return (f / pivot) ** (-np.asarray(exponent)[..., None])


def bursty_rhythm(rng: np.random.Generator, shape: tuple[int, ...], n: int, sfreq: float,
                  freq: float, bandwidth: float, burst_sd: float, burst_rate: float) -> np.ndarray:
    """Unit-power narrow-band noise with a slow log-normal amplitude gate.

    Narrow-band Gaussian noise already waxes and wanes (Rayleigh envelope) and
    has random phase on every trial; the gate adds longer silent and active
    stretches. ``E[x^2] = 1`` exactly in expectation.
    """
    freqs = np.fft.rfftfreq(n, 1.0 / sfreq)
    peak = np.exp(-0.5 * ((freqs - freq) / bandwidth) ** 2)
    peak /= peak[1:].sum() * (sfreq / n)          # integrates to 1 -> unit variance
    carrier = synth_from_psd(rng, peak, shape, n, sfreq)
    if burst_sd <= 0:
        return carrier
    slow = np.exp(-0.5 * (freqs / burst_rate) ** 2)
    slow /= slow[1:].sum() * (sfreq / n)
    gate = np.exp(burst_sd * synth_from_psd(rng, slow, shape, n, sfreq) - burst_sd ** 2)
    return carrier * gate


def _rotation(rng: np.random.Generator, sd_deg: float) -> np.ndarray:
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    ang = np.deg2rad(sd_deg) * rng.standard_normal()
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def class_gain_table(cfg: "ForwardSimConfig") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Task modulation pattern of each class.

    Returns ``(mu, beta, alpha)``. ``mu`` and ``beta`` are (n_classes, 6)
    weights over ``SMR_NAMES``: positive = fraction of the trial's depth
    removed from that patch's amplitude (ERD), negative = enhancement (ERS).
    ``alpha`` is (n_classes,): posterior alpha enhancement per unit depth.

    Hands: contralateral ERD, weaker ipsilateral ERD. Feet and tongue: ERD in
    their own patches, mu enhancement in the hand areas (focal ERD / surround
    ERS) and a posterior alpha increase. The feet/tongue weights are
    calibrated to the group ERD maps of BNCI2014_001, where mu-band power
    rises broadly during feet and tongue imagery.
    """
    idx = {n: i for i, n in enumerate(SMR_NAMES)}
    hands = [idx["hand_L"], idx["hand_R"]]
    mu, beta, alpha = {}, {}, {}

    w = np.zeros(6); w[idx["hand_R"]] = 1.0; w[idx["hand_L"]] = cfg.erd_ipsi_fraction
    wb = np.zeros(6); wb[idx["hand_R"]] = 1.0; wb[idx["hand_L"]] = cfg.erd_ipsi_fraction_beta
    mu["left_hand"], beta["left_hand"], alpha["left_hand"] = w, wb, 0.0
    w = np.zeros(6); w[idx["hand_L"]] = 1.0; w[idx["hand_R"]] = cfg.erd_ipsi_fraction
    wb = np.zeros(6); wb[idx["hand_L"]] = 1.0; wb[idx["hand_R"]] = cfg.erd_ipsi_fraction_beta
    mu["right_hand"], beta["right_hand"], alpha["right_hand"] = w, wb, 0.0

    w = np.zeros(6); w[[idx["foot_L"], idx["foot_R"]]] = cfg.feet_mu_weight
    w[hands] = -cfg.ers_hand_feet
    wb = np.zeros(6); wb[[idx["foot_L"], idx["foot_R"]]] = 1.0
    mu["feet"], beta["feet"], alpha["feet"] = w, wb, cfg.alpha_ers_feet

    w = np.zeros(6); w[[idx["tongue_L"], idx["tongue_R"]]] = cfg.tongue_weight
    wb = w.copy()
    w[hands] = -cfg.ers_hand_tongue
    mu["tongue"], beta["tongue"], alpha["tongue"] = w, wb, cfg.alpha_ers_tongue

    names = cfg.class_names
    return (np.stack([mu[n] for n in names]), np.stack([beta[n] for n in names]),
            np.array([alpha[n] for n in names]))


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class ForwardEEGSimulator:
    """Generate motor-imagery EEG for simulated subjects and sessions.

    Every subject has its own random stream derived from ``(seed, subject)``,
    so subject 3 is the same whether or not subjects 1 and 2 were generated,
    and independent of the state-effect settings.
    """

    def __init__(self, config: ForwardSimConfig | None = None,
                 leadfield: Leadfield | None = None) -> None:
        self.cfg = config or ForwardSimConfig()
        self.lf = leadfield or load_leadfield()
        self.ch_names = list(self.lf.ch_names)
        self._bg_basis: np.ndarray | None = None
        # radial component of every source normal, about a sphere fitted to the electrodes
        p = self.lf.ch_pos
        sol = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
        rhat = self.lf.src_pos - sol[:3]
        rhat /= np.linalg.norm(rhat, axis=1, keepdims=True)
        self._radial = (self.lf.src_nn * rhat).sum(1)
        self._artifact_patterns = self._make_artifact_patterns()

    # -- anatomy -----------------------------------------------------------

    def _background_basis(self) -> np.ndarray:
        """(23, n_src) gain of spatially smoothed normal-oriented sources."""
        if self._bg_basis is None:
            lf, G = self.lf, self.lf.normal_gain
            out = np.zeros_like(G)
            sig = self.cfg.bg_coherence_mm * 1e-3
            for h in (0, 1):
                m = lf.hemi == h
                p = lf.src_pos[m]
                d2 = ((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)
                K = np.exp(-0.5 * d2 / sig ** 2) if sig > 0 else np.eye(len(p))
                K /= np.sqrt((K ** 2).sum(0, keepdims=True))
                out[:, m] = G[:, m] @ K
            self._bg_basis = out
        return self._bg_basis

    def _patch_topography(self, centre_mm: tuple[float, float, float],
                          rng: np.random.Generator) -> np.ndarray:
        cfg, lf = self.cfg, self.lf
        c = np.asarray(centre_mm) * 1e-3
        c = c + rng.standard_normal(3) * cfg.location_jitter_mm * 1e-3
        hemi = 0 if centre_mm[0] < 0 else 1
        cand = np.flatnonzero((lf.hemi == hemi) & (self._radial >= cfg.patch_min_radial))
        d = np.linalg.norm(lf.src_pos[cand] - c, axis=1)
        verts = cand[np.argsort(d)[: cfg.patch_size]]
        R = _rotation(rng, cfg.orientation_jitter_deg)
        ori = lf.src_nn[verts] @ R.T
        # coherent patch: mean over vertices, uV per nAm of total patch moment
        return np.einsum("cvk,vk->c", lf.gain[:, verts, :], ori) / len(verts) * 1e-3

    def _make_artifact_patterns(self) -> dict[str, np.ndarray]:
        """Phenomenological scalp patterns (23 electrodes) for EMG and blinks."""
        pos = self.lf.ch_pos
        def falloff(point, scale):
            return np.exp(-np.linalg.norm(pos - np.asarray(point), axis=1) / scale)
        emg_l = falloff((-0.075, 0.005, -0.02), 0.045)   # left temporalis
        emg_r = falloff((0.075, 0.005, -0.02), 0.045)
        emg_f = falloff((0.0, 0.085, 0.03), 0.045)       # frontalis
        blink = falloff((0.0, 0.09, -0.02), 0.05)
        fz = self.ch_names.index("Fz")
        return {"emg": np.stack([emg_l, emg_r, emg_f]), "blink": blink / blink[fz]}

    # -- subjects ----------------------------------------------------------

    def _rng(self, subject: int, stream: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.cfg.seed, subject, stream]))

    def sample_subject(self, subject: int) -> SubjectParams:
        cfg = self.cfg
        rng = self._rng(subject, 0)
        topo = {n: self._patch_topography(c, rng) for n, c in {**SMR_PATCHES, **ALPHA_PATCHES}.items()}

        basis = self._background_basis()
        w = np.exp(cfg.bg_weight_sd * rng.standard_normal(basis.shape[1]))
        cov = (basis * w) @ basis.T
        # scale so the median referenced-channel PSD at the pivot hits the target
        ref = np.eye(23)[:22] - np.eye(23)[22]
        target = cfg.bg_psd_pivot * np.exp(cfg.bg_psd_subject_sd * rng.standard_normal())
        cov *= target / np.median(np.diag(ref @ cov @ ref.T))
        ev, V = np.linalg.eigh(cov)
        bg_mix = V * np.sqrt(np.maximum(ev, 0.0))

        amp = np.exp(cfg.amp_subject_sd * rng.standard_normal())
        def amps(base, names):
            return {n: base * amp * np.exp(cfg.amp_patch_sd * rng.standard_normal()) for n in names}
        mu_amp, beta_amp = amps(cfg.mu_amp, SMR_PATCHES), amps(cfg.beta_amp, SMR_PATCHES)
        for d in (mu_amp, beta_amp):
            for n in ("foot_L", "foot_R"):
                d[n] *= cfg.foot_amp_scale
        alpha_amp = amps(cfg.alpha_amp, ALPHA_PATCHES)

        depth = np.clip(cfg.erd_depth_mean + cfg.erd_depth_sd * rng.standard_normal(), 0.02, 0.8)
        depth_c = np.clip(depth * np.exp(cfg.erd_class_sd * rng.standard_normal(cfg.n_classes)), 0.0, 0.9)
        t_mu, t_beta, t_alpha = class_gain_table(cfg)
        rng_p = self._rng(subject, 1)
        sd = cfg.pattern_idiosyncrasy
        t_mu = t_mu + sd * rng_p.standard_normal(t_mu.shape)
        t_beta = t_beta + sd * rng_p.standard_normal(t_beta.shape)
        t_alpha = t_alpha + sd * rng_p.standard_normal(t_alpha.shape)
        return SubjectParams(
            pattern_mu=t_mu, pattern_beta=t_beta, pattern_alpha=t_alpha,
            subject=subject, patch_topo=topo, bg_mix=bg_mix, bg_psd=float(target),
            exponent=cfg.exponent_mean + cfg.exponent_sd * rng.standard_normal(),
            mu_freq=float(np.clip(cfg.mu_freq_mean + cfg.mu_freq_sd * rng.standard_normal(), 8.5, 13.0)),
            beta_freq=float(np.clip(cfg.beta_freq_mean + cfg.beta_freq_sd * rng.standard_normal(), 16.0, 28.0)),
            alpha_freq=float(np.clip(cfg.alpha_freq_mean + cfg.alpha_freq_sd * rng.standard_normal(), 8.0, 12.5)),
            mu_amp=mu_amp, beta_amp=beta_amp, alpha_amp=alpha_amp, erd_depth=depth_c,
            gain=float(np.exp(cfg.subject_gain_sd * rng.standard_normal())),
            arousal_offset=float(cfg.arousal_subject_sd * rng.standard_normal()),
        )

    # -- state -------------------------------------------------------------

    def sample_arousal(self, sp: SubjectParams, session: int, n_trials: int) -> np.ndarray:
        """Per-trial arousal for one session (independent of state_effect)."""
        cfg = self.cfg
        rng = self._rng(sp.subject, 1000 + session)
        offset = cfg.arousal_session_sd * rng.standard_normal()
        eps = rng.standard_normal(n_trials)
        ar = np.empty(n_trials)
        ar[0] = eps[0]
        innov = np.sqrt(1 - cfg.arousal_ar ** 2)
        for i in range(1, n_trials):
            ar[i] = cfg.arousal_ar * ar[i - 1] + innov * eps[i]
        decline = cfg.arousal_decline * (0.5 - np.arange(n_trials) / max(n_trials - 1, 1))
        return sp.arousal_offset + offset + cfg.arousal_within_sd * ar + decline

    def state_to_quantities(self, arousal: np.ndarray, sp: SubjectParams) -> dict[str, np.ndarray]:
        """Map arousal to the per-trial quantities it modulates."""
        cfg, e = self.cfg, self.cfg.effects
        a = cfg.state_effect * np.asarray(arousal, dtype=float)
        return {
            "alpha_gain": np.exp(-e.alpha_amp * a),
            "mu_gain": np.exp(-e.mu_amp * a),
            "erd_scale": np.clip(1.0 + e.erd_depth * a, 0.0, None),
            "exponent": sp.exponent - e.exponent * a,
            "noise_gain": np.exp(e.noise * a),
        }

    # -- sessions ----------------------------------------------------------

    def simulate_session(self, sp: SubjectParams, session: int, n_trials: int = 288,
                         y: np.ndarray | None = None,
                         arousal: np.ndarray | None = None) -> SimulatedEEG:
        cfg = self.cfg
        n, fs = cfg.n_times, cfg.sfreq
        times = cfg.tmin + np.arange(n) / fs
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        rng_d = self._rng(sp.subject, 2000 + session)   # design: labels, session params
        rng = self._rng(sp.subject, 3000 + session)     # signal

        if y is None:
            y = np.tile(np.arange(cfg.n_classes), int(np.ceil(n_trials / cfg.n_classes)))[:n_trials]
            y = rng_d.permutation(y)
        y = np.asarray(y, dtype=np.int64)
        n_trials = len(y)
        if arousal is None:
            arousal = self.sample_arousal(sp, session, n_trials)
        q = self.state_to_quantities(arousal, sp)

        ch_gain = np.exp(cfg.session_gain_sd * rng_d.standard_normal(22))
        noise_scale = np.exp(cfg.session_noise_sd * rng_d.standard_normal())
        sess_amp = np.exp(cfg.session_amp_sd * rng_d.standard_normal(len(SMR_NAMES)))
        erd_trial = np.clip(1.0 + cfg.erd_trial_sd * rng_d.standard_normal(n_trials), 0.0, None)
        onset = cfg.erd_onset + cfg.erd_onset_sd * rng_d.standard_normal(n_trials)

        # --- aperiodic background -------------------------------------
        psd = aperiodic_psd(freqs, q["exponent"], cfg.aperiodic_pivot_hz, cfg.aperiodic_knee_hz)
        z = synth_from_psd(rng, psd[:, None, :], (n_trials, 23), n, fs)
        X = np.einsum("ck,nkt->nct", sp.bg_mix, z)
        if cfg.ref_site_ratio > 0:
            X[:, 22] += np.sqrt(cfg.ref_site_ratio * sp.bg_psd) * synth_from_psd(
                rng, psd, (n_trials,), n, fs)

        # --- sensorimotor rhythms with ERD -----------------------------
        table_mu, table_beta, alpha_ers = sp.pattern_mu, sp.pattern_beta, sp.pattern_alpha
        depth = np.clip(sp.erd_depth[y] * erd_trial * q["erd_scale"], 0.0, 0.95)   # (n_trials,)
        ramp = 1.0 / (1.0 + np.exp(-(times[None, :] - onset[:, None]) / cfg.erd_rise))  # (n_trials, T)
        topo = np.stack([sp.patch_topo[p] for p in SMR_NAMES], axis=1)               # (23, 6)
        for table, amp, f0, bw, frac in (
            (table_mu, sp.mu_amp, sp.mu_freq, cfg.mu_bandwidth, 1.0),
            (table_beta, sp.beta_amp, sp.beta_freq, cfg.beta_bandwidth, cfg.erd_beta_fraction),
        ):
            s = bursty_rhythm(rng, (n_trials, 6), n, fs, f0, bw, cfg.burst_sd, cfg.burst_rate_hz)
            rest = np.array([amp[p] for p in SMR_NAMES]) * sess_amp                   # (6,)
            w = np.clip(table[y] * (depth * frac)[:, None], -1.5, 0.95)               # (n_trials, 6)
            gain_t = 1.0 - w[:, :, None] * ramp[:, None, :]                           # (n_trials, 6, T)
            s *= gain_t * (rest[None, :] * q["mu_gain"][:, None])[:, :, None]
            X += np.einsum("cp,npt->nct", topo, s)

        # --- posterior alpha -------------------------------------------
        names = list(ALPHA_PATCHES)
        s = bursty_rhythm(rng, (n_trials, len(names)), n, fs, sp.alpha_freq, cfg.mu_bandwidth,
                          cfg.burst_sd, cfg.burst_rate_hz)
        a_amp = np.array([sp.alpha_amp[p] for p in names])
        task = 1.0 + np.clip(alpha_ers[y] * depth, -0.95, 1.5)[:, None, None] * ramp[:, None, :]
        s *= task * (a_amp[None, :] * q["alpha_gain"][:, None])[:, :, None]
        X += np.einsum("cp,npt->nct", np.stack([sp.patch_topo[p] for p in names], axis=1), s)

        # --- noise and artifacts ---------------------------------------
        ngain = (q["noise_gain"] * noise_scale)[:, None, None]
        X += cfg.electrode_noise * ngain * rng.standard_normal((n_trials, 23, n))
        if cfg.artifacts:
            X += self._artifacts(rng, n_trials, n, freqs, times, ngain)

        # --- reference, gains ------------------------------------------
        X = (X[:, :22] - X[:, 22:23]) * (sp.gain * ch_gain)[None, :, None]

        truth = {"arousal": np.asarray(arousal, float), "erd_depth": depth, **q}
        return SimulatedEEG(
            X=X.astype(np.float32), y=y,
            subject=np.full(n_trials, sp.subject, dtype=np.int64),
            session=np.full(n_trials, session, dtype=np.int64),
            state=np.asarray(arousal, dtype=np.float32), trial=np.arange(n_trials),
            truth=truth, times=times, sfreq=fs, ch_names=self.ch_names,
            class_names=list(cfg.class_names), subjects={sp.subject: sp})

    def _artifacts(self, rng, n_trials, n, freqs, times, ngain) -> np.ndarray:
        cfg, pat = self.cfg, self._artifact_patterns
        fs = cfg.sfreq
        out = np.zeros((n_trials, 23, n))
        # EMG: broadband, rising to ~30 Hz then flat
        emg_psd = (freqs / 30.0) ** 2 / (1.0 + (freqs / 30.0) ** 2)
        emg_psd /= emg_psd[1:].sum() * (fs / n)
        emg = synth_from_psd(rng, emg_psd, (n_trials, 3), n, fs)       # unit variance
        env = np.full((n_trials, 3, n), cfg.emg_tonic)
        burst = rng.random((n_trials, 3)) < cfg.emg_burst_prob
        t0 = rng.uniform(times[0], times[-1], (n_trials, 3))
        dur = rng.uniform(0.2, 1.5, (n_trials, 3))
        amp = cfg.emg_burst_amp * rng.random((n_trials, 3))
        win = (times[None, None, :] >= t0[..., None]) & (times[None, None, :] < (t0 + dur)[..., None])
        env += win * (burst * amp)[..., None]
        out += np.einsum("mc,nmt->nct", pat["emg"], emg * env) * ngain
        # blinks
        blink = rng.random(n_trials) < cfg.blink_prob
        tb = rng.uniform(times[0], times[-1], n_trials)
        wave = np.exp(-0.5 * ((times[None, :] - tb[:, None]) / 0.07) ** 2)
        wave *= (blink * cfg.blink_amp * rng.uniform(0.5, 1.5, n_trials))[:, None]
        out += pat["blink"][None, :, None] * wave[:, None, :]
        # slow drift (independent per electrode)
        drift_psd = 1.0 / (freqs ** 2 + 0.05 ** 2) * (freqs < 1.0)
        drift_psd /= drift_psd[1:].sum() * (fs / n)
        out += cfg.drift_amp * synth_from_psd(rng, drift_psd, (n_trials, 23), n, fs)
        return out

    # -- datasets ----------------------------------------------------------

    def simulate(self, subjects: int | list[int] = 9, n_sessions: int = 2,
                 n_trials: int = 288) -> SimulatedEEG:
        """Simulate full epochs for several subjects and sessions."""
        ids = list(range(1, subjects + 1)) if isinstance(subjects, int) else list(subjects)
        parts = []
        for sid in ids:
            sp = self.sample_subject(sid)
            parts += [self.simulate_session(sp, s, n_trials) for s in range(n_sessions)]
        return concatenate(parts)


def concatenate(parts: list[SimulatedEEG]) -> SimulatedEEG:
    first = parts[0]
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])
    subjects: dict[int, SubjectParams] = {}
    for p in parts:
        subjects.update(p.subjects)
    return replace(
        first, X=cat("X"), y=cat("y"), subject=cat("subject"), session=cat("session"),
        state=cat("state"), trial=cat("trial"),
        truth={k: np.concatenate([p.truth[k] for p in parts]) for k in first.truth},
        subjects=subjects)


def to_decoding_epochs(sim: SimulatedEEG, window: tuple[float, float] = (0.5, 3.5),
                       bandpass: tuple[float, float] | None = (4.0, 40.0),
                       zscore: bool = True) -> SimulatedEEG:
    """Apply the preprocessing of ``brainnn.bci.datasets.load_bnci_subject``.

    Band-pass (zero-phase Butterworth), crop to the imagery window (inclusive
    of both ends, so 751 samples at 250 Hz) and z-score each channel within
    each subject.
    """
    from scipy.signal import butter, sosfiltfilt

    X = sim.X.astype(np.float64)
    if bandpass is not None:
        sos = butter(4, bandpass, btype="band", fs=sim.sfreq, output="sos")
        X = sosfiltfilt(sos, X, axis=-1)
    i0 = int(round((window[0] - sim.times[0]) * sim.sfreq))
    i1 = int(round((window[1] - sim.times[0]) * sim.sfreq)) + 1
    X = X[:, :, i0:i1]
    if zscore:
        for s in np.unique(sim.subject):
            m = sim.subject == s
            mean = X[m].mean(axis=(0, 2), keepdims=True)
            std = X[m].std(axis=(0, 2), keepdims=True) + 1e-6
            X[m] = (X[m] - mean) / std
    return replace(sim, X=X.astype(np.float32), times=sim.times[i0:i1])


def simulate_decoding_dataset(config: ForwardSimConfig | None = None,
                              subjects: int | list[int] = 9, n_sessions: int = 2,
                              n_trials: int = 288, **prep) -> SimulatedEEG:
    """Simulate and preprocess subject by subject (keeps memory bounded)."""
    sim = ForwardEEGSimulator(config)
    ids = list(range(1, subjects + 1)) if isinstance(subjects, int) else list(subjects)
    parts = []
    for sid in ids:
        sp = sim.sample_subject(sid)
        full = concatenate([sim.simulate_session(sp, s, n_trials) for s in range(n_sessions)])
        parts.append(to_decoding_epochs(full, **prep))
    return concatenate(parts)
