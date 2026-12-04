"""BLA-mPFC spiking circuit with field-coupled stimulation and LFP sensing (Brian2).

Circuit
-------
Four populations of conductance-based leaky integrate-and-fire neurons in one
``NeuronGroup``:

* ``PN``   basolateral amygdala principal cells (glutamatergic)
* ``FSI``  BLA fast-spiking interneurons (GABAergic)
* ``IL``   medial prefrontal population whose BLA projection lands on the
           interneurons: top-down control is *feedforward inhibition*
           (glutamatergic projection, disynaptic inhibition of PNs)
* ``PL``   neighbouring prefrontal population whose BLA projection excites PNs;
           it is the off-target population for stimulation

``PN -> IL -> FSI -| PN`` is the regulating loop.  The "pathological" regime
weakens the IL -> FSI synapse.  Both regimes receive the same episodic excess
excitatory drive onto PNs, so the need for stimulation varies in time.

Stimulation is delivered by a lead in the prefrontal populations and couples to
IL/PL neurons through the activating function (see ``field.py``): each pulse
transiently depolarises a neuron's initiating segment by ``amp * dv_stim`` and
the neuron fires if that reaches threshold.  Sensing is an LFP proxy from the
synaptic currents onto PNs (see ``sensing.py``).

Parameter provenance is recorded in ``PROVENANCE``; "read" means the value was
read in the cited paper's text, tables or supplement, "derived" means computed
from read values, "chosen" means it is my assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field

import numpy as np

from . import field as F
from .control import count_switches
from .sensing import ArtifactChannel, CausalBandPower, lfp_proxy

POPULATIONS = ("PN", "FSI", "IL", "PL")


@dataclass
class CircuitParams:
    # --- population sizes ---
    n_pn: int = 400
    n_fsi: int = 70
    n_il: int = 80
    n_pl: int = 80

    # --- membrane (mV, nS, pF, ms) ---
    e_leak: float = -70.0
    v_thresh: float = -57.0
    v_reset: float = -65.0
    t_ref_ms: float = 2.0
    pn_gl: float = 7.14
    pn_cm: float = 214.0
    fsi_gl: float = 2.7
    fsi_cm: float = 54.0

    # --- synapses ---
    e_exc: float = 0.0
    e_inh: float = -75.0
    tau_ampa_pn_ms: float = 6.9
    tau_ampa_fsi_ms: float = 2.4
    tau_gaba_ms: float = 6.8
    w_exc: float = 1.25
    w_inh: float = 2.5
    w_sd: float = 0.1
    delay_local_ms: float = 2.0
    delay_local_sd_ms: float = 0.1
    delay_long_ms: float = 10.0

    # --- connectivity (probabilities) ---
    p_pn_pn: float = 0.0625
    p_pn_fsi: float = 0.28
    p_fsi_pn: float = 0.50
    p_fsi_fsi: float = 0.26
    p_pn_il: float = 0.10
    p_pn_pl: float = 0.0
    p_il_fsi: float = 0.30
    p_pl_pn: float = 0.10
    topdown_scale: float = 1.0  # multiplies the IL -> FSI weight; < 1 in the pathological regime

    # --- background point-conductance (Ornstein-Uhlenbeck) input (nS, ms) ---
    pn_ge0: float = 3.2
    pn_ge_sd: float = 3.0
    pn_gi0: float = 21.0
    pn_gi_sd: float = 8.0
    fsi_ge0: float = 1.2
    fsi_ge_sd: float = 0.1
    fsi_gi0: float = 5.7
    fsi_gi_sd: float = 2.6
    tau_bg_e_ms: float = 2.728
    tau_bg_i_ms: float = 10.49

    # --- episodic excess drive onto PNs ---
    episode_ge: float = 2.0  # nS added to the PN background excitation during an episode
    episode_mean_on_s: float = 1.5
    episode_mean_off_s: float = 3.0

    # --- geometry (mm) and stimulation ---
    contacts: tuple = ((-0.75, 0.0, 0.0), (-0.25, 0.0, 0.0), (0.25, 0.0, 0.0), (0.75, 0.0, 0.0))
    il_box: tuple = ((-1.0, 0.0), (0.1, 0.7), (-0.3, 0.3))
    pl_box: tuple = ((0.0, 1.0), (0.1, 0.7), (-0.3, 0.3))
    axis_jitter: float = 0.2
    sigma: float = F.TISSUE_SIGMA
    pulse_width_ms: float = 0.2
    pulse_period_steps: int = 77  # 7.7 ms at dt = 0.1 ms: 129.9 Hz
    fibre_diameter_um: float = 1.0
    rho_i_ohm_cm: float = 150.0
    c_m_uF_cm2: float = 1.0
    impedance_kohm: float = 1.0

    # --- sensing ---
    fs_sense: float = 1000.0
    band: tuple = (30.0, 80.0)
    bandpower_tau_s: float = 0.2
    sensor_noise_sd: float = 0.0  # in LFP-proxy units (nA)
    artifact_gain: float = 0.0  # nA of artifact per uA of stimulation; set by calibration
    artifact_tail_samples: float = 0.5
    artifact_blanking: bool = True
    artifact_blank_samples: int = 4

    # --- numerics ---
    dt_ms: float = 0.1
    control_tick_ms: float = 10.0

    @property
    def n_total(self) -> int:
        return self.n_pn + self.n_fsi + self.n_il + self.n_pl

    def slices(self) -> dict:
        edges = np.cumsum([0, self.n_pn, self.n_fsi, self.n_il, self.n_pl])
        return {name: slice(int(a), int(b)) for name, a, b in zip(POPULATIONS, edges[:-1], edges[1:])}

    @property
    def stim_threshold_mv(self) -> float:
        """Depolarisation needed to fire a prefrontal cell sitting at its mean background potential."""
        g = self.pn_gl + self.pn_ge0 + self.pn_gi0
        v_mean = (self.pn_gl * self.e_leak + self.pn_ge0 * self.e_exc + self.pn_gi0 * self.e_inh) / g
        return self.v_thresh - v_mean

    @property
    def pulse_rate_hz(self) -> float:
        return 1000.0 / (self.pulse_period_steps * self.dt_ms)


VLACHOS = "Vlachos et al. 2011 PLoS Comput Biol (text + Table S1)"
FENG = "Feng et al. 2019 eNeuro (Methods + Tables 3, 5, 6, 7)"
PROVENANCE = {
    "n_pn, n_fsi": ("chosen", "85:15 ratio as in Vlachos (3400:600), scaled down ~8.5x for CPU time"),
    "n_il, n_pl": ("chosen", ""),
    "e_leak": ("chosen", "Feng PN: E_L -75 mV, resting -70.3 mV; -70 used for all cells"),
    "v_thresh": ("read", VLACHOS + ": average EXC threshold -57 mV (Fig. 5 caption); used for all cells"),
    "v_reset": ("chosen", "Vlachos resets to E_K but Table S1 gives no value"),
    "t_ref_ms": ("read", VLACHOS + ": 2 ms"),
    "pn_gl, pn_cm": ("derived", FENG + ": PN R_in ~140 MOhm, tau_m ~30 ms"),
    "fsi_gl, fsi_cm": ("derived", FENG + ": FSI R_m 20 kOhm cm2, C_m 1 uF/cm2, soma 15x15 um + dendrite 10x150 um"),
    "e_exc, e_inh": ("read", FENG + ": 0 mV, -75 mV"),
    "tau_ampa_pn_ms, tau_ampa_fsi_ms, tau_gaba_ms": ("read", FENG + ": decay constants 6.9, 2.4, 6.8 ms; rise (0.1-0.5 ms) dropped"),
    "w_exc, w_inh, w_sd": ("read", VLACHOS + ": 1.25 and 2.5 nS, sd 0.1 nS"),
    "delay_local_ms, delay_local_sd_ms": ("read", VLACHOS + ": normal(2 ms, 0.1 ms)"),
    "delay_long_ms": ("chosen", "BLA-mPFC conduction delay; order of magnitude from memory"),
    "p_pn_pn": ("derived", FENG + ": 25 PN inputs per PN; probability set to keep that in-degree"),
    "p_pn_fsi": ("read", FENG + ": 12% unidirectional + 16% reciprocal"),
    "p_fsi_pn": ("read", FENG + ": 34% unidirectional + 16% reciprocal"),
    "p_fsi_fsi": ("read", FENG + ": 26%"),
    "p_pn_il, p_il_fsi, p_pl_pn": ("chosen", ""),
    "p_pn_pl": ("chosen", "0: with a BLA -> PL -> BLA excitatory loop the weakened-top-down circuit is bistable and PNs run away to ~60 Hz (sham calibration)"),
    "topdown_scale": ("chosen", "1.0 healthy, 0.25 pathological (ratio kept from the earlier script: 0.6 -> 0.15)"),
    "background conductances": ("read", FENG + " Table 7; prefrontal cells reuse the PN values (chosen)"),
    "episode_*": ("chosen", ""),
    "sigma": ("read", FENG + ": 0.3 S/m"),
    "rho_i_ohm_cm, c_m_uF_cm2": ("read", FENG + ": R_a 150 Ohm cm, C_m 1 uF/cm2 (FSI)"),
    "geometry, pulse width, pulse rate, fibre diameter, impedance": ("chosen", ""),
    "band": ("chosen", "selected on sham runs only; see scripts/run_iclem.py calibration"),
    "bandpower_tau_s, control_tick_ms, artifact_*": ("chosen", ""),
}


# ───────────────────────────── geometry and stimulation ─────────────────────────────

def make_geometry(p: CircuitParams, rng: np.random.Generator) -> dict:
    """Positions and axis directions of IL and PL neurons relative to the lead."""
    def box(n, b):
        return np.column_stack([rng.uniform(lo, hi, n) for lo, hi in b])

    def axes(n):
        a = np.column_stack([rng.normal(0, p.axis_jitter, n), np.ones(n), rng.normal(0, p.axis_jitter, n)])
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    return {
        "contacts": np.array(p.contacts, float),
        "il_pos": box(p.n_il, p.il_box), "il_axes": axes(p.n_il),
        "pl_pos": box(p.n_pl, p.pl_box), "pl_axes": axes(p.n_pl),
    }


def depolarisation_lead_fields(p: CircuitParams, geom: dict) -> tuple[np.ndarray, np.ndarray]:
    """(n_il, n_contacts) and (n_pl, n_contacts) pulse depolarisation in mV per uA."""
    gain = F.short_pulse_gain_mm2(p.pulse_width_ms, p.fibre_diameter_um, p.rho_i_ohm_cm, p.c_m_uF_cm2)
    a_il = gain * F.lead_field_activating(geom["il_pos"], geom["contacts"], geom["il_axes"], p.sigma)
    a_pl = gain * F.lead_field_activating(geom["pl_pos"], geom["contacts"], geom["pl_axes"], p.sigma)
    return a_il, a_pl


def stimulation_patterns(p: CircuitParams, geom: dict) -> dict:
    """Candidate contact-weight patterns, each normalised to sum(|w|) = 1.

    Monopolar patterns use the polarity that depolarises more of the target.
    """
    a_il, a_pl = depolarisation_lead_fields(p, geom)
    patterns = {}
    for k in range(a_il.shape[1]):
        w = np.zeros(a_il.shape[1])
        w[k] = 1.0 if np.mean(a_il[:, k] > 0) >= 0.5 else -1.0
        patterns[f"monopolar_{k}"] = w
    patterns["steered"] = F.steering_weights(a_il, a_pl)
    return patterns


def selectivity_table(p: CircuitParams, geom: dict, target_fraction: float = 0.5) -> dict:
    """Static selectivity of each pattern: off-target recruitment at fixed target recruitment."""
    a_il, a_pl = depolarisation_lead_fields(p, geom)
    out = {}
    for name, w in stimulation_patterns(p, geom).items():
        s = F.selectivity(a_il @ w, a_pl @ w, p.stim_threshold_mv, target_fraction)
        s["weights"] = w.tolist()
        s["energy_per_pulse_uj"] = (F.pulse_energy_uj(w * s["amplitude_ua"], p.pulse_width_ms, p.impedance_kohm)
                                    if np.isfinite(s["amplitude_ua"]) else float("inf"))
        out[name] = s
    return out


# ───────────────────────────── episodes ─────────────────────────────

def make_episode_schedule(rng: np.random.Generator, duration_s: float, mean_on_s: float,
                          mean_off_s: float, fs: float = 1000.0) -> np.ndarray:
    """Random telegraph signal (0/1 per sample): exponential on and off durations, starting off."""
    n = int(round(duration_s * fs))
    out = np.zeros(n)
    t = rng.exponential(mean_off_s)
    while t < duration_s:
        on = rng.exponential(mean_on_s)
        out[int(t * fs): int(min(t + on, duration_s) * fs)] = 1.0
        t += on + rng.exponential(mean_off_s)
    return out


# ───────────────────────────── network ─────────────────────────────

def _connect(rng, pre: slice, post: slice, prob: float, no_self: bool = False):
    n_pre, n_post = pre.stop - pre.start, post.stop - post.start
    mask = rng.random((n_pre, n_post)) < prob
    if no_self:
        np.fill_diagonal(mask, False)
    i, j = np.nonzero(mask)
    return i + pre.start, j + post.start


def build_network(p: CircuitParams, seed: int, pattern: np.ndarray | None = None,
                  codegen: str = "numpy") -> dict:
    """Build the circuit.  Returns a dict with the Brian2 objects, geometry and index slices.

    ``pattern`` is the contact-weight vector (sum |w| = 1); default is the steered pattern.
    """
    import brian2 as b2

    b2.start_scope()
    b2.prefs.codegen.target = codegen
    b2.defaultclock.dt = p.dt_ms * b2.ms
    b2.seed(seed)
    rng = np.random.default_rng(seed)
    sl = p.slices()
    geom = make_geometry(p, rng)
    if pattern is None:
        pattern = stimulation_patterns(p, geom)["steered"]
    a_il, a_pl = depolarisation_lead_fields(p, geom)

    eqs = """
    dv/dt = (gl*(e_leak - v) + ge_tot*(e_exc - v) + gi_tot*(e_inh - v)) / c_mem : volt (unless refractory)
    ge_tot = ge + clip(ge0 + ge_ep*episode + xe, 0*nS, 1000*nS) : siemens
    gi_tot = gi + clip(gi0 + xg, 0*nS, 1000*nS) : siemens
    dge/dt = -ge/tau_e : siemens
    dgi/dt = -gi/tau_i : siemens
    dxe/dt = -xe/tau_be + sig_e*sqrt(2/tau_be)*xi_e : siemens
    dxg/dt = -xg/tau_bi + sig_i*sqrt(2/tau_bi)*xi_i : siemens
    gl : siemens (constant)
    c_mem : farad (constant)
    tau_e : second (constant)
    ge0 : siemens (constant)
    gi0 : siemens (constant)
    sig_e : siemens (constant)
    sig_i : siemens (constant)
    ge_ep : siemens (constant)
    dv_stim : volt (constant)
    episode : 1 (shared)
    stim_amp : 1 (shared)
    """
    ns = {
        "e_leak": p.e_leak * b2.mV, "e_exc": p.e_exc * b2.mV, "e_inh": p.e_inh * b2.mV,
        "tau_i": p.tau_gaba_ms * b2.ms, "tau_be": p.tau_bg_e_ms * b2.ms, "tau_bi": p.tau_bg_i_ms * b2.ms,
        "v_thresh": p.v_thresh * b2.mV, "v_reset": p.v_reset * b2.mV, "n_period": p.pulse_period_steps,
    }
    cells = b2.NeuronGroup(
        p.n_total, eqs,
        threshold="v + stim_amp*dv_stim*int(timestep(t, dt) % n_period == 0) > v_thresh",
        reset="v = v_reset", refractory=p.t_ref_ms * b2.ms, method="euler", namespace=ns,
    )
    is_fsi = np.zeros(p.n_total, bool)
    is_fsi[sl["FSI"]] = True
    cells.gl = np.where(is_fsi, p.fsi_gl, p.pn_gl) * b2.nS
    cells.c_mem = np.where(is_fsi, p.fsi_cm, p.pn_cm) * b2.pF
    cells.tau_e = np.where(is_fsi, p.tau_ampa_fsi_ms, p.tau_ampa_pn_ms) * b2.ms
    cells.ge0 = np.where(is_fsi, p.fsi_ge0, p.pn_ge0) * b2.nS
    cells.gi0 = np.where(is_fsi, p.fsi_gi0, p.pn_gi0) * b2.nS
    cells.sig_e = np.where(is_fsi, p.fsi_ge_sd, p.pn_ge_sd) * b2.nS
    cells.sig_i = np.where(is_fsi, p.fsi_gi_sd, p.pn_gi_sd) * b2.nS
    ge_ep = np.zeros(p.n_total)
    ge_ep[sl["PN"]] = p.episode_ge
    cells.ge_ep = ge_ep * b2.nS
    dv = np.zeros(p.n_total)
    dv[sl["IL"]] = a_il @ pattern
    dv[sl["PL"]] = a_pl @ pattern
    cells.dv_stim = dv * b2.mV
    cells.v = (p.e_leak + rng.uniform(0, 5, p.n_total)) * b2.mV
    cells.stim_amp = 0.0
    cells.episode = 0.0

    exc_specs = [  # pre, post, probability, weight scale, long-range?
        ("PN", "PN", p.p_pn_pn, 1.0, False), ("PN", "FSI", p.p_pn_fsi, 1.0, False),
        ("PN", "IL", p.p_pn_il, 1.0, True), ("PN", "PL", p.p_pn_pl, 1.0, True),
        ("IL", "FSI", p.p_il_fsi, p.topdown_scale, True), ("PL", "PN", p.p_pl_pn, 1.0, True),
    ]
    inh_specs = [("FSI", "PN", p.p_fsi_pn, 1.0, False), ("FSI", "FSI", p.p_fsi_fsi, 1.0, False)]

    def make_synapses(specs, target, w_mean):
        ii, jj, ww, dd = [], [], [], []
        for pre, post, prob, scale, long_range in specs:
            i, j = _connect(rng, sl[pre], sl[post], prob, no_self=(pre == post))
            ii.append(i), jj.append(j)
            ww.append(scale * np.clip(rng.normal(w_mean, p.w_sd, len(i)), 0, None))
            d = (np.full(len(i), p.delay_long_ms) if long_range
                 else rng.normal(p.delay_local_ms, p.delay_local_sd_ms, len(i)))
            dd.append(np.clip(d, p.dt_ms, None))
        syn = b2.Synapses(cells, cells, "w : siemens", on_pre=f"{target}_post += w")
        syn.connect(i=np.concatenate(ii), j=np.concatenate(jj))
        syn.w = np.concatenate(ww) * b2.nS
        syn.delay = np.concatenate(dd) * b2.ms
        return syn

    syn_e = make_synapses(exc_specs, "ge", p.w_exc)
    syn_i = make_synapses(inh_specs, "gi", p.w_inh)
    spikes = b2.SpikeMonitor(cells)
    return {"cells": cells, "syn_e": syn_e, "syn_i": syn_i, "spikes": spikes, "slices": sl,
            "geom": geom, "pattern": np.asarray(pattern, float), "params": p, "b2": b2}


# ───────────────────────────── running a condition ─────────────────────────────

@dataclass
class RunResult:
    params: CircuitParams
    duration_s: float
    warmup_s: float
    pattern: np.ndarray
    episode: np.ndarray          # per sensing sample
    lfp: np.ndarray              # clean LFP proxy (nA), per sensing sample
    sensed: np.ndarray           # what the implant saw (noise, artifact, blanking)
    biomarker: np.ndarray        # causal band power, per sensing sample
    amplitude: np.ndarray        # commanded amplitude (uA), per control tick
    spike_t: np.ndarray          # s
    spike_i: np.ndarray
    extra: dict = dc_field(default_factory=dict)


def run_condition(p: CircuitParams, seed: int, duration_s: float, controller=None,
                  warmup_s: float = 1.0, pattern: np.ndarray | None = None,
                  codegen: str = "numpy") -> RunResult:
    """Simulate one condition.

    ``controller`` is any object with ``update(biomarker) -> amplitude (uA)``,
    or None for sham.  It is called every ``control_tick_ms`` after the warm-up;
    before that the amplitude is zero.  The network, background noise seed and
    episode schedule depend only on ``seed``, so conditions are paired.
    """
    net = build_network(p, seed, pattern, codegen)
    b2, cells, sl = net["b2"], net["cells"], net["slices"]
    rng = np.random.default_rng(seed + 100_003)
    n_samples = int(round(duration_s * p.fs_sense))
    schedule = make_episode_schedule(rng, duration_s, p.episode_mean_on_s, p.episode_mean_off_s, p.fs_sense)
    noise = rng.normal(0.0, p.sensor_noise_sd, n_samples) if p.sensor_noise_sd > 0 else np.zeros(n_samples)

    steps_per_sample = int(round(1000.0 / p.fs_sense / p.dt_ms))
    samples_per_tick = int(round(p.control_tick_ms * p.fs_sense / 1000.0))
    warmup_samples = int(round(warmup_s * p.fs_sense))
    estimator = CausalBandPower(p.fs_sense, p.band, smooth_tau_s=p.bandpower_tau_s)
    channel = ArtifactChannel(p.artifact_gain, p.artifact_tail_samples, p.artifact_blanking,
                              p.artifact_blank_samples)
    lfp = np.zeros(n_samples)
    sensed = np.zeros(n_samples)
    biomarker = np.zeros(n_samples)
    amplitude = np.zeros(n_samples // samples_per_tick + 1)
    var = cells.variables
    pn = sl["PN"]
    rev_exc, rev_inh = p.e_exc * 1e-3, p.e_inh * 1e-3
    state = {"k": 0, "amp": 0.0}

    @b2.network_operation(dt=(1000.0 / p.fs_sense) * b2.ms, when="start")
    def sense_and_control():
        k = state["k"]
        if k >= n_samples:
            return
        # Sense the sample that just ended (currents in nA).  Only the modelled synapses
        # contribute: the background conductance stands for unmodelled input, and including
        # the episode drive would let the implant read the experimenter's input directly.
        v = var["v"].get_value()[pn]
        i_exc = var["ge"].get_value()[pn] * (rev_exc - v) * 1e9
        i_inh = var["gi"].get_value()[pn] * (rev_inh - v) * 1e9
        lfp[k] = lfp_proxy(i_exc, i_inh)
        first_step = (k - 1) * steps_per_sample
        had_pulse = k > 0 and state["amp"] > 0 and (
            (-first_step) % p.pulse_period_steps < steps_per_sample)
        sensed[k] = channel.update(lfp[k] + noise[k], state["amp"] if had_pulse else 0.0)
        biomarker[k] = estimator.update(sensed[k])
        # control
        if k % samples_per_tick == 0:
            if controller is not None and k >= warmup_samples:
                state["amp"] = float(controller.update(biomarker[k]))
            amplitude[k // samples_per_tick] = state["amp"]
            var["stim_amp"].set_value(state["amp"])
        var["episode"].set_value(schedule[k])
        state["k"] = k + 1

    network = b2.Network(cells, net["syn_e"], net["syn_i"], net["spikes"], sense_and_control)
    network.run(duration_s * b2.second)
    return RunResult(
        params=p, duration_s=duration_s, warmup_s=warmup_s, pattern=net["pattern"],
        episode=schedule, lfp=lfp, sensed=sensed, biomarker=biomarker,
        amplitude=amplitude[: n_samples // samples_per_tick],
        spike_t=np.array(net["spikes"].t / b2.second), spike_i=np.array(net["spikes"].i),
    )


# ───────────────────────────── analysis ─────────────────────────────

def population_rate(res: RunResult, pop: str, window_s: float = 0.25) -> np.ndarray:
    """Mean per-neuron firing rate (Hz) of a population at the sensing rate, centred boxcar.

    This is ground truth that only the simulation has; the implant never sees it.
    """
    p = res.params
    s = p.slices()[pop]
    n = int(round(res.duration_s * p.fs_sense))
    sel = (res.spike_i >= s.start) & (res.spike_i < s.stop)
    counts = np.bincount(np.minimum((res.spike_t[sel] * p.fs_sense).astype(int), n - 1), minlength=n)
    w = max(1, int(round(window_s * p.fs_sense)))
    return np.convolve(counts, np.ones(w) / w, mode="same") * p.fs_sense / (s.stop - s.start)


def analyse(res: RunResult, target_band: tuple[float, float] | None = None) -> dict:
    """Outcome and cost metrics over the post-warm-up part of a run.

    ``target_band`` is the (low, high) range of the smoothed PN population rate
    regarded as healthy.  Energy and charge are summed over the pulses actually
    delivered.
    """
    p = res.params
    start = int(round(res.warmup_s * p.fs_sense))
    t_eval = res.duration_s - res.warmup_s
    rates = {pop: population_rate(res, pop) for pop in POPULATIONS}
    pn = rates["PN"][start:]
    ep = res.episode[start:] > 0

    tick_s = p.control_tick_ms / 1000.0
    pulse_t = np.arange(0, res.duration_s, p.pulse_period_steps * p.dt_ms / 1000.0)
    pulse_amp = res.amplitude[np.minimum((pulse_t / tick_s).astype(int), len(res.amplitude) - 1)]
    pulse_amp = pulse_amp[pulse_t >= res.warmup_s]
    energy = sum(F.pulse_energy_uj(res.pattern * a, p.pulse_width_ms, p.impedance_kohm)
                 for a in pulse_amp[pulse_amp > 0])
    charge = sum(F.pulse_charge_nc(res.pattern * a, p.pulse_width_ms) for a in pulse_amp[pulse_amp > 0])
    amp_eval = res.amplitude[int(round(res.warmup_s / tick_s)):]

    out = {
        "pn_rate_hz": float(pn.mean()),
        "pn_rate_episode_hz": float(pn[ep].mean()) if ep.any() else float("nan"),
        "pn_rate_quiet_hz": float(pn[~ep].mean()) if (~ep).any() else float("nan"),
        "fsi_rate_hz": float(rates["FSI"][start:].mean()),
        "il_rate_hz": float(rates["IL"][start:].mean()),
        "pl_rate_hz": float(rates["PL"][start:].mean()),
        "episode_fraction": float(ep.mean()),
        "energy_uj_per_s": float(energy / t_eval),
        "charge_nc_per_s": float(charge / t_eval),
        "duty": float(np.mean(amp_eval > 0)),
        "mean_amplitude_ua": float(amp_eval.mean()),
        "switches_per_min": count_switches(amp_eval) / t_eval * 60.0,
    }
    if target_band is not None:
        lo, hi = target_band
        out["time_in_band"] = float(np.mean((pn >= lo) & (pn <= hi)))
        out["time_above_band"] = float(np.mean(pn > hi))
        out["time_below_band"] = float(np.mean(pn < lo))
    return out
