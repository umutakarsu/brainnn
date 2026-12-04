"""SynapseFlow — interactive sandbox for a sound-driven visual-cortex implant.

What is shown is a simulation. The stimulation parameters, safety limits and
phosphene model come from the cortical-prosthesis literature; the idea of
driving phosphenes from sound, and the onboarding ramp, are illustrative. See
``simulation/sandbox.py`` for the list of what is grounded and what is not.
"""

import sys
from pathlib import Path

# Make imports work both locally and on Streamlit Cloud
_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root / "src"))
sys.path.insert(0, str(_root))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from brainnn.calibration import stimulation as stim
from brainnn.calibration.neuroplasticity import (
    CI_WORD_SCORES_CHANG_2010,
    CI_WORD_SCORES_SLADEN_2017,
    DAYS_PER_MONTH,
    FAST_LEARNING_CURVE,
    LearningCurve,
    NeuroplasticityController,
    fit_saturating_curve,
    saturating_curve,
)
from brainnn.synesthesia.synesthesia_engine import SynesthesiaConfig
from simulation.sandbox import SimulationSandbox

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="SynapseFlow", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 1100px; }
    .step-box {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-left: 4px solid #10B981;
        border-radius: 0 12px 12px 0;
        padding: 20px 24px;
        margin: 12px 0;
    }
    .step-number {
        display: inline-block; background: #10B981; color: white;
        width: 32px; height: 32px; border-radius: 50%;
        text-align: center; line-height: 32px; font-weight: bold; margin-right: 10px;
    }
    .explanation {
        background: #eff6ff; border-radius: 8px; padding: 14px 18px;
        font-size: 14px; color: #1e40af; margin: 8px 0 16px 0; line-height: 1.6;
    }
    .caveat {
        background: #fffbeb; border-radius: 8px; padding: 12px 18px;
        font-size: 13px; color: #92400e; margin: 8px 0 16px 0; line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

SR = 44100
DURATION = 1.0
# Colours identify the three audio bands in the plots. They are not percepts.
BANDS = [
    ("Low band (20-250 Hz)", "#EF4444"),
    ("Mid band (250-4000 Hz)", "#10B981"),
    ("High band (4-20 kHz)", "#3B82F6"),
]
BAND_EDGES = [(20, 250), (250, 4000), (4000, 20000)]


def step(number: int, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="step-box"><span class="step-number">{number}</span>'
        f"<b>{title}</b> — {subtitle}</div>", unsafe_allow_html=True)


def explain(text: str, kind: str = "explanation") -> None:
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def make_audio(name: str) -> tuple[np.ndarray, str]:
    """Returns (audio_array, short_description)."""
    t = np.arange(int(SR * DURATION)) / SR
    if name == "Pure Tone (440 Hz)":
        audio = np.sin(2 * np.pi * 440 * t)
        desc = "A single 440 Hz sine wave"
    elif name == "Chord (110 + 440 + 5000 Hz)":
        audio = (0.4 * np.sin(2 * np.pi * 110 * t) + 0.35 * np.sin(2 * np.pi * 440 * t)
                 + 0.25 * np.sin(2 * np.pi * 5000 * t))
        desc = "Three tones, one in each band"
    elif name == "Rising Sweep (20 Hz to 8 kHz)":
        freq = np.linspace(20, 8000, len(t))
        audio = np.sin(2 * np.pi * np.cumsum(freq / SR))
        desc = "Frequency rises from 20 Hz to 8 kHz over one second"
    elif name == "Heartbeat":
        audio = np.zeros_like(t)
        for beat_start in np.arange(0, DURATION, 0.8):
            idx = int(beat_start * SR)
            if idx + 2000 < len(audio):
                env = np.exp(-np.arange(2000) / 300)
                audio[idx:idx + 2000] += 0.8 * env * np.sin(2 * np.pi * 60 * np.arange(2000) / SR)
            idx2 = idx + int(0.2 * SR)
            if idx2 + 1500 < len(audio):
                env2 = np.exp(-np.arange(1500) / 200)
                audio[idx2:idx2 + 1500] += 0.5 * env2 * np.sin(2 * np.pi * 80 * np.arange(1500) / SR)
        desc = "Two low thumps per beat"
    else:
        audio = np.random.default_rng(0).standard_normal(len(t))
        desc = "White noise: energy in every band"
    return audio / (np.max(np.abs(audio)) + 1e-8), desc


@st.cache_resource
def get_sandbox(master_gain: float) -> SimulationSandbox:
    config = SynesthesiaConfig(fft_window=1024, hop_size=256, max_latency_ms=25.0,
                               master_gain=master_gain)
    return SimulationSandbox(synesthesia_config=config, seed=42)


def learning_figure(training_days: float) -> go.Figure:
    """Cochlear-implant word scores, their fits, and the normalised curve."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=[
        "Source data: cochlear-implant word scores",
        "Learning curve used here (fraction of eventual gain)"])
    months = np.linspace(0, 12, 200)
    for points, label, color in [
        (CI_WORD_SCORES_SLADEN_2017, "Sladen 2017 (unilateral)", "#6366F1"),
        (CI_WORD_SCORES_CHANG_2010, "Chang 2010 (bilateral)", "#F59E0B"),
    ]:
        t, y = np.array(points).T
        start, plateau, tau = fit_saturating_curve(points)
        fig.add_trace(go.Scatter(x=t, y=y, mode="markers", marker=dict(color=color, size=9),
                                 name=label), row=1, col=1)
        fig.add_trace(go.Scatter(x=months, y=saturating_curve(months, start, plateau, tau),
                                 line=dict(color=color, dash="dot"),
                                 name=f"fit, tau = {tau:.2f} months"), row=1, col=1)
    days = months * DAYS_PER_MONTH
    for curve, label, color in [(LearningCurve(), "tau from Sladen 2017", "#6366F1"),
                                (FAST_LEARNING_CURVE, "tau from Chang 2010", "#F59E0B")]:
        fig.add_trace(go.Scatter(x=days, y=curve.fraction_of_plateau(days),
                                 line=dict(color=color), name=label), row=1, col=2)
    fig.add_vline(x=training_days, line_color="#EF4444", line_dash="dash", row=1, col=2)
    fig.update_xaxes(title_text="Months since activation", row=1, col=1)
    fig.update_yaxes(title_text="CNC words correct (%)", row=1, col=1)
    fig.update_xaxes(title_text="Days of training", row=1, col=2)
    fig.update_yaxes(title_text="Fraction of eventual gain", range=[0, 1.05], row=1, col=2)
    fig.update_layout(height=340, template="plotly_white", margin=dict(l=50, r=20, t=40, b=40),
                      legend=dict(orientation="h", y=-0.25, font=dict(size=10)))
    return fig


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("# SynapseFlow")
st.markdown("### Simulating a visual-cortex implant driven by sound")
explain(
    "<b>What is this?</b> A simulation of a 10 x 10 microelectrode array in primary visual "
    "cortex (V1). Sound is split into three frequency bands, each band drives one third of the "
    "array, and a published phosphene model predicts the spots of light the stimulation would "
    "evoke: where they are, how large and how bright.")
explain(
    "<b>What this is not.</b> Earlier versions said the implant would make you <em>see sounds as "
    "colours</em>. Electrical stimulation of visual cortex evokes small, essentially colourless "
    "spots of light, and there is no known way to pick their colour, so that claim is gone. "
    "Whether anyone could learn to use sound delivered this way has not been tested. "
    "Nothing here is a device design or a clinical protocol.", "caveat")

st.divider()

# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------
st.markdown("### Configure the simulation")
col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    audio_choice = st.selectbox(
        "Sound",
        ["Pure Tone (440 Hz)", "Chord (110 + 440 + 5000 Hz)",
         "Rising Sweep (20 Hz to 8 kHz)", "Heartbeat", "White Noise"],
        index=1)
with col_b:
    onboarding_day = st.select_slider(
        "Ramp day (illustrative)", options=list(range(1, 15)), value=14,
        help="Sets how much of the current range above each electrode's threshold is used. "
             "The 14-day ramp is a design placeholder with no source.")
with col_c:
    training_days = st.select_slider(
        "Days of training", options=[1, 7, 14, 30, 60, 90, 180, 365], value=14,
        help="Only moves the marker on the learning curve. It does not change the stimulation.")
with col_d:
    master_gain = st.select_slider("Band-level gain", options=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
                                   value=1.0)

if st.button("Run simulation", type="primary", use_container_width=True):
    st.session_state["has_run"] = True

if not st.session_state.get("has_run"):
    st.divider()
    explain(
        "Press the button to run. The chart below is the ramp that the 'ramp day' control "
        "steps through. It limits how much of the current range above threshold is used; it is "
        "an illustration of a cautious start, not a measured adaptation timeline.")
    schedule = NeuroplasticityController.default_schedule(14)
    days = list(schedule.keys())
    fig = go.Figure(go.Bar(
        x=days, y=[schedule[d] * 100 for d in days],
        marker_color=["#EF4444" if d == onboarding_day else "#10B981" if d < onboarding_day
                      else "#e2e8f0" for d in days],
        text=[f"{schedule[d] * 100:.0f}%" for d in days], textposition="outside"))
    fig.update_layout(
        title="Illustrative ramp: share of the current range above threshold in use",
        xaxis_title="Day", yaxis_title="Share of range (%)", yaxis_range=[0, 115], height=360,
        template="plotly_white", showlegend=False, xaxis=dict(dtick=1))
    st.plotly_chart(fig, use_container_width=True)
    st.stop()

# ---------------------------------------------------------------------------
# RUN
# ---------------------------------------------------------------------------
audio, audio_desc = make_audio(audio_choice)
sandbox = get_sandbox(master_gain)
with st.spinner("Simulating..."):
    result = sandbox.run(audio, onboarding_day=onboarding_day, training_days=training_days)

cal = result.calibration
array = result.array
levels = result.band_levels
n_frames = len(levels)
thr = result.thresholds_uA
working = np.isfinite(thr)
rows, cols = sandbox.grid_shape
frame_t_ms = np.arange(n_frames) * result.frame_ms

# ======================== STEP 1: THE SOUND ========================
st.divider()
step(1, "THE SOUND", "what the microphone picks up")
explain(f"<b>{audio_choice}</b>: {audio_desc}. The spectrum is split into three bands.")

col1, col2 = st.columns([3, 2])
with col1:
    show_n = min(int(0.05 * SR), len(audio))
    fig_wave = go.Figure(go.Scatter(
        x=np.arange(show_n) / SR * 1000, y=audio[:show_n],
        line=dict(color="#6366F1", width=1.5), fill="tozeroy", fillcolor="rgba(99,102,241,0.1)"))
    fig_wave.update_layout(title="Audio waveform (first 50 ms)", xaxis_title="Time (ms)",
                           yaxis_title="Amplitude", height=280, template="plotly_white",
                           margin=dict(l=50, r=20, t=40, b=40))
    st.plotly_chart(fig_wave, use_container_width=True)
with col2:
    spectrum = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1 / SR)
    fig_fft = go.Figure()
    for (flo, fhi), (name, color) in zip(BAND_EDGES, BANDS):
        m = (freqs >= flo) & (freqs < fhi)
        fig_fft.add_trace(go.Scatter(x=freqs[m], y=spectrum[m], line=dict(color=color, width=1.5),
                                     fill="tozeroy", name=name))
    fig_fft.update_layout(title="Spectrum, by band", xaxis_title="Frequency (Hz)",
                          yaxis_title="Magnitude", xaxis_type="log", height=280,
                          template="plotly_white", margin=dict(l=50, r=20, t=40, b=40),
                          legend=dict(orientation="h", y=1.15, font=dict(size=10)))
    st.plotly_chart(fig_fft, use_container_width=True)

# ======================== STEP 2: BAND LEVELS ========================
step(2, "BAND LEVELS", "three numbers per 20 ms frame")
explain(
    "Each band's energy is compressed and normalised to a level between 0 and 1, then averaged "
    f"over {result.frame_ms:.0f} ms stimulation frames. These three levels are all the "
    "information that reaches the implant. They are not colours.")
fig_lv = go.Figure()
for i, (name, color) in enumerate(BANDS):
    fig_lv.add_trace(go.Scatter(x=frame_t_ms, y=levels[:, i], line=dict(color=color, width=2),
                                name=name))
fig_lv.update_layout(height=280, template="plotly_white", xaxis_title="Time (ms)",
                     yaxis_title="Band level", yaxis_range=[0, 1.05],
                     margin=dict(l=50, r=20, t=20, b=40),
                     legend=dict(orientation="h", y=1.15, font=dict(size=10)))
st.plotly_chart(fig_lv, use_container_width=True)

# ======================== STEP 3: THE ARRAY ========================
step(3, "THE ARRAY", f"{sandbox.n_electrodes} electrodes in primary visual cortex")
explain(
    f"The array is a {rows} x {cols} grid at {array.pitch_mm} mm pitch "
    f"({(cols - 1) * array.pitch_mm:.1f} mm across), the footprint of the Utah array used by "
    "Fernandez et al. (2021). All of it sits in V1; no device spans several cortical areas. "
    "A retinotopic map of V1 (Polimeni et al. 2006, as used by the Dynaphos simulator) says where "
    "in the visual field each electrode's phosphene appears. Because the fovea is magnified in "
    f"cortex, the whole array covers only about {np.ptp(array.x_deg[array.in_v1]):.1f} x "
    f"{np.ptp(array.y_deg[array.in_v1]):.1f} degrees. The array's position "
    f"({array.center_ecc_deg:g} deg from fixation, left visual field) is a free choice of this "
    "simulation.")

col1, col2 = st.columns(2)
with col1:
    fig_vf = go.Figure()
    for b, (name, color) in enumerate(BANDS):
        m = (result.electrode_band == b) & working
        fig_vf.add_trace(go.Scatter(
            x=array.x_deg[m], y=array.y_deg[m], mode="markers",
            marker=dict(color=color, size=9), name=f"driven by {name.split(' (')[0].lower()}",
            text=[f"threshold {v:.0f} uA" for v in thr[m]]))
    m = ~working & array.in_v1
    fig_vf.add_trace(go.Scatter(x=array.x_deg[m], y=array.y_deg[m], mode="markers",
                                marker=dict(color="#d1d5db", size=9, symbol="x"),
                                name="not working"))
    fig_vf.update_layout(
        title="Where each electrode's phosphene falls in the visual field",
        xaxis_title="Horizontal position (deg; negative = left of fixation)",
        yaxis_title="Vertical position (deg)", height=420, template="plotly_white",
        yaxis=dict(scaleanchor="x"), margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(orientation="h", y=-0.2, font=dict(size=10)))
    st.plotly_chart(fig_vf, use_container_width=True)
with col2:
    thr_grid = np.where(working, thr, np.nan).reshape(rows, cols)
    fig_thr = go.Figure(go.Heatmap(z=thr_grid, colorscale="Viridis",
                                   colorbar=dict(title=dict(text="uA", side="right"))))
    fig_thr.update_layout(
        title="Phosphene threshold per electrode (blank = not working)",
        xaxis_title="Column (towards the periphery)", yaxis_title="Row", height=420,
        template="plotly_white", yaxis=dict(autorange="reversed"),
        margin=dict(l=50, r=20, t=50, b=40))
    st.plotly_chart(fig_thr, use_container_width=True)

st.markdown(f"""
| Quantity | Value | Where it comes from |
|---|---|---|
| Working electrodes | **{int(working.sum())} / {sandbox.n_electrodes}** | Synthetic: a share of electrodes is made unresponsive, matching the 88 of 96 that evoked phosphenes in Fernandez et al. 2021 |
| Median threshold | **{np.median(thr[working]):.0f} uA** | Dynaphos model, standard 166 ms train. Fernandez et al. measured 66.8 +/- 36.5 uA |
| Electrode impedance | **{np.median([p.impedance_ohm for p in cal.active_electrodes]) / 1e3:.0f} kOhm** (median) | Synthetic, drawn around the 47 +/- 4.8 kOhm reported by Fernandez et al. |
| Compute time per frame | **{result.latency_ms:.1f} ms** | This simulation on this machine. Not a device latency |
""")

# ======================== STEP 4: PULSES ========================
step(4, "THE PULSES", "charge-balanced biphasic pulse trains")
explain(
    f"Stimulators deliver regular trains of biphasic current pulses. Every electrode here uses "
    f"{result.pulse_width_us:.0f} us per phase, a {result.interphase_us:.0f} us gap and "
    f"{result.frequency_hz:.0f} pulses per second, the values Fernandez et al. used. The band "
    "level sets the <b>amplitude</b>: silence gives no stimulation, and a level of 1 gives the "
    "ceiling allowed by the safety limits. Each electrode starts from its own threshold.")

default_frame = int(np.argmax(result.percept_brightness)) if n_frames > 1 else 0
frame_idx = (st.slider("Frame", 0, n_frames - 1, default_frame,
                       help=f"Each frame is {result.frame_ms:.0f} ms")
             if n_frames > 1 else 0)
trains = result.pulse_trains(frame_idx)

col1, col2 = st.columns([3, 2])
with col1:
    fig_p = go.Figure()
    rows_tbl = []
    for b, (name, color) in enumerate(BANDS):
        members = np.where((result.electrode_band == b) & working)[0]
        if len(members) == 0:
            continue
        e = members[np.argsort(thr[members])[len(members) // 2]]  # median-threshold electrode
        t_ms, current = trains[e].waveform(dt_us=10)
        fig_p.add_trace(go.Scatter(x=t_ms, y=current, line=dict(color=color, width=1.2),
                                   name=f"electrode {e} ({name.split(' (')[0].lower()})"))
        rows_tbl.append(
            f"| {name.split(' (')[0]} | {levels[frame_idx, b]:.2f} | {e} | {thr[e]:.0f} | "
            f"{trains[e].amplitude_uA:.0f} | {trains[e].charge_per_phase_nC:.1f} |")
    fig_p.update_layout(
        title=f"Current on one electrode per band, frame {frame_idx}",
        xaxis_title="Time within the frame (ms)", yaxis_title="Current (uA)", height=320,
        template="plotly_white", margin=dict(l=50, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.3, font=dict(size=10)))
    st.plotly_chart(fig_p, use_container_width=True)
with col2:
    st.markdown("| Band | Level | Electrode | Threshold (uA) | Amplitude (uA) | Charge/phase (nC) |\n"
                "|---|---|---|---|---|---|\n" + "\n".join(rows_tbl))

s = result.safety
explain(
    f"<b>Safety limits.</b> These are microelectrodes, so the limit is on charge per phase; the "
    f"Shannon charge-density relation is for much larger contacts (Cogan et al. 2016). The hard "
    f"ceiling here is {s['ceiling_uA']:.0f} uA ({s['ceiling_charge_per_phase_nC']:.1f} nC/phase), "
    f"the largest stimulus Fernandez et al. delivered. This run peaked at "
    f"{s['max_charge_per_phase_nC']:.1f} nC/phase with {s['n_hard_violations']} violations. "
    f"<b>{s['n_electrodes_above_advisory']}</b> electrodes exceeded "
    f"{stim.MICRO_DAMAGE_THRESHOLD_NC:g} nC/phase, the approximate tissue-damage threshold "
    "Cogan et al. derive from animal microstimulation studies. That is unavoidable with these "
    "pulses: the model's minimum effective current, 23.9 uA, is already 4.1 nC/phase. The human "
    "study and the animal-derived threshold do not agree, and this simulation does not resolve "
    "that. Neither number is a validated safety limit.", "caveat")

# ======================== STEP 5: PERCEPT ========================
step(5, "THE PERCEPT", "phosphenes predicted by the model")
explain(
    "The Dynaphos model (van der Grinten et al. 2024) turns the pulse trains into phosphenes. "
    "Current above a minimum, scaled by pulse width and rate, charges a leaky integrator; a "
    "phosphene appears once it passes the electrode's threshold and brightens as it grows. "
    "Phosphene size grows with current and with distance from fixation. Phosphenes are drawn as "
    "white blobs because that is how they are usually described. The model sums the blobs; real "
    "multi-electrode percepts do not combine that simply.")

col1, col2 = st.columns([2, 3])
with col1:
    x0, x1, y0, y1 = array.field_extent_deg()
    img = result.render_percept(frame_idx, resolution=120)
    fig_img = go.Figure(go.Heatmap(
        z=img[::-1], x=np.linspace(x0, x1, img.shape[1]), y=np.linspace(y0, y1, img.shape[0]),
        colorscale="Gray", zmin=0, zmax=1, showscale=False))
    fig_img.update_layout(
        title=f"Predicted percept, frame {frame_idx} ({frame_idx * result.frame_ms:.0f} ms)",
        xaxis_title="Horizontal position (deg)", yaxis_title="Vertical position (deg)",
        height=380, template="plotly_white", yaxis=dict(scaleanchor="x"),
        margin=dict(l=50, r=20, t=40, b=40))
    st.plotly_chart(fig_img, use_container_width=True)
with col2:
    fig_b = go.Figure()
    for b, (name, color) in enumerate(BANDS):
        m = (result.electrode_band == b) & working
        if m.any():
            fig_b.add_trace(go.Scatter(x=frame_t_ms, y=result.phosphene_brightness[:, m].mean(axis=1),
                                       line=dict(color=color, width=2),
                                       name=f"electrodes on the {name.split(' (')[0].lower()}"))
    fig_b.add_trace(go.Scatter(x=frame_t_ms, y=result.percept_brightness,
                               line=dict(color="#1e293b", width=2, dash="dot"),
                               name="all working electrodes"))
    fig_b.add_vline(x=frame_idx * result.frame_ms, line_color="#94a3b8", line_dash="dash")
    fig_b.update_layout(title="Mean phosphene brightness over time (model units, 0 to 1)",
                        xaxis_title="Time (ms)", yaxis_title="Brightness", yaxis_range=[0, 1.05],
                        height=380, template="plotly_white", margin=dict(l=50, r=20, t=40, b=40),
                        legend=dict(orientation="h", y=-0.25, font=dict(size=10)))
    st.plotly_chart(fig_b, use_container_width=True)

on = result.amplitudes_uA[frame_idx] > 0
if on.any():
    sig = result.phosphene_sigma_deg[frame_idx][on]
    st.caption(
        f"Frame {frame_idx}: {int((result.phosphene_brightness[frame_idx] > 0).sum())} phosphenes "
        f"visible; modelled phosphene diameter {4 * sig.min():.2f} to {4 * sig.max():.2f} deg. "
        "Brightness fades during sustained stimulation because the model includes habituation.")

# ======================== STEP 6: ONBOARDING ========================
st.divider()
step(6, "STIMULATION LEVEL AND LEARNING", "two different things")
explain(
    f"<b>Stimulation level.</b> Amplitudes are set from each electrode's threshold. On ramp day "
    f"{onboarding_day} the simulation uses <b>{result.range_fraction:.0%}</b> of the range between "
    "threshold and ceiling. The ramp is a placeholder: no study was found that ramps stimulation "
    "on a calendar. Below, the same sound on three ramp days.")

compare_days = [1, 7, 14]
cols_cmp = st.columns(len(compare_days))
for col, day in zip(cols_cmp, compare_days):
    res = sandbox.run(audio, onboarding_day=day, training_days=training_days)
    f = int(np.argmax(res.percept_brightness))
    img = res.render_percept(f, resolution=90)
    fig_c = go.Figure(go.Heatmap(z=img[::-1], colorscale="Gray", zmin=0, zmax=1, showscale=False))
    fig_c.update_layout(
        title=dict(text=f"Day {day}: {res.range_fraction:.0%} of range, "
                        f"mean brightness {res.percept_brightness.mean():.2f}",
                   font=dict(size=12)),
        height=260, margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    col.plotly_chart(fig_c, use_container_width=True)

explain(
    f"<b>Learning.</b> Being able to use a new sensory signal takes training and levels off. The "
    f"curve below takes its time scale from cochlear-implant word-recognition scores, the "
    f"best-documented case. After <b>{training_days}</b> days of training it gives "
    f"<b>{result.learning_fraction:.0%}</b> of the eventual gain with the slower time constant "
    f"and {float(FAST_LEARNING_CURVE.fraction_of_plateau(training_days)):.0%} with the faster one.")
st.plotly_chart(learning_figure(training_days), use_container_width=True)
explain(
    "The two cochlear-implant studies give time constants that differ six-fold, and applying "
    "either to a visual-cortex implant is an assumption. No learning time course for such a "
    "device was found. In Fernandez et al. the participant needed about two months of near-daily "
    "sessions just to tell evoked phosphenes from spontaneous ones. The curve says how fast "
    "learning might go, not how good the final result would be.", "caveat")

st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:12px; padding:20px 0;">
    SynapseFlow Neural Simulation Sandbox — Built by Umut Akarsu<br>
    A simulation for exploring ideas. Not a medical device or a clinical protocol.
</div>
""", unsafe_allow_html=True)
