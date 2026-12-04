#!/usr/bin/env python3
"""
IC-LEM Dashboard — In Silico Closed-Loop Emotional Modulation
==============================================================
"Beyond the Pill": three drug conditions and one closed-loop implant
condition in the same toy LIF circuit.

The reader picks a condition and sees the run. Parameters are fixed.
What is simulated and what is a hand-set assumption is stated on the page.
"""

import os
import sys
import types

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:  # `streamlit run` adds it; other launchers may not
    sys.path.insert(0, _HERE)

from translations import t  # noqa: E402


# ══════════════════════════════════════════════════════════════════════════════
#  SHARED THEME
# ══════════════════════════════════════════════════════════════════════════════

def _fallback_ui():
    """Minimal stand-in for ``brainnn.ui`` when the package is not available.

    Same palette and helper names, built from native Streamlit elements only,
    so a standalone deployment of this folder still runs.
    """
    palette = {
        "accent": "#264653", "ink": "#1f2933", "muted": "#5b6770", "faint": "#9aa7ad",
        "rule": "#e3e6e8", "grid": "#eeeeee", "surface": "#fafafa",
    }
    series = ["#264653", "#2a9d8f", "#e9a23b", "#e76f51", "#6d597a", "#8d99ae"]
    semantic = {"reference": "#2a9d8f", "contrast": "#e63946", "good": "#2a9d8f",
                "bad": "#c8553d", "neutral": "#aab4ba"}
    sequential = [[0.0, "#f6f8f8"], [0.5, "#8fb3ad"], [1.0, "#264653"]]

    def apply_theme():
        import plotly.io as pio

        axis = dict(gridcolor=palette["grid"], linecolor=palette["rule"],
                    zerolinecolor=palette["rule"])
        pio.templates["brainnn"] = go.layout.Template(layout=dict(
            font=dict(size=13, color=palette["ink"]),
            title=dict(font=dict(size=14), x=0, xanchor="left"),
            paper_bgcolor="white", plot_bgcolor="white", colorway=series,
            xaxis=axis, yaxis=axis,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(l=48, r=16, t=48, b=44),
            colorscale=dict(sequential=sequential),
        ))
        pio.templates.default = "brainnn"

    def layout(**overrides):
        return dict(template="brainnn", **overrides)

    def section(title, caption=None, step=None):
        st.header(f"{step}  {title}" if step else title)
        if caption:
            st.caption(caption)

    def state_card(title, *lines):
        st.markdown(f"**{title}**")
        for line in lines:
            st.caption(line)

    return types.SimpleNamespace(
        PALETTE=palette, SERIES=series, SEMANTIC=semantic, SEQUENTIAL=sequential,
        apply_theme=apply_theme, layout=layout, section=section,
        state_card=state_card, footnote=st.caption,
    )


# The dashboard may be deployed on its own, without the brainnn package.
_SRC = os.path.join(_HERE, os.pardir, "src")
if os.path.isdir(_SRC):
    sys.path.insert(0, os.path.abspath(_SRC))
try:
    from brainnn import ui
except Exception:  # package or module missing: use the local copy of the theme
    ui = _fallback_ui()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="IC-LEM | Beyond the Pill",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.apply_theme()

# Chart colours. Each one stands for the same thing on every chart.
C_BLA = ui.SERIES[3]
C_MPFC = ui.SERIES[0]
C_NAC = ui.SERIES[4]
C_STIM = ui.SERIES[1]
C_REF = ui.PALETTE["muted"]

# ══════════════════════════════════════════════════════════════════════════════
#  LANGUAGE SELECTOR (sidebar)
# ══════════════════════════════════════════════════════════════════════════════

LANG_OPTIONS = {"Türkçe": "tr", "English": "en", "Deutsch": "de"}

lang_name = st.sidebar.selectbox(
    "Dil / Language / Sprache", list(LANG_OPTIONS.keys()), index=0, key="lang"
)
L = LANG_OPTIONS[lang_name]

# ══════════════════════════════════════════════════════════════════════════════
#  INTERNAL DRUG PARAMETERS (hidden from user)
# ══════════════════════════════════════════════════════════════════════════════

DRUG_PARAMS = {
    "ssri": {
        "global_gain": 1.10, "onset_delay_ms": 800, "onset_sigmoid_k": 0.01,
        "blunting_factor": 0.40, "gaba_boost": 0.0, "bla_drive_reduction": 0.15,
        "mpfc_bla_boost": 0.0, "plasticity": 0.0, "decay_time_ms": None,
        "closed_loop": False,
    },
    "benzo": {
        "global_gain": 1.0, "onset_delay_ms": 0, "onset_sigmoid_k": 0.1,
        "blunting_factor": 0.20, "gaba_boost": 0.50, "bla_drive_reduction": 0.60,
        "mpfc_bla_boost": 0.0, "plasticity": 0.0, "decay_time_ms": None,
        "closed_loop": False,
    },
    "ketamine": {
        "global_gain": 1.0, "onset_delay_ms": 50, "onset_sigmoid_k": 0.05,
        "blunting_factor": 0.05, "gaba_boost": 0.0, "bla_drive_reduction": 0.10,
        "mpfc_bla_boost": 0.45, "plasticity": 0.50, "decay_time_ms": 1200,
        "closed_loop": False,
    },
    "iclem": {
        "global_gain": 1.0, "onset_delay_ms": 0, "onset_sigmoid_k": 1.0,
        "blunting_factor": 0.0, "gaba_boost": 0.0, "bla_drive_reduction": 0.0,
        "mpfc_bla_boost": 0.0, "plasticity": 0.0, "decay_time_ms": None,
        "closed_loop": True,
    },
}

# Fixed simulation parameters (optimized for MDD scenario)
SIM_DURATION_MS = 2000
NOISE_LEVEL = 0.20
THRESHOLD_HZ = 60.0
STIM_CURRENT = 2.5
W_MPFC_BLA = 0.15  # MDD baseline


# ══════════════════════════════════════════════════════════════════════════════
#  NEURAL CIRCUIT SIMULATION (LIF — pure NumPy)
# ══════════════════════════════════════════════════════════════════════════════

class LIFNetwork:
    """Leaky Integrate-and-Fire network: BLA, mPFC, NAc populations."""

    def __init__(self, n_bla=100, n_mpfc=50, n_nac=30, dt_ms=0.1):
        self.n_bla = n_bla
        self.n_mpfc = n_mpfc
        self.n_nac = n_nac
        self.dt = dt_ms
        self.v_rest = -65.0
        self.v_thresh = -50.0
        self.v_reset = -65.0
        self.tau_bla = 10.0
        self.tau_mpfc = 20.0
        self.tau_nac = 15.0
        self.R = 100.0
        self.refrac_ms = 2.0

        self.v_bla = np.full(n_bla, self.v_rest)
        self.v_mpfc = np.full(n_mpfc, self.v_rest)
        self.v_nac = np.full(n_nac, self.v_rest)
        self.ref_bla = np.zeros(n_bla)
        self.ref_mpfc = np.zeros(n_mpfc)
        self.ref_nac = np.zeros(n_nac)

        self.I_bla_base = 0.30 + 0.15 * np.random.rand(n_bla)
        self.I_mpfc_base = np.full(n_mpfc, 0.05)
        self.I_nac_base = 0.15 + 0.05 * np.random.rand(n_nac)

        self.W_bla_mpfc = 0.8
        self.W_mpfc_bla = 0.15
        self.W_bla_bla = 0.3
        self.W_bla_nac = 0.2

        self.conn_bla_mpfc = (np.random.rand(n_bla, n_mpfc) < 0.3).astype(float)
        self.conn_mpfc_bla = (np.random.rand(n_mpfc, n_bla) < 0.4).astype(float)
        self.conn_bla_bla = (np.random.rand(n_bla, n_bla) < 0.1).astype(float)
        np.fill_diagonal(self.conn_bla_bla, 0)
        self.conn_bla_nac = (np.random.rand(n_bla, n_nac) < 0.2).astype(float)

    def step(self, I_bla_ext, I_mpfc_ext, I_nac_ext,
             spikes_bla_prev, spikes_mpfc_prev,
             W_mpfc_bla_eff, W_bla_bla_eff, global_gain=1.0,
             gaba_boost=0.0, blunting_factor=0.0):

        syn_bla_to_mpfc = np.zeros(self.n_mpfc)
        if len(spikes_bla_prev) > 0:
            syn_bla_to_mpfc = self.W_bla_mpfc * global_gain * \
                self.conn_bla_mpfc[spikes_bla_prev, :].sum(axis=0)

        syn_mpfc_to_bla = np.zeros(self.n_bla)
        if len(spikes_mpfc_prev) > 0:
            syn_mpfc_to_bla = W_mpfc_bla_eff * (1.0 + gaba_boost) * \
                self.conn_mpfc_bla[spikes_mpfc_prev, :].sum(axis=0)

        syn_bla_to_bla = np.zeros(self.n_bla)
        if len(spikes_bla_prev) > 0:
            syn_bla_to_bla = W_bla_bla_eff * global_gain * \
                self.conn_bla_bla[spikes_bla_prev, :].sum(axis=0)

        syn_bla_to_nac = np.zeros(self.n_nac)
        if len(spikes_bla_prev) > 0:
            syn_bla_to_nac = self.W_bla_nac * global_gain * \
                self.conn_bla_nac[spikes_bla_prev, :].sum(axis=0)

        active_bla = self.ref_bla <= 0
        dv_bla = (-(self.v_bla - self.v_rest) + self.R * I_bla_ext -
                  syn_mpfc_to_bla + syn_bla_to_bla * 0.5) / self.tau_bla * self.dt
        if blunting_factor > 0:
            dv_bla *= (1.0 - blunting_factor * 0.5)
        self.v_bla[active_bla] += dv_bla[active_bla]

        active_mpfc = self.ref_mpfc <= 0
        dv_mpfc = (-(self.v_mpfc - self.v_rest) + self.R * I_mpfc_ext +
                   syn_bla_to_mpfc * 0.5) / self.tau_mpfc * self.dt
        self.v_mpfc[active_mpfc] += dv_mpfc[active_mpfc]

        active_nac = self.ref_nac <= 0
        dv_nac = (-(self.v_nac - self.v_rest) + self.R * I_nac_ext +
                  syn_bla_to_nac * 0.3) / self.tau_nac * self.dt
        if blunting_factor > 0:
            dv_nac *= (1.0 - blunting_factor)
        self.v_nac[active_nac] += dv_nac[active_nac]

        spikes_bla = np.where(self.v_bla >= self.v_thresh)[0]
        spikes_mpfc = np.where(self.v_mpfc >= self.v_thresh)[0]
        spikes_nac = np.where(self.v_nac >= self.v_thresh)[0]

        self.v_bla[spikes_bla] = self.v_reset
        self.v_mpfc[spikes_mpfc] = self.v_reset
        self.v_nac[spikes_nac] = self.v_reset

        self.ref_bla[spikes_bla] = self.refrac_ms
        self.ref_mpfc[spikes_mpfc] = self.refrac_ms
        self.ref_nac[spikes_nac] = self.refrac_ms
        self.ref_bla = np.maximum(0, self.ref_bla - self.dt)
        self.ref_mpfc = np.maximum(0, self.ref_mpfc - self.dt)
        self.ref_nac = np.maximum(0, self.ref_nac - self.dt)

        return spikes_bla, spikes_mpfc, spikes_nac


@st.cache_data(show_spinner=False)
def run_simulation(mode_key):
    """Run full simulation for a given treatment mode."""
    np.random.seed(42)

    dp = DRUG_PARAMS[mode_key]
    dt = 0.1
    n_steps = int(SIM_DURATION_MS / dt)
    sense_window_steps = int(20.0 / dt)

    net = LIFNetwork(n_bla=100, n_mpfc=50, n_nac=30, dt_ms=dt)

    is_closed_loop = dp["closed_loop"]
    global_gain = dp["global_gain"]
    onset_delay = dp["onset_delay_ms"]
    onset_k = dp["onset_sigmoid_k"]
    blunting = dp["blunting_factor"]
    gaba_boost = dp["gaba_boost"]
    bla_drive_red = dp["bla_drive_reduction"]
    plasticity = dp["plasticity"]
    decay_time = dp["decay_time_ms"]

    record_interval = int(1.0 / dt)
    n_records = n_steps // record_interval + 1

    bla_rates = np.zeros(n_records)
    nac_rates = np.zeros(n_records)
    stim_log = np.zeros(n_records)
    time_log = np.zeros(n_records)

    bla_spike_times = []
    bla_spike_ids = []
    mpfc_spike_times = []
    mpfc_spike_ids = []

    bla_spike_buffer = np.zeros(sense_window_steps)
    buffer_idx = 0
    prev_bla = np.array([], dtype=int)
    prev_mpfc = np.array([], dtype=int)
    W_mpfc_bla_eff = W_MPFC_BLA
    rec_idx = 0
    cl_start = 500.0

    for step in range(n_steps):
        t_ms = step * dt

        if is_closed_loop:
            drug_effect = 0.0
            c_blunting = c_gaba = 0.0
            c_gain = 1.0
        else:
            drug_effect = 1.0 / (1.0 + np.exp(-onset_k * (t_ms - onset_delay)))
            if decay_time is not None and t_ms > onset_delay + 200:
                drug_effect *= np.exp(-(t_ms - onset_delay - 200) / decay_time)
            c_blunting = blunting * drug_effect
            c_gaba = gaba_boost * drug_effect
            c_gain = 1.0 + (global_gain - 1.0) * drug_effect
            if plasticity > 0:
                W_mpfc_bla_eff = W_MPFC_BLA + (plasticity * drug_effect)

        I_bla = net.I_bla_base.copy()
        if not is_closed_loop:
            I_bla *= (1.0 - bla_drive_red * drug_effect)
        I_bla += NOISE_LEVEL * np.random.randn(net.n_bla) * 0.1

        I_mpfc = net.I_mpfc_base.copy()
        I_mpfc += NOISE_LEVEL * np.random.randn(net.n_mpfc) * 0.02

        I_nac = net.I_nac_base.copy()
        if not is_closed_loop:
            I_nac *= (1.0 - c_blunting * 0.5)
        I_nac += NOISE_LEVEL * np.random.randn(net.n_nac) * 0.03

        stim_on = False
        if is_closed_loop and t_ms >= cl_start:
            window_spikes = bla_spike_buffer.sum()
            rate = (window_spikes / net.n_bla) / 0.02
            noisy_rate = rate + NOISE_LEVEL * np.random.randn() * 10.0
            if noisy_rate > THRESHOLD_HZ:
                stim_on = True
                I_mpfc += STIM_CURRENT
                I_bla -= 0.15

        sp_bla, sp_mpfc, sp_nac = net.step(
            I_bla, I_mpfc, I_nac, prev_bla, prev_mpfc,
            W_mpfc_bla_eff,
            net.W_bla_bla * c_gain if not is_closed_loop else net.W_bla_bla,
            global_gain=c_gain if not is_closed_loop else 1.0,
            gaba_boost=c_gaba if not is_closed_loop else 0.0,
            blunting_factor=c_blunting if not is_closed_loop else 0.0,
        )

        bla_spike_buffer[buffer_idx % sense_window_steps] = len(sp_bla)
        buffer_idx += 1
        prev_bla = sp_bla
        prev_mpfc = sp_mpfc

        if step % 10 == 0:
            for idx in sp_bla:
                bla_spike_times.append(t_ms)
                bla_spike_ids.append(idx)
            for idx in sp_mpfc:
                mpfc_spike_times.append(t_ms)
                mpfc_spike_ids.append(idx)

        if step % record_interval == 0 and rec_idx < n_records:
            bla_rates[rec_idx] = (bla_spike_buffer.sum() / 100) / 0.02
            nac_rates[rec_idx] = len(sp_nac) / 30 / (dt / 1000.0)
            stim_log[rec_idx] = 1.0 if stim_on else 0.0
            time_log[rec_idx] = t_ms
            rec_idx += 1

    kernel = np.ones(50) / 50
    bla_smooth = np.convolve(bla_rates[:rec_idx], kernel, mode='same')
    nac_smooth = np.convolve(nac_rates[:rec_idx], kernel, mode='same')
    time = time_log[:rec_idx]

    bl_mask = time < 400
    end_mask = time > (SIM_DURATION_MS - 400)
    bl_bla = np.mean(bla_smooth[bl_mask]) if bl_mask.any() else 1
    end_bla = np.mean(bla_smooth[end_mask]) if end_mask.any() else 0
    bla_red = ((bl_bla - end_bla) / max(bl_bla, 1)) * 100

    bl_nac = np.mean(nac_smooth[bl_mask]) if bl_mask.any() else 1
    end_nac = np.mean(nac_smooth[end_mask]) if end_mask.any() else 0
    nac_red = ((bl_nac - end_nac) / max(bl_nac, 1)) * 100

    stim_ratio = np.mean(stim_log[:rec_idx][time > cl_start]) * 100 if is_closed_loop else 0

    return {
        "time": time, "bla_rates": bla_smooth, "nac_rates": nac_smooth,
        "stim_log": stim_log[:rec_idx],
        "bla_spike_t": np.array(bla_spike_times), "bla_spike_i": np.array(bla_spike_ids),
        "mpfc_spike_t": np.array(mpfc_spike_times), "mpfc_spike_i": np.array(mpfc_spike_ids),
        "bla_reduction": bla_red, "nac_reduction": nac_red, "stim_ratio": stim_ratio,
    }


@st.cache_data
def compute_efield(grid_size=100, sigma=0.3):
    """Compute monopolar and phased array E-field."""
    x = np.linspace(-5, 5, grid_size)
    X, Y = np.meshgrid(x, x)
    r_mono = np.maximum(np.sqrt(X**2 + Y**2), 0.05)
    V_mono = 1.0 / (4 * np.pi * sigma * r_mono)

    epos = [(-3, -3), (3, -3), (-3, 3), (3, 3)]
    V_ph = np.zeros_like(X)
    for (ex, ey) in epos:
        r = np.maximum(np.sqrt((X-ex)**2 + (Y-ey)**2), 0.05)
        d = np.sqrt(ex**2 + ey**2)
        phi = -2 * np.pi * d / 7.692
        V_ph += np.cos(phi) / (4 * np.pi * sigma * r)
    return X, Y, V_mono, V_ph, epos


# ══════════════════════════════════════════════════════════════════════════════
#  TREATMENT MODES — user-facing labels live in translations.py
# ══════════════════════════════════════════════════════════════════════════════

MODE_KEYS = ["ssri", "benzo", "ketamine", "iclem"]

# Hand-set, illustrative values. Not outputs of the simulation.
ONSET_KEY = {"ssri": "onset_ssri", "benzo": "onset_benzo",
             "ketamine": "onset_ketamine", "iclem": "onset_iclem"}
ASSUMED_SELECTIVITY = {"ssri": "~10%", "benzo": "~5%", "ketamine": "~45%", "iclem": "98%"}
ASSUMED_SCORE = {"ssri": 35, "benzo": 20, "ketamine": 55, "iclem": 95}
TABLE_PREFIX = {"ssri": "ssri", "benzo": "benzo", "ketamine": "ket", "iclem": "iclem"}
TABLE_ROWS = ["onset", "spatial", "bla", "blunting", "cognitive", "addiction",
              "targeting", "dosing", "reversibility", "longterm"]
TABLE_ROW_LABEL = {"onset": "tbl_onset", "spatial": "tbl_spatial", "bla": "tbl_bla_ctrl",
                   "blunting": "tbl_blunting", "cognitive": "tbl_cognitive",
                   "addiction": "tbl_addiction", "targeting": "tbl_targeting",
                   "dosing": "tbl_dosing", "reversibility": "tbl_reversibility",
                   "longterm": "tbl_longterm"}


def _subsample(n, max_pts):
    """Indices of at most ``max_pts`` of ``n`` points, for the raster."""
    if n > max_pts:
        return np.random.choice(n, max_pts, replace=False)
    return np.arange(n)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Header and scope ──
    st.title(t("page_title", L))
    st.caption(t("page_subtitle", L))
    st.markdown(t("scope_note", L))

    # ── Condition selector ──
    st.sidebar.header(t("sidebar_title", L))
    selected_key = st.sidebar.radio(
        t("mode_label", L), MODE_KEYS,
        format_func=lambda k: t(f"label_{k}", L), key="selected_mode",
    )
    label = t(f"label_{selected_key}", L)

    with st.spinner(t("running_spinner", L)):
        results = run_simulation(selected_key)
        # The closed-loop run is always needed for the comparison.
        iclem_results = run_simulation("iclem") if selected_key != "iclem" else results

    ui.section(label, t(f"desc_{selected_key}", L))

    # ══════════════════════════════════════════════════════════════════════
    #  TOP METRICS
    # ══════════════════════════════════════════════════════════════════════

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(t("metric_bla_reduction", L), f"{results['bla_reduction']:.1f}%")
    if selected_key == "iclem":
        c2.metric(t("metric_stim_ratio", L), f"{results['stim_ratio']:.1f}%")
    else:
        c2.metric(t("metric_nac_blunting", L), f"{results['nac_reduction']:.1f}%")
    c3.metric(t("metric_onset", L), t(ONSET_KEY[selected_key], L))
    c4.metric(t("metric_precision", L), ASSUMED_SELECTIVITY[selected_key])
    st.caption(t("metric_note", L))

    # ══════════════════════════════════════════════════════════════════════
    #  TABS
    # ══════════════════════════════════════════════════════════════════════

    if selected_key == "iclem":
        tab_names = [t("tab_neural", L), t("tab_efield", L),
                     t("tab_comparison", L), t("tab_analysis", L)]
    else:
        tab_names = [t("tab_neural", L), t("tab_comparison", L), t("tab_analysis", L)]

    tabs = st.tabs(tab_names)
    tab_idx = 0

    # ── TAB: Neural Activity ──
    with tabs[tab_idx]:
        tab_idx += 1
        st.subheader(t("neural_title", L))
        st.caption(t("neural_caption", L))

        time_arr = results["time"]
        bla_r = results["bla_rates"]

        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                t("plot_raster_title", L),
                t("plot_bla_rate_title", L),
                t("plot_nac_title", L) if selected_key != "iclem" else t("plot_stim_title", L),
            ),
            vertical_spacing=0.10,
            row_heights=[0.35, 0.35, 0.30]
        )
        # Left-align the panel titles, like every other heading on the page.
        fig.update_annotations(x=0, xanchor="left", font_size=13)

        # Raster — BLA
        if len(results["bla_spike_t"]) > 0:
            idx = _subsample(len(results["bla_spike_t"]), 12000)
            fig.add_trace(go.Scattergl(
                x=results["bla_spike_t"][idx], y=results["bla_spike_i"][idx],
                mode='markers', marker=dict(size=1.5, color=C_BLA, opacity=0.5),
                name=t("legend_bla_spikes", L), showlegend=True
            ), row=1, col=1)

        # Raster — mPFC
        if len(results["mpfc_spike_t"]) > 0:
            idx = _subsample(len(results["mpfc_spike_t"]), 6000)
            fig.add_trace(go.Scattergl(
                x=results["mpfc_spike_t"][idx], y=results["mpfc_spike_i"][idx] + 100,
                mode='markers', marker=dict(size=1.5, color=C_MPFC, opacity=0.5),
                name=t("legend_mpfc_spikes", L), showlegend=True
            ), row=1, col=1)

        if selected_key == "iclem":
            fig.add_vline(x=500, line_dash="dash", line_color=C_REF, line_width=1,
                          annotation_text=t("legend_cl_on", L), row=1, col=1)

        # BLA firing rate
        fig.add_trace(go.Scatter(
            x=time_arr, y=bla_r, mode='lines',
            line=dict(color=C_BLA, width=2),
            name=t("legend_bla_rate", L)
        ), row=2, col=1)
        fig.add_hline(y=THRESHOLD_HZ, line_dash="dash", line_color=C_REF, line_width=1,
                      annotation_text=f"{t('legend_threshold', L)}: {THRESHOLD_HZ:.0f} Hz",
                      row=2, col=1)

        if selected_key == "iclem":
            stim = results["stim_log"]
            stim_mask = stim > 0.5
            if stim_mask.any():
                fig.add_trace(go.Scatter(
                    x=time_arr[stim_mask], y=bla_r[stim_mask],
                    mode='markers', marker=dict(size=3, color=C_STIM, opacity=0.3),
                    name=t("legend_stim_active", L)
                ), row=2, col=1)

        # Row 3: NAc (drugs) or Stim timing (IC-LEM)
        if selected_key == "iclem":
            fig.add_trace(go.Scatter(
                x=time_arr, y=results["stim_log"],
                mode='lines', line=dict(color=C_STIM, width=1),
                name=t("legend_stim_onoff", L)
            ), row=3, col=1)
        else:
            fig.add_trace(go.Scatter(
                x=time_arr, y=results["nac_rates"],
                mode='lines', line=dict(color=C_NAC, width=2),
                name=t("legend_nac_rate", L)
            ), row=3, col=1)

        fig.update_layout(**ui.layout(
            height=750,
            legend=dict(orientation="h", yanchor="bottom", y=1.05, x=0),
            margin=dict(t=90, b=40),
        ))
        fig.update_xaxes(title_text=t("axis_time", L), row=3, col=1)
        fig.update_yaxes(title_text=t("axis_neuron", L), row=1, col=1)
        fig.update_yaxes(title_text=t("axis_hz", L), row=2, col=1)
        if selected_key == "iclem":
            fig.update_yaxes(title_text=t("axis_onoff", L), row=3, col=1)
        else:
            fig.update_yaxes(title_text=t("axis_hz", L), row=3, col=1)

        st.plotly_chart(fig, use_container_width=True)

    # ── TAB: E-field (only for IC-LEM) ──
    if selected_key == "iclem":
        with tabs[tab_idx]:
            tab_idx += 1
            st.subheader(t("efield_title", L))
            st.caption(t("efield_caption", L))

            X, Y, V_mono, V_ph, epos = compute_efield()
            grid = np.linspace(-5, 5, 100)
            target_marker = dict(symbol='x', size=11, color=ui.SERIES[3],
                                 line=dict(width=1, color="white"))
            ce1, ce2 = st.columns(2)

            with ce1:
                fig_m = go.Figure(data=go.Heatmap(
                    z=V_mono, x=grid, y=grid,
                    colorscale=ui.SEQUENTIAL,
                    colorbar=dict(title=t("efield_colorbar", L)),
                    zmin=0, zmax=np.percentile(V_mono, 98)
                ))
                fig_m.add_trace(go.Scatter(
                    x=[0], y=[0], mode='markers', marker=target_marker,
                    name=t("efield_legend_target", L)))
                fig_m.update_layout(**ui.layout(
                    title=t("efield_mono_title", L),
                    xaxis_title="x (mm)", yaxis_title="y (mm)",
                    height=480, yaxis=dict(scaleanchor="x"), showlegend=True))
                st.plotly_chart(fig_m, use_container_width=True)

            with ce2:
                # The array potential is negative everywhere on this grid, so
                # the colour range is taken from the data itself.
                fig_p = go.Figure(data=go.Heatmap(
                    z=V_ph, x=grid, y=grid,
                    colorscale=ui.SEQUENTIAL,
                    colorbar=dict(title=t("efield_colorbar", L)),
                    zmin=np.percentile(V_ph, 2), zmax=np.percentile(V_ph, 98)
                ))
                fig_p.add_trace(go.Scatter(
                    x=[p[0] for p in epos], y=[p[1] for p in epos], mode='markers',
                    marker=dict(symbol='triangle-up', size=11, color=ui.SERIES[2],
                                line=dict(width=1, color="white")),
                    name=t("efield_legend_electrodes", L)))
                fig_p.add_trace(go.Scatter(
                    x=[0], y=[0], mode='markers', marker=target_marker,
                    name=t("efield_legend_target", L)))
                fig_p.update_layout(**ui.layout(
                    title=t("efield_phased_title", L),
                    xaxis_title="x (mm)", yaxis_title="y (mm)",
                    height=480, yaxis=dict(scaleanchor="x"), showlegend=True))
                st.plotly_chart(fig_p, use_container_width=True)

            # Profile comparison
            st.subheader(t("efield_profile_title", L))
            st.caption(t("efield_profile_caption", L))
            mid = 50
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(
                x=grid, y=V_mono[mid, :] / np.max(V_mono[mid, :]),
                mode='lines', line=dict(color=ui.SERIES[0], width=2),
                name=t("efield_legend_mono", L)))
            fig_pr.add_trace(go.Scatter(
                x=grid, y=V_ph[mid, :] / np.max(V_ph[mid, :]),
                mode='lines', line=dict(color=ui.SERIES[2], width=2),
                name=t("efield_legend_phased", L)))
            fig_pr.add_vline(x=0, line_dash="dash", line_color=C_REF, line_width=1,
                             annotation_text=t("efield_legend_target_line", L))
            fig_pr.update_layout(**ui.layout(
                xaxis_title="x (mm)", yaxis_title=t("efield_axis_norm", L), height=380))
            st.plotly_chart(fig_pr, use_container_width=True)

    # ── TAB: Comparison Table ──
    with tabs[tab_idx]:
        tab_idx += 1
        st.subheader(t("comp_title", L))
        st.caption(t("comp_subtitle", L))

        tbl = {t("tbl_param", L): [t(TABLE_ROW_LABEL[r], L) for r in TABLE_ROWS]}
        for key in MODE_KEYS:
            column = []
            for row in TABLE_ROWS:
                if key == "iclem" and row == "bla":
                    # The only simulated cell: BLA reduction of the closed-loop run.
                    column.append(f"{iclem_results['bla_reduction']:.0f}% "
                                  f"({t('tbl_this_run', L)})")
                else:
                    column.append(t(f"{TABLE_PREFIX[key]}_{row}", L))
            tbl[t(f"short_{key}", L)] = column

        st.dataframe(tbl, use_container_width=True, hide_index=True)

        # Hand-set scores
        st.subheader(t("comp_numerical", L))
        st.caption(t("comp_numerical_caption", L))
        order = MODE_KEYS[::-1]  # first condition at the top of the chart
        fig_s = go.Figure(go.Bar(
            x=[ASSUMED_SCORE[k] for k in order],
            y=[t(f"short_{k}", L) for k in order],
            orientation="h",
            marker_color=[ui.PALETTE["accent"] if k == selected_key
                          else ui.SEMANTIC["neutral"] for k in order],
            text=[str(ASSUMED_SCORE[k]) for k in order],
            textposition="outside", cliponaxis=False,
        ))
        fig_s.update_layout(**ui.layout(
            height=230, showlegend=False, bargap=0.45,
            xaxis=dict(range=[0, 100], title=t("comp_score", L)),
            margin=dict(t=10, b=44),
        ))
        st.plotly_chart(fig_s, use_container_width=True)

    # ── TAB: Model notes ──
    with tabs[tab_idx]:
        st.subheader(t("analysis_title", L))
        st.markdown(t(f"analysis_{selected_key}", L))

        # Closed-loop condition, for the drug modes
        if selected_key != "iclem":
            st.subheader(t("analysis_iclem_rec", L))
            st.markdown(t("iclem_recommendation", L))
            n1, n2 = st.columns(2)
            n1.metric(f"{t('metric_nac_blunting', L)}: {t(f'short_{selected_key}', L)}",
                      f"{results['nac_reduction']:.1f}%")
            n2.metric(f"{t('metric_nac_blunting', L)}: {t('short_iclem', L)}",
                      f"{iclem_results['nac_reduction']:.1f}%")

        # Mechanism details
        st.subheader(t("analysis_drug_detail_title", L))
        details = t(f"detail_{selected_key}", L)
        if isinstance(details, dict):
            for key, val in details.items():
                st.markdown(f"**{key}:** {val}")

    # ── Footer ──
    st.divider()
    ui.footnote(t("footer", L))


if __name__ == "__main__":
    main()
