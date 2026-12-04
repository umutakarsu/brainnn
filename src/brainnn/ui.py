"""Shared look for the Streamlit apps.

One palette, one chart template and a few plain helpers, so every dashboard
in the repo reads as the same instrument. The style is deliberately quiet:
headings and captions instead of coloured boxes, one accent colour, no emoji,
and colour used only where it carries meaning (a data series, right vs wrong).

Usage, at the top of an app after ``st.set_page_config``::

    from brainnn import ui
    ui.apply_theme()
    ...
    ui.section("Raw EEG", "One trial from the held-out subject.", step="1")
    fig.update_layout(**ui.layout(height=320, title="..."))
"""

from __future__ import annotations

from typing import Optional

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

#: UI colours. ``accent`` is the only brand colour; the rest are neutrals.
PALETTE = {
    "accent": "#264653",
    "ink": "#1f2933",
    "muted": "#5b6770",
    "faint": "#9aa7ad",
    "rule": "#e3e6e8",
    "grid": "#eeeeee",
    "surface": "#fafafa",
}

#: Data-series colours, in the order to assign them. Chosen to stay
#: distinguishable for the common colour-vision deficiencies.
SERIES = ["#264653", "#2a9d8f", "#e9a23b", "#e76f51", "#6d597a", "#8d99ae"]

#: Colours with a fixed meaning. Use these only for that meaning.
SEMANTIC = {
    "reference": "#2a9d8f",   # control group, baseline, the true class
    "contrast": "#e63946",    # clinical group, the condition being compared
    "good": "#2a9d8f",
    "bad": "#c8553d",
    "neutral": "#aab4ba",
}

#: Sequential scale for heatmaps (light to accent).
SEQUENTIAL = [[0.0, "#f6f8f8"], [0.5, "#8fb3ad"], [1.0, "#264653"]]

_FONT = ('-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, '
         '"Helvetica Neue", Arial, sans-serif')

_CSS = f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
  [data-testid="stSidebar"] {{ background-color: {PALETTE['surface']}; }}
  h1, h2, h3 {{ font-weight: 500; letter-spacing: -0.01em; color: {PALETTE['ink']}; }}
  h2 {{ margin-top: 2.2rem; padding-top: 1.4rem; border-top: 1px solid {PALETTE['rule']}; }}
  [data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; font-weight: 500; }}
  [data-testid="stMetricLabel"] {{ color: {PALETTE['muted']}; }}
  [data-testid="stCaptionContainer"] {{ color: {PALETTE['muted']}; max-width: 78ch; }}
  .bn-step {{ color: {PALETTE['faint']}; font-variant-numeric: tabular-nums;
             margin-right: 0.55rem; font-weight: 400; }}
  .bn-state {{ border: 1px solid {PALETTE['rule']}; border-radius: 6px;
              padding: 0.6rem 0.8rem; margin-bottom: 0.5rem; }}
  .bn-state b {{ font-weight: 600; color: {PALETTE['ink']}; }}
  .bn-state span {{ display: block; color: {PALETTE['muted']}; font-size: 0.8rem;
                   font-variant-numeric: tabular-nums; }}
  .bn-foot {{ color: {PALETTE['muted']}; font-size: 0.8rem; max-width: 78ch; }}
  .bn-foot a {{ color: {PALETTE['accent']}; }}
</style>
"""


def apply_theme() -> None:
    """Inject the shared CSS and make the shared Plotly template the default."""
    import streamlit as st

    st.markdown(_CSS, unsafe_allow_html=True)
    register_plotly_template()


def register_plotly_template(name: str = "brainnn") -> str:
    """Register the chart template and set it as Plotly's default."""
    import plotly.graph_objects as go
    import plotly.io as pio

    axis = dict(
        gridcolor=PALETTE["grid"], linecolor=PALETTE["rule"], zerolinecolor=PALETTE["rule"],
        ticks="outside", tickcolor=PALETTE["rule"], title=dict(font=dict(size=12)),
    )
    pio.templates[name] = go.layout.Template(layout=dict(
        font=dict(family=_FONT, size=13, color=PALETTE["ink"]),
        title=dict(font=dict(size=14, color=PALETTE["ink"]), x=0, xanchor="left"),
        paper_bgcolor="white", plot_bgcolor="white",
        colorway=SERIES,
        xaxis=axis, yaxis=axis,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)),
        margin=dict(l=48, r=16, t=48, b=44),
        hoverlabel=dict(font=dict(family=_FONT, size=12)),
        colorscale=dict(sequential=SEQUENTIAL),
    ))
    pio.templates.default = name
    return name


def layout(**overrides) -> dict:
    """Layout kwargs for ``fig.update_layout``: the shared template plus overrides."""
    base = dict(template="brainnn")
    base.update(overrides)
    return base


def section(title: str, caption: Optional[str] = None, step: Optional[str] = None) -> None:
    """A section heading with an optional step number and one-line caption."""
    import streamlit as st

    if step:
        st.markdown(f'<h2><span class="bn-step">{step}</span>{title}</h2>',
                    unsafe_allow_html=True)
    else:
        st.header(title)
    if caption:
        st.caption(caption)


def state_card(title: str, *lines: str) -> None:
    """A small bordered block naming a condition and its parameter values."""
    import streamlit as st

    body = "".join(f"<span>{line}</span>" for line in lines)
    st.markdown(f'<div class="bn-state"><b>{title}</b>{body}</div>', unsafe_allow_html=True)


def footnote(html: str) -> None:
    """Small print at the bottom of a page: sources, data, links."""
    import streamlit as st

    st.markdown(f'<p class="bn-foot">{html}</p>', unsafe_allow_html=True)


def verdict(correct: bool) -> str:
    """Plain-text outcome label for chart titles."""
    return "correct" if correct else "wrong"
