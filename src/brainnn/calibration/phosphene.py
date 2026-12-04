"""Phosphene model for an intracortical array in primary visual cortex (V1).

A direct numpy implementation of the Dynaphos simulator:

    van der Grinten, de Ruyter van Steveninck, Lozano et al. 2024, "Towards
    biologically plausible phosphene simulation for the differentiable
    optimization of visual cortical prostheses", eLife 13:e85812 (PMC10883675).

The model description and parameter estimates in that paper's methods were
read in full (the results and discussion only in part), and the parameter values
below were compared with two implementations: the reference repository's
``config/params.yaml`` (github.com/neuralcodinglab/dynaphos) and
``pulse2percept.models.cortex.DynaphosModel`` (pulse2percept 0.11.0).
``tests/test_simulation/test_phosphene.py`` checks this module against
pulse2percept when it is installed. It is implemented here rather than imported
so that the sandbox and the Streamlit app do not need pulse2percept at runtime.

What the model says
-------------------
* Location: electrode position on a flattened V1 is mapped to the visual field
  with the wedge-dipole map of Polimeni et al. 2006 (eq. 1-3 of the paper).
* Size: current I activates cortex of diameter D = 2*sqrt(I/K) mm (eq. 6, after
  Tehovnik & Slocum 2007), which spans P = D/M degrees, M being the cortical
  magnification in mm/deg (eq. 4-5). Size therefore grows with current and with
  eccentricity. Phosphenes are drawn as Gaussian blobs.
* Brightness and threshold: the current above a rheobase, times the duty cycle
  Pw*f, drives a leaky integrator (eq. 7-9). A phosphene appears once the
  activation passes a per-electrode threshold, with brightness a sigmoid of the
  activation (eq. 10-11). A slow memory trace models habituation (eq. 12-13).

What the model does not say
---------------------------
* Colour. The percept is achromatic. Fernandez et al. 2021 report that "the
  subject usually reported that the evoked perceptions were colorless (white)";
  the Dynaphos paper notes the literature on phosphene colour is ambivalent and
  models white dots. Nothing here supports choosing a colour by stimulation.
* Multi-electrode interactions. Blobs are summed. A reviewer of the Dynaphos
  paper points out that multi-electrode percepts are not a linear sum, and
  Fernandez et al. found thresholds fall when several electrodes are driven
  together. Neither effect is modelled.
* Fine structure for very small current spread. Fine & Boynton 2024 (Sci Rep
  14, doi 10.1038/s41598-024-65337-1; results sections read) argue that when
  under ~0.25 mm radius of cortex is stimulated, phosphene size and shape are
  set by receptive fields rather than by the stimulated area. Their model is
  not implemented here.
* Other cortical areas. The map, magnification and fitted constants are for V1.
* Anatomy. The array is placed on a flat map; much of human V1 lies inside the
  calcarine sulcus where a surface-inserted array does not reach.

A note on two constants: the paper's text gives the brightness slope as
19.2e7 and the half-brightness activation as 1.06e-6, ten times the values in
both implementations (1.915e7 and 1.058e-7). The implementations are used here
because they are consistent with the paper's own threshold of 9.14e-8.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Retinotopy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V1Map:
    """Wedge-dipole visuotopic map of human V1 (Polimeni et al. 2006).

    Defaults are the values used by Dynaphos: "a = 0.75, k = 17.3, b = 120, and
    alpha = 0.95, based on a fit by Polimeni et al., 2006 on data of the human
    V1 from Horton, 1991". Polimeni et al. 2006 itself was not read.

    Cortical coordinates are millimetres on the flattened surface of one
    hemisphere with the foveal representation at the origin. Visual-field
    coordinates are eccentricity (deg) and polar angle (rad, 0 = horizontal
    meridian, within +/- pi/2 of it).
    """

    k: float = 17.3
    a: float = 0.75
    b: float = 120.0
    alpha: float = 0.95

    def to_cortex(self, ecc_deg, angle_rad) -> tuple[np.ndarray, np.ndarray]:
        """Visual field -> cortex (mm). Eq. 1, shifted so the fovea is at 0."""
        z = np.asarray(ecc_deg, float) * np.exp(1j * self.alpha * np.asarray(angle_rad, float))
        w = self.k * (np.log((z + self.a) / (z + self.b)) - np.log(self.a / self.b))
        return np.real(w), np.imag(w)

    def to_visual_field(self, x_mm, y_mm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cortex (mm) -> visual field. Eq. 2-3.

        Returns:
            (ecc_deg, angle_rad, valid). ``valid`` is False where the point
            falls outside the V1 map (polar angle beyond the vertical meridian
            or eccentricity above 90 deg).
        """
        w = np.asarray(x_mm, float) + 1j * np.asarray(y_mm, float)
        e = np.exp(w / self.k)
        z = self.a * (e - 1.0) / (1.0 - (self.a / self.b) * e)
        ecc = np.abs(z)
        angle = np.angle(z) / self.alpha
        valid = (np.abs(angle) <= np.pi / 2) & (ecc <= 90.0) & np.isfinite(ecc)
        return ecc, angle, valid

    def magnification(self, ecc_deg) -> np.ndarray:
        """Cortical magnification M in mm of cortex per degree. Eq. 4."""
        r = np.asarray(ecc_deg, float)
        return self.k * (self.b - self.a) / ((r + self.a) * (r + self.b))


# ---------------------------------------------------------------------------
# Size
# ---------------------------------------------------------------------------

#: Excitability constant K (uA/mm2): "K is set to 675 uA mm-2, following an
#: estimate by Tehovnik et al., 2006".
EXCITABILITY_UA_PER_MM2 = 675.0


def activated_cortex_diameter_mm(amplitude_uA, excitability: float = EXCITABILITY_UA_PER_MM2):
    """D = 2*sqrt(I/K). Eq. 6."""
    return 2.0 * np.sqrt(np.maximum(np.asarray(amplitude_uA, float), 0.0) / excitability)


def phosphene_diameter_deg(amplitude_uA, ecc_deg, v1: V1Map | None = None,
                           excitability: float = EXCITABILITY_UA_PER_MM2):
    """P = D/M: grows with current and with eccentricity. Eq. 5."""
    v1 = v1 or V1Map()
    return activated_cortex_diameter_mm(amplitude_uA, excitability) / v1.magnification(ecc_deg)


def phosphene_sigma_deg(amplitude_uA, ecc_deg, v1: V1Map | None = None,
                        excitability: float = EXCITABILITY_UA_PER_MM2):
    """Gaussian sigma of the rendered blob.

    The paper sets "two standard deviations ... equal to the phosphene size P";
    both implementations use sigma = P/4 (``radius_to_sigma: 0.5``), which is
    what is used here.
    """
    return phosphene_diameter_deg(amplitude_uA, ecc_deg, v1, excitability) / 4.0


# ---------------------------------------------------------------------------
# Threshold and brightness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DynaphosParams:
    """Constants of the activation cascade. Each was fitted by the Dynaphos
    authors unless noted; "Fernandez" is Fernandez et al. 2021.

    Attributes:
        rheobase_uA: I0, "23.9 uA based on a fit on data from Fernandez".
        tau_act_s: Activation decay, "0.111 s to reflect qualitative
            descriptions found in Schmidt et al., 1996 ... not obtained by
            fitting to experimental data".
        tau_trace_s: Memory-trace decay, "1.97 x 10^3 s", fit to Schmidt 1996.
        kappa_trace: Memory-trace input gain, "14.0", fit to Schmidt 1996.
        sig_slope: Brightness sigmoid slope (implementation value).
        a50: Activation at half-maximum brightness (implementation value).
        a_thr: Median detection threshold, "theta_50 = 9.14e-8", fit to Fernandez.
        a_thr_sd: Its spread across electrodes, "sigma = 6.72e-8", fit to Fernandez.
    """

    rheobase_uA: float = 23.9
    tau_act_s: float = 0.111111111
    tau_trace_s: float = 1967.65520573
    kappa_trace: float = 13.95528162
    sig_slope: float = 19152642.500946816
    a50: float = 1.057631326853325e-07
    a_thr: float = 9.141886000943878e-08
    a_thr_sd: float = 6.715877869833961e-08


@dataclass
class ActivationState:
    """Per-electrode state of the cascade."""

    activation: np.ndarray  # A, in ampere-seconds of effective current
    trace_uA: np.ndarray    # B, the habituation trace

    @classmethod
    def zeros(cls, n: int) -> "ActivationState":
        return cls(np.zeros(n), np.zeros(n))


def step_activation(
    state: ActivationState,
    amplitude_uA,
    pulse_width_us: float,
    frequency_hz: float,
    dt_ms: float,
    params: DynaphosParams | None = None,
    stim_fraction: float = 1.0,
) -> ActivationState:
    """Advance the cascade by one frame of ``dt_ms``. Eq. 7-9, 12-13.

    Args:
        amplitude_uA: (N,) pulse amplitude on each electrode during the frame.
        stim_fraction: The paper's d in (0, 1], the part of the frame during
            which stimulation is on.
    """
    p = params or DynaphosParams()
    amp = np.asarray(amplitude_uA, float)
    dt = dt_ms * 1e-3
    duty = pulse_width_us * 1e-6 * frequency_hz
    # Effective current after rheobase and habituation, times duty cycle (uA).
    i_eff = np.maximum(0.0, (amp - p.rheobase_uA - state.trace_uA) * duty)
    trace = state.trace_uA + (-state.trace_uA / p.tau_trace_s + i_eff * p.kappa_trace) * dt
    activation = state.activation + (
        -state.activation / p.tau_act_s + i_eff * 1e-6 * stim_fraction
    ) * dt
    return ActivationState(activation, trace)


def brightness(activation, a_thr, params: DynaphosParams | None = None) -> np.ndarray:
    """Phosphene brightness in [0, 1]: zero below threshold, sigmoid above. Eq. 10.

    The sigmoid does not start at zero: a phosphene that has just crossed the
    median threshold already has brightness 0.43. An electrode with no
    activation at all is dark whatever its threshold; without that condition an
    electrode whose sampled threshold is zero would glow with no stimulation.
    """
    p = params or DynaphosParams()
    a = np.asarray(activation, float)
    b = 1.0 / (1.0 + np.exp(-p.sig_slope * (a - p.a50)))
    return np.where((a >= np.asarray(a_thr, float)) & (a > 0), b, 0.0)


def simulate_train(
    amplitude_uA,
    pulse_width_us: float = 170.0,
    frequency_hz: float = 300.0,
    train_duration_ms: float = 166.0,
    dt_ms: float = 20.0,
    params: DynaphosParams | None = None,
    state: ActivationState | None = None,
) -> tuple[np.ndarray, ActivationState]:
    """Run one pulse train from rest (or from ``state``).

    Returns:
        (peak_activation, final_state), each per electrode.
    """
    amp = np.atleast_1d(np.asarray(amplitude_uA, float))
    state = state or ActivationState.zeros(amp.size)
    peak = state.activation.copy()
    remaining = train_duration_ms
    while remaining > 1e-9:
        frac = min(1.0, remaining / dt_ms)
        state = step_activation(state, amp, pulse_width_us, frequency_hz, dt_ms, params, frac)
        peak = np.maximum(peak, state.activation)
        remaining -= dt_ms
    return peak, state


def sample_activation_thresholds(
    n: int, rng: np.random.Generator, params: DynaphosParams | None = None,
) -> np.ndarray:
    """Per-electrode detection thresholds, A_thr ~ N(theta_50, sigma^2). Eq. 11.

    The published normal distribution puts about 9% of its mass below zero.
    Draws are floored at zero here, which makes those electrodes respond as
    soon as the current exceeds the rheobase; the reference code does not say
    how it treats them.
    """
    p = params or DynaphosParams()
    return np.maximum(rng.normal(p.a_thr, p.a_thr_sd, n), 0.0)


def threshold_amplitude_uA(
    a_thr,
    pulse_width_us: float = 170.0,
    frequency_hz: float = 300.0,
    train_duration_ms: float = 166.0,
    dt_ms: float = 20.0,
    params: DynaphosParams | None = None,
    max_amplitude_uA: float = 1000.0,
) -> np.ndarray:
    """Smallest amplitude whose train reaches each activation threshold.

    Found by bisection on the simulated train. Returns ``inf`` where even
    ``max_amplitude_uA`` does not reach threshold.
    """
    p = params or DynaphosParams()
    thr = np.atleast_1d(np.asarray(a_thr, float))
    lo = np.full(thr.shape, p.rheobase_uA)
    hi = np.full(thr.shape, float(max_amplitude_uA))

    def reaches(amp):
        peak, _ = simulate_train(amp, pulse_width_us, frequency_hz, train_duration_ms, dt_ms, p)
        return peak >= thr

    reachable = reaches(hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ok = reaches(mid)
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return np.where(reachable, hi, np.inf)


# ---------------------------------------------------------------------------
# Array placement and rendering
# ---------------------------------------------------------------------------

#: Utah array geometry: Fernandez et al. 2021 describe "a 10 x 10 grid pattern"
#: covering "3.6 x 3.6 mm", i.e. a 0.4 mm pitch (the spacing Dynaphos also uses).
UTAH_GRID_SHAPE = (10, 10)
UTAH_PITCH_MM = 0.4


@dataclass
class V1Array:
    """A rectangular electrode grid lying in V1 of one hemisphere.

    The defaults give the footprint of one Utah array (the real device wires 96
    of its 100 positions; all 100 are simulated here). Where the array sits is a
    free choice of the simulation: ``center_ecc_deg`` and ``center_angle_deg``
    say which part of the visual field the array centre represents. Fernandez
    et al. report phosphenes "close to the central visual field" in the left
    hemifield without giving an eccentricity in the text that was read, so the
    default of 5 deg is a placeholder, not a measurement.

    Larger grids are accepted but describe no existing device.
    """

    grid_shape: tuple[int, int] = UTAH_GRID_SHAPE
    pitch_mm: float = UTAH_PITCH_MM
    center_ecc_deg: float = 5.0
    center_angle_deg: float = 0.0
    hemifield: str = "left"
    v1: V1Map = field(default_factory=V1Map)

    def __post_init__(self) -> None:
        if self.hemifield not in ("left", "right"):
            raise ValueError("hemifield must be 'left' or 'right'")
        rows, cols = self.grid_shape
        cx, cy = self.v1.to_cortex(self.center_ecc_deg, np.deg2rad(self.center_angle_deg))
        r, c = np.divmod(np.arange(rows * cols), cols)
        #: Electrode positions on the flattened cortex (mm), row-major order.
        self.x_mm = cx + (c - (cols - 1) / 2) * self.pitch_mm
        self.y_mm = cy + (r - (rows - 1) / 2) * self.pitch_mm
        ecc, angle, valid = self.v1.to_visual_field(self.x_mm, self.y_mm)
        #: Phosphene eccentricity (deg) and whether the electrode is inside V1.
        self.ecc_deg = ecc
        self.in_v1 = valid
        sign = -1.0 if self.hemifield == "left" else 1.0
        #: Phosphene centre in the visual field (deg); x < 0 is the left hemifield.
        self.x_deg = sign * ecc * np.cos(angle)
        self.y_deg = ecc * np.sin(angle)
        #: Cortical magnification at each electrode (mm/deg).
        self.magnification = self.v1.magnification(ecc)

    @property
    def n_electrodes(self) -> int:
        return self.grid_shape[0] * self.grid_shape[1]

    def sigma_deg(self, amplitude_uA) -> np.ndarray:
        return phosphene_sigma_deg(amplitude_uA, self.ecc_deg, self.v1)

    def field_extent_deg(self, margin_deg: float = 1.0) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) enclosing the phosphene centres."""
        ok = self.in_v1
        return (float(self.x_deg[ok].min() - margin_deg), float(self.x_deg[ok].max() + margin_deg),
                float(self.y_deg[ok].min() - margin_deg), float(self.y_deg[ok].max() + margin_deg))


def render_percept(
    x_deg,
    y_deg,
    sigma_deg,
    brightness_values,
    extent_deg: tuple[float, float, float, float],
    resolution: int = 96,
) -> np.ndarray:
    """Sum of Gaussian blobs, clipped to [0, 1]. Achromatic.

    Returns:
        (resolution, resolution) image; row 0 is the top of the visual field.
    """
    x0, x1, y0, y1 = extent_deg
    xs = np.linspace(x0, x1, resolution)
    ys = np.linspace(y1, y0, resolution)
    img = np.zeros((resolution, resolution))
    for x, y, s, b in zip(np.atleast_1d(x_deg), np.atleast_1d(y_deg),
                          np.atleast_1d(sigma_deg), np.atleast_1d(brightness_values)):
        if b <= 0 or not np.isfinite(x) or not np.isfinite(y):
            continue
        s = max(float(s), 1e-6)
        gx = np.exp(-((xs - x) ** 2) / (2 * s * s))
        gy = np.exp(-((ys - y) ** 2) / (2 * s * s))
        img += b * np.outer(gy, gx)
    return np.clip(img, 0.0, 1.0)
