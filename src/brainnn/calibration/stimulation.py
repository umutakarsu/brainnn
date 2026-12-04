"""Biphasic pulse trains and stimulation safety limits.

Cortical stimulators deliver trains of charge-balanced biphasic current pulses
described by amplitude, phase duration, pulse frequency and train duration, not
Poisson "spike trains". This module holds that description and the safety
checks that depend on it.

Sources, and how each was read
------------------------------
Fernandez et al. 2021, J Clin Invest 131(23):e151331 (PMC8631600). 96-channel
Utah array in human visual cortex. Read through the PMC full text with an
extraction tool, not line by line. Quoted there: "a phase duration of
170 us/phase, an interphase interval of 60 us, and a frequency of 300 Hz", a
train duration of 166 ms, "Stimulation spanned 1 to 128 uA", and single-electrode
thresholds of "66.8 +/- 36.5 uA (range 7-128 uA)", i.e. "1.2 nC/phase up to
20.4 nC/phase". The paper gives no numeric safety limit and no electrode tip
area in the text that was read.

Cogan et al. 2016, J Neural Eng 13(2):021001 (PMC5386002). Read the same way.
Quoted there: the Shannon relation log(D) = k - log(Q) with "k, typically chosen
between 1.5 and 2.0" and k = 1.85 used for their figure 1; the data behind it
were "platinum disk electrodes having an area ranging from 0.01 cm2 to 0.5 cm2"
and "the Shannon equation strictly applies only to these parameters"; "the
Shannon equation for macroelectrodes does not apply directly to
microelectrodes"; a "macro- to-microelectrode boundary between 200 um and 300 um
diameter (3 x 10-4 cm2 and 7 x 10-4 cm2)"; "the recommended limit on the charge
density of a stimulation pulse is 30 uC cm-2" for macroelectrodes; and, for
penetrating microelectrodes (geometric area < 2000 um2), "a 4 nC/ph tissue
damage threshold", with the caution "it is important to avoid assigning too
much significance to the 4 nC/phase threshold".

Shannon 1992, IEEE Trans Biomed Eng 39(4):424 was NOT read; the equation and
its range of validity are taken from Cogan's account of it. The units used here
(D in uC/cm2 per phase, Q in uC per phase) are the conventional ones and were
not confirmed against either text.

What follows from those sources
-------------------------------
* Macro contacts: enforce the 30 uC/cm2 charge-density limit and a Shannon k.
* Micro contacts: the Shannon relation is not applied. The criterion is charge
  per phase. The two published numbers disagree in an informative way: Cogan's
  approximate damage threshold from animal work is 4 nC/phase, while Fernandez
  stimulated a human for six months at thresholds up to 20.4 nC/phase. Neither
  is a validated human safety limit. ``MICRO_LIMITS_FERNANDEZ_RANGE`` caps at
  the largest stimulus Fernandez delivered and reports anything above 4 nC/phase
  as an advisory; ``MICRO_LIMITS_COGAN_4NC`` makes 4 nC/phase the hard cap.

None of this is a substitute for a device safety analysis. Pulse frequency,
duty cycle and duration of use also matter (Cogan) and are not modelled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

# --- Fernandez et al. 2021 stimulation parameters (see module docstring) ----
FERNANDEZ_PHASE_US = 170.0
FERNANDEZ_INTERPHASE_US = 60.0
FERNANDEZ_FREQUENCY_HZ = 300.0
FERNANDEZ_TRAIN_MS = 166.0
FERNANDEZ_MAX_AMPLITUDE_UA = 128.0

# --- Cogan et al. 2016 -------------------------------------------------------
# Macro/micro boundary, quoted as a range of geometric surface areas (cm2).
MICRO_MAX_AREA_CM2 = 3e-4
MACRO_MIN_AREA_CM2 = 7e-4
# Area range of the platinum disks behind the Shannon relation (cm2).
SHANNON_VALID_AREA_CM2 = (0.01, 0.5)
SHANNON_K_FIGURE = 1.85
MACRO_CHARGE_DENSITY_LIMIT_UC_CM2 = 30.0
MICRO_DAMAGE_THRESHOLD_NC = 4.0


class UnsafeStimulationError(ValueError):
    """Raised when a pulse train exceeds a hard limit and clipping is off."""


@dataclass(frozen=True)
class BiphasicPulseTrain:
    """A train of symmetric, charge-balanced biphasic current pulses.

    Defaults are the parameters used by Fernandez et al. 2021.

    Attributes:
        amplitude_uA: Current of each phase (uA).
        pulse_width_us: Duration of ONE phase (us).
        frequency_hz: Pulse repetition rate (Hz).
        train_duration_ms: Length of the train (ms).
        interphase_us: Gap between the two phases (us).
    """

    amplitude_uA: float
    pulse_width_us: float = FERNANDEZ_PHASE_US
    frequency_hz: float = FERNANDEZ_FREQUENCY_HZ
    train_duration_ms: float = FERNANDEZ_TRAIN_MS
    interphase_us: float = FERNANDEZ_INTERPHASE_US

    def __post_init__(self) -> None:
        if self.amplitude_uA < 0:
            raise ValueError("amplitude_uA must be >= 0")
        if self.pulse_width_us <= 0 or self.frequency_hz <= 0 or self.train_duration_ms <= 0:
            raise ValueError("pulse_width_us, frequency_hz and train_duration_ms must be > 0")
        if self.interphase_us < 0:
            raise ValueError("interphase_us must be >= 0")
        if self.pulse_duration_us > self.period_us:
            raise ValueError(
                f"A {self.pulse_duration_us:.0f} us biphasic pulse does not fit in the "
                f"{self.period_us:.0f} us period of a {self.frequency_hz:g} Hz train."
            )

    @property
    def period_us(self) -> float:
        return 1e6 / self.frequency_hz

    @property
    def pulse_duration_us(self) -> float:
        """Both phases plus the interphase gap (us)."""
        return 2 * self.pulse_width_us + self.interphase_us

    @property
    def charge_per_phase_nC(self) -> float:
        # uA * us = pC
        return self.amplitude_uA * self.pulse_width_us * 1e-3

    @property
    def n_pulses(self) -> int:
        return max(1, int(round(self.train_duration_ms * 1e-3 * self.frequency_hz)))

    @property
    def duty_cycle(self) -> float:
        """Fraction of a period occupied by one phase, the Pw*f term of Dynaphos."""
        return self.pulse_width_us * 1e-6 * self.frequency_hz

    def pulse_onsets_ms(self) -> np.ndarray:
        """Onset time of each pulse; regular, not random."""
        return np.arange(self.n_pulses) * (1e3 / self.frequency_hz)

    def waveform(self, dt_us: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
        """Sampled current waveform, cathodic phase drawn first.

        Returns:
            (t_ms, current_uA). The time integral over each pulse is zero.
        """
        n = int(round(self.train_duration_ms * 1e3 / dt_us))
        current = np.zeros(n)
        pw = int(round(self.pulse_width_us / dt_us))
        gap = int(round(self.interphase_us / dt_us))
        for onset_ms in self.pulse_onsets_ms():
            i = int(round(onset_ms * 1e3 / dt_us))
            current[i : i + pw] = -self.amplitude_uA
            current[i + pw + gap : i + 2 * pw + gap] = self.amplitude_uA
        return np.arange(n) * dt_us * 1e-3, current

    def to_raster(self, dt_ms: float = 1.0) -> np.ndarray:
        """Binary pulse-onset raster, for callers written against spike arrays."""
        n = max(1, int(round(self.train_duration_ms / dt_ms)))
        raster = np.zeros(n, dtype=np.int8)
        if self.amplitude_uA > 0:
            idx = np.floor(self.pulse_onsets_ms() / dt_ms + 1e-9).astype(int)
            raster[idx[idx < n]] = 1
        return raster


@dataclass(frozen=True)
class ElectrodeSpec:
    """Electrode contact, as far as the safety check needs it.

    Attributes:
        name: Label.
        kind: "micro" or "macro".
        geometric_area_cm2: Geometric surface area. Required for macro contacts.
            May be None for micro contacts, in which case charge density is not
            reported; the micro criterion is charge per phase.
    """

    name: str
    kind: str
    geometric_area_cm2: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("micro", "macro"):
            raise ValueError("kind must be 'micro' or 'macro'")
        area = self.geometric_area_cm2
        if area is not None and area <= 0:
            raise ValueError("geometric_area_cm2 must be > 0")
        if self.kind == "macro" and area is None:
            raise ValueError("A macro contact needs geometric_area_cm2 for the density checks")
        if area is not None:
            if self.kind == "micro" and area >= MACRO_MIN_AREA_CM2:
                raise ValueError(f"{area:g} cm2 is a macroelectrode by the Cogan 2016 boundary")
            if self.kind == "macro" and area <= MICRO_MAX_AREA_CM2:
                raise ValueError(f"{area:g} cm2 is a microelectrode by the Cogan 2016 boundary")


# Utah-array shank tip as used by Fernandez et al. 2021. The tip area is not in
# the text that was read, so it is left unset rather than guessed.
UTAH_MICROELECTRODE = ElectrodeSpec("Utah array tip (Fernandez 2021)", "micro", None)

# A 2 mm diameter surface disk: the contact geometry pulse2percept 0.11 uses for
# its Orion implant (DiskElectrode radius 1000 um). Used here only to exercise
# the macro-contact checks; the phosphene model in this package is intracortical.
SURFACE_DISK_2MM = ElectrodeSpec("2 mm surface disk", "macro", math.pi * 0.1**2)


@dataclass(frozen=True)
class SafetyLimits:
    """Hard limits (clip or reject) and advisory levels (report only)."""

    # Micro contacts
    max_charge_per_phase_nC: float | None = None
    advisory_charge_per_phase_nC: float | None = None
    # Any contact
    max_amplitude_uA: float | None = None
    # Macro contacts
    max_charge_density_uC_cm2: float | None = None
    shannon_k: float | None = None


#: Cap at the largest stimulus Fernandez et al. 2021 delivered (128 uA at
#: 170 us/phase = 21.76 nC/phase). This is the range that study explored, not a
#: demonstrated safe limit. Above Cogan's 4 nC/phase is reported as an advisory.
MICRO_LIMITS_FERNANDEZ_RANGE = SafetyLimits(
    max_charge_per_phase_nC=FERNANDEZ_MAX_AMPLITUDE_UA * FERNANDEZ_PHASE_US * 1e-3,
    advisory_charge_per_phase_nC=MICRO_DAMAGE_THRESHOLD_NC,
    max_amplitude_uA=FERNANDEZ_MAX_AMPLITUDE_UA,
)

#: Hard cap at Cogan's approximate microelectrode damage threshold.
MICRO_LIMITS_COGAN_4NC = SafetyLimits(max_charge_per_phase_nC=MICRO_DAMAGE_THRESHOLD_NC)

#: Macro contacts: 30 uC/cm2 and the Shannon line at k = 1.85 (Cogan 2016).
MACRO_LIMITS = SafetyLimits(
    max_charge_density_uC_cm2=MACRO_CHARGE_DENSITY_LIMIT_UC_CM2,
    shannon_k=SHANNON_K_FIGURE,
)


def default_limits(electrode: ElectrodeSpec) -> SafetyLimits:
    return MICRO_LIMITS_FERNANDEZ_RANGE if electrode.kind == "micro" else MACRO_LIMITS


@dataclass
class SafetyReport:
    charge_per_phase_nC: float
    charge_density_uC_cm2: float | None
    #: log10(D) + log10(Q) with D in uC/cm2 and Q in uC. Macro contacts only.
    shannon_k: float | None
    violations: list[str] = field(default_factory=list)
    advisories: list[str] = field(default_factory=list)
    clipped: bool = False

    @property
    def is_safe(self) -> bool:
        return not self.violations


def charge_density_uC_cm2(charge_per_phase_nC: float, area_cm2: float) -> float:
    return charge_per_phase_nC * 1e-3 / area_cm2


def shannon_k(charge_per_phase_nC: float, area_cm2: float) -> float:
    """k = log10(D) + log10(Q); -inf for zero charge."""
    q_uC = charge_per_phase_nC * 1e-3
    if q_uC <= 0:
        return -math.inf
    return math.log10(q_uC / area_cm2) + math.log10(q_uC)


def max_safe_amplitude_uA(
    pulse_width_us: float,
    electrode: ElectrodeSpec,
    limits: SafetyLimits | None = None,
) -> float:
    """Largest amplitude that meets every hard limit at this phase duration."""
    limits = limits or default_limits(electrode)
    caps_nC = [math.inf]
    if electrode.kind == "micro":
        if limits.max_charge_per_phase_nC is not None:
            caps_nC.append(limits.max_charge_per_phase_nC)
    else:
        area = electrode.geometric_area_cm2
        if limits.max_charge_density_uC_cm2 is not None:
            caps_nC.append(limits.max_charge_density_uC_cm2 * area * 1e3)
        if limits.shannon_k is not None:
            # log10(Q/A) + log10(Q) = k  =>  Q = sqrt(A * 10^k)  (uC)
            caps_nC.append(math.sqrt(area * 10**limits.shannon_k) * 1e3)
    amplitude = min(caps_nC) / (pulse_width_us * 1e-3)
    if limits.max_amplitude_uA is not None:
        amplitude = min(amplitude, limits.max_amplitude_uA)
    return amplitude


def check_safety(
    pulse: BiphasicPulseTrain,
    electrode: ElectrodeSpec,
    limits: SafetyLimits | None = None,
) -> SafetyReport:
    """Evaluate one pulse train against the limits for its electrode size."""
    limits = limits or default_limits(electrode)
    q = pulse.charge_per_phase_nC
    area = electrode.geometric_area_cm2
    report = SafetyReport(
        charge_per_phase_nC=q,
        charge_density_uC_cm2=None if area is None else charge_density_uC_cm2(q, area),
        shannon_k=shannon_k(q, area) if electrode.kind == "macro" else None,
    )
    tol = 1e-9
    if limits.max_amplitude_uA is not None and pulse.amplitude_uA > limits.max_amplitude_uA + tol:
        report.violations.append(
            f"amplitude {pulse.amplitude_uA:.1f} uA > {limits.max_amplitude_uA:g} uA"
        )
    if electrode.kind == "micro":
        cap = limits.max_charge_per_phase_nC
        if cap is not None and q > cap + tol:
            report.violations.append(f"charge per phase {q:.2f} nC > {cap:g} nC")
        adv = limits.advisory_charge_per_phase_nC
        if adv is not None and q > adv + tol:
            report.advisories.append(
                f"charge per phase {q:.2f} nC is above the approximate {adv:g} nC/phase "
                "microelectrode damage threshold of Cogan et al. 2016"
            )
    else:
        cap = limits.max_charge_density_uC_cm2
        if cap is not None and report.charge_density_uC_cm2 > cap + tol:
            report.violations.append(
                f"charge density {report.charge_density_uC_cm2:.1f} uC/cm2 > {cap:g} uC/cm2"
            )
        if limits.shannon_k is not None and report.shannon_k > limits.shannon_k + tol:
            report.violations.append(
                f"Shannon k {report.shannon_k:.2f} > {limits.shannon_k:g}"
            )
        lo, hi = SHANNON_VALID_AREA_CM2
        if limits.shannon_k is not None and not lo <= area <= hi:
            report.advisories.append(
                f"area {area:g} cm2 is outside the {lo:g}-{hi:g} cm2 range of the data "
                "behind the Shannon relation"
            )
    return report


def enforce_safety(
    pulse: BiphasicPulseTrain,
    electrode: ElectrodeSpec,
    limits: SafetyLimits | None = None,
    mode: str = "clip",
) -> tuple[BiphasicPulseTrain, SafetyReport]:
    """Return a pulse train that meets the hard limits.

    Args:
        mode: "clip" lowers the amplitude to the largest safe value and keeps
            the timing; "reject" raises ``UnsafeStimulationError``.

    Returns:
        (pulse, report). ``report`` describes the returned pulse, with
        ``clipped`` set if the amplitude was reduced.
    """
    if mode not in ("clip", "reject"):
        raise ValueError("mode must be 'clip' or 'reject'")
    limits = limits or default_limits(electrode)
    report = check_safety(pulse, electrode, limits)
    if report.is_safe:
        return pulse, report
    if mode == "reject":
        raise UnsafeStimulationError("; ".join(report.violations))
    safe = replace(
        pulse, amplitude_uA=max_safe_amplitude_uA(pulse.pulse_width_us, electrode, limits)
    )
    report = check_safety(safe, electrode, limits)
    report.clipped = True
    return safe, report
