"""Neuroplasticity Onboarding Controller — gradual intensity ramp for cortical adaptation.

The premise is that a new artificial sensory signal is introduced gradually.
That premise is a design assumption of this project, not a finding: no source
was found showing that a calendar ramp of stimulation strength helps.

This controller implements a gradual onboarding schedule, a logistic ramp:
    - Days 1-4:  10% intensity
    - Day 7:     about 50%
    - Day 10:    about 90%
    - Day 14:    100%

The schedule is adaptive: if the user's neural response quality drops
(measured via evoked potential consistency), the controller pauses or
reduces intensity until the cortex catches up.

Design constraint: intensity never rises by more than 15% of full scale in a
single step, in the schedule or in the controller.

Status of these numbers: the 14-day duration, the 10% floor, the logistic shape
and the 15% step limit are design placeholders, not values taken from the
literature. Published adaptation to sensory prostheses and substitution devices
runs over weeks to months, and stimulation amplitude is in practice set from
per-electrode perceptual thresholds rather than ramped on a calendar. Treat
the schedule as an illustration of a conservative ramp, not a clinical protocol.

Two separate things
-------------------
1. Stimulation amplitude. In the sandbox each electrode's amplitude is set from
   its own phosphene threshold. The ramp above only limits what fraction of the
   range between threshold and the safety ceiling is used on a given day. That
   use of the ramp is a design placeholder with no source.
2. The user's learning. How well a person can use a new sensory signal improves
   with training and saturates. ``LearningCurve`` below describes that, and is
   independent of stimulation amplitude.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class OnboardingSession:
    """Record of a single onboarding session."""
    day: int
    session_number: int
    target_intensity: float
    actual_intensity: float
    duration_minutes: float
    # Mean evoked response consistency [0, 1] — how reliably the cortex responds
    response_consistency: float
    # User-reported comfort [0, 10]
    comfort_score: float
    # Whether the session was completed or aborted
    completed: bool
    notes: str = ""


@dataclass
class OnboardingState:
    """Persistent state for the onboarding process."""
    current_day: int = 1
    current_intensity: float = 0.10
    total_days: int = 14
    sessions: list[OnboardingSession] = field(default_factory=list)
    paused: bool = False
    pause_reason: str = ""


class NeuroplasticityController:
    """Manages the gradual onboarding of new sensory modules.

    Usage:
        controller = NeuroplasticityController()

        # Get today's target intensity
        intensity = controller.get_target_intensity(day=3)

        # After a session, report results
        controller.report_session(day=3, session=1,
            response_consistency=0.72, comfort_score=7.5,
            duration_minutes=30, completed=True)

        # Controller adapts: if consistency drops, it slows down
        next_intensity = controller.get_target_intensity(day=4)
    """

    # Maximum allowed intensity jump per session (15% = 0.15)
    MAX_JUMP = 0.15
    # Minimum response consistency to proceed with ramp-up
    MIN_CONSISTENCY = 0.5
    # Minimum comfort score to proceed
    MIN_COMFORT = 4.0

    # Default schedule: day → target intensity (sigmoid curve)
    @staticmethod
    def default_schedule(total_days: int = 14) -> dict[int, float]:
        """Generate a sigmoid-based intensity schedule.

        Uses a logistic curve centered at day total_days/2 to model
        natural cortical adaptation rates.
        """
        schedule = {}
        for day in range(1, total_days + 1):
            # Logistic sigmoid: slow start, fast middle, plateau at end
            x = 10 * (day / total_days) - 5  # center at midpoint
            intensity = 1.0 / (1.0 + math.exp(-x))
            # Ensure day 1 starts at 10% minimum, day N ends at 100%
            intensity = max(0.10, min(1.0, intensity))
            schedule[day] = intensity
        schedule[total_days] = 1.0
        # Enforce the per-step limit on the schedule itself. Walking back from
        # the final day keeps the endpoint at 100% and starts the ramp earlier.
        for day in range(total_days - 1, 0, -1):
            schedule[day] = max(schedule[day], schedule[day + 1] - NeuroplasticityController.MAX_JUMP)
        return {day: round(v, 3) for day, v in schedule.items()}

    def __init__(
        self,
        total_days: int = 14,
        config_path: str | Path | None = None,
    ) -> None:
        self.state = OnboardingState(total_days=total_days)
        self.schedule = self.default_schedule(total_days)
        self._config_path = Path(config_path) if config_path else None

        if self._config_path and self._config_path.exists():
            self._load_state()

    def get_target_intensity(self, day: int | None = None) -> float:
        """Get the target intensity for a given day.

        If the controller is paused or response quality is low,
        returns the last safe intensity instead of the schedule target.
        """
        if day is None:
            day = self.state.current_day

        if self.state.paused:
            return self.state.current_intensity

        schedule_target = self.schedule.get(day, 1.0)

        # Safety: never jump more than MAX_JUMP from current
        max_allowed = self.state.current_intensity + self.MAX_JUMP
        safe_target = min(schedule_target, max_allowed)

        # Check if recent sessions show poor adaptation
        if self._should_slow_down():
            safe_target = min(safe_target, self.state.current_intensity)

        return round(safe_target, 3)

    def report_session(
        self,
        day: int,
        session: int,
        response_consistency: float,
        comfort_score: float,
        duration_minutes: float,
        completed: bool,
        notes: str = "",
    ) -> dict[str, any]:
        """Report results of an onboarding session.

        Returns a status dict with recommendations.
        """
        actual_intensity = self.state.current_intensity
        record = OnboardingSession(
            day=day, session_number=session,
            target_intensity=self.get_target_intensity(day),
            actual_intensity=actual_intensity,
            duration_minutes=duration_minutes,
            response_consistency=response_consistency,
            comfort_score=comfort_score,
            completed=completed,
            notes=notes,
        )
        self.state.sessions.append(record)

        # Decide next action
        recommendation = self._evaluate_session(record)

        # Update state
        if recommendation["action"] == "advance":
            self.state.current_day = day + 1
            self.state.current_intensity = self.get_target_intensity(day + 1)
        elif recommendation["action"] == "hold":
            pass  # keep same day and intensity
        elif recommendation["action"] == "pause":
            self.state.paused = True
            self.state.pause_reason = recommendation["reason"]
        elif recommendation["action"] == "reduce":
            self.state.current_intensity = max(
                0.10, self.state.current_intensity - 0.05
            )

        return recommendation

    def resume(self) -> None:
        """Resume onboarding after a pause."""
        self.state.paused = False
        self.state.pause_reason = ""

    def get_progress(self) -> dict:
        """Get onboarding progress summary."""
        return {
            "current_day": self.state.current_day,
            "total_days": self.state.total_days,
            "current_intensity": self.state.current_intensity,
            "target_intensity": self.get_target_intensity(),
            "progress_pct": round(self.state.current_day / self.state.total_days * 100, 1),
            "paused": self.state.paused,
            "pause_reason": self.state.pause_reason,
            "total_sessions": len(self.state.sessions),
            "schedule": self.schedule,
        }

    def _evaluate_session(self, session: OnboardingSession) -> dict:
        """Evaluate a session and decide next steps."""
        if not session.completed:
            return {
                "action": "hold",
                "reason": "Session was not completed. Retry same day.",
                "next_intensity": self.state.current_intensity,
            }

        if session.comfort_score < self.MIN_COMFORT:
            return {
                "action": "reduce",
                "reason": f"Comfort score ({session.comfort_score}) below threshold ({self.MIN_COMFORT}). "
                          f"Reducing intensity by 5%.",
                "next_intensity": max(0.10, self.state.current_intensity - 0.05),
            }

        if session.response_consistency < self.MIN_CONSISTENCY:
            return {
                "action": "pause",
                "reason": f"Response consistency ({session.response_consistency:.2f}) below "
                          f"threshold ({self.MIN_CONSISTENCY}). Cortex needs more time to adapt.",
                "next_intensity": self.state.current_intensity,
            }

        return {
            "action": "advance",
            "reason": "Session completed successfully. Advancing to next day.",
            "next_intensity": self.get_target_intensity(session.day + 1),
        }

    def _should_slow_down(self) -> bool:
        """Check if recent sessions indicate poor adaptation."""
        recent = self.state.sessions[-3:]
        if len(recent) < 2:
            return False
        avg_consistency = np.mean([s.response_consistency for s in recent])
        return avg_consistency < self.MIN_CONSISTENCY

    def _load_state(self) -> None:
        """Load state from config file."""
        with open(self._config_path) as f:
            config = json.load(f)
        np_cfg = config.get("neuroplasticity", {})
        self.state.current_day = np_cfg.get("current_day", 1)
        schedule = np_cfg.get("intensity_schedule", {})
        if schedule:
            self.schedule = {
                int(k.replace("day_", "")): v
                for k, v in schedule.items()
            }
        self.state.current_intensity = self.schedule.get(self.state.current_day, 0.10)


# ---------------------------------------------------------------------------
# Learning curve (separate from stimulation amplitude)
# ---------------------------------------------------------------------------

DAYS_PER_MONTH = 30.44

#: Mean CNC word scores (% correct) of adult cochlear-implant users against
#: months since activation. (months, score) pairs.
#:
#: Sladen et al. 2017, Laryngoscope 127(10):2368 (PMC6145808), unilateral
#: condition: "23.6% ... at the preoperative interval" (N = 21), "49.6% ... at
#: the 3-month", "57.1% ... at 6-month" (N = 18) and "65.1% ... at the 12-month
#: postactivation interval" (N = 14). Read through an extraction tool.
CI_WORD_SCORES_SLADEN_2017 = ((0.0, 23.6), (3.0, 49.6), (6.0, 57.1), (12.0, 65.1))

#: Chang et al. 2010, J Am Acad Audiol 21(1):35 (PMC2850211), simultaneous
#: bilateral implants: "8% to 49%" from pre-implant to 1 month, then "5%, 1% and
#: 6% improvements" to 3, 6 and 12 months; plateau "of about 63% correct in CNC
#: after 2 years". Read through an extraction tool. The 3-, 6- and 12-month
#: values here are the running sum of those increments.
CI_WORD_SCORES_CHANG_2010 = ((0.0, 8.0), (1.0, 49.0), (3.0, 54.0), (6.0, 55.0), (12.0, 61.0))


def saturating_curve(t, start: float, plateau: float, tau: float):
    """start + (plateau - start) * (1 - exp(-t / tau))."""
    return start + (plateau - start) * (1.0 - np.exp(-np.asarray(t, float) / tau))


def fit_saturating_curve(points) -> tuple[float, float, float]:
    """Least-squares fit of ``saturating_curve`` to (t, score) pairs.

    Returns:
        (start, plateau, tau), tau in the time unit of ``points``.
    """
    from scipy.optimize import curve_fit

    t, y = np.asarray(points, float).T
    popt, _ = curve_fit(
        saturating_curve, t, y, p0=[y[0], y[-1], 2.0],
        bounds=([0.0, 0.0, 0.01], [100.0, 100.0, 100.0]),
    )
    return tuple(float(v) for v in popt)


#: Time constants (months) from ``fit_saturating_curve`` on the two data sets
#: above: 3.35 for Sladen 2017 and 0.55 for Chang 2010. The six-fold spread is
#: the honest uncertainty; a single exponential also underfits Chang's slow
#: late gains (residual -4.2 points at 12 months).
LEARNING_TAU_MONTHS_SLADEN_2017 = 3.35
LEARNING_TAU_MONTHS_CHANG_2010 = 0.55


@dataclass(frozen=True)
class LearningCurve:
    """Saturating learning curve: fraction of the eventual gain reached by day t.

    fraction(t) = 1 - exp(-t / tau)

    The time constant comes from cochlear-implant speech scores, the sensory
    prosthesis with the best-documented learning trajectory. Carrying that time
    scale over to a visual cortical implant, or to any audio-to-phosphene
    mapping, is an assumption: no time course for such a device was found. Two
    data points on what training in this area looks like, neither of them a
    time course:

    * Fernandez et al. 2021 (one participant, 96-electrode array in visual
      cortex): "Two months of almost daily experimentation were required"
      before the participant could reliably tell evoked phosphenes from
      spontaneous ones.
    * Striem-Amit et al. 2012, PLoS ONE 7(3):e33136 (full text read): nine
      congenitally blind adults were tested on the vOICe visual-to-auditory
      device after training "for several months in a 2-hour weekly training
      session" ("the average training here was 73 hours"); only the end result
      is reported.

    Only the shape and time scale are modelled. The curve says nothing about
    what level of performance is finally reached.
    """

    tau_days: float = LEARNING_TAU_MONTHS_SLADEN_2017 * DAYS_PER_MONTH

    def fraction_of_plateau(self, days) -> np.ndarray:
        d = np.maximum(np.asarray(days, float), 0.0)
        return 1.0 - np.exp(-d / self.tau_days)

    def days_to_fraction(self, fraction: float) -> float:
        if not 0.0 <= fraction < 1.0:
            raise ValueError("fraction must be in [0, 1)")
        return -self.tau_days * math.log(1.0 - fraction)


#: The same curve with the faster of the two fitted time constants.
FAST_LEARNING_CURVE = LearningCurve(LEARNING_TAU_MONTHS_CHANG_2010 * DAYS_PER_MONTH)
