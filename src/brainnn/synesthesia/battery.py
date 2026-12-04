"""Scoring rules of the Synesthesia Battery (Eagleman et al. 2007, J Neurosci Methods).

Only the scoring lives here; it knows nothing about the model, so the same
functions score simulated and real colour choices.

Consistency test, as described in the paper: every grapheme is shown three
times in random order and the participant picks a colour each time. With RGB
normalised to 0-1, the variation for grapheme j is the summed absolute
difference over the three pairs of picks and the three channels,

    v_j = sum_{c in R,G,B} |x1 - x2| + |x2 - x3| + |x3 - x1|

and the score is the mean of v_j over graphemes. Below 1.0 is classed as
synesthetic; the paper puts controls "typically in the range of 2.0". Three
independent uniform-random picks give an expected score of exactly 3.0.
"""

from __future__ import annotations

import numpy as np

SYNESTHETE_CUTOFF = 1.0
UNIFORM_RANDOM_SCORE = 3.0


def grapheme_variation(picks: np.ndarray) -> np.ndarray:
    """Per-grapheme colour variation v_j.

    Args:
        picks: (..., n_graphemes, 3, 3) = repetitions x RGB, values in [0, 1]

    Returns:
        (..., n_graphemes) variation, 0 = identical picks, max 6.
    """
    picks = np.asarray(picks, dtype=float)
    if picks.shape[-2:] != (3, 3):
        raise ValueError("picks must end in (3 repetitions, 3 RGB channels)")
    a, b, c = picks[..., 0, :], picks[..., 1, :], picks[..., 2, :]
    return (np.abs(a - b) + np.abs(b - c) + np.abs(c - a)).sum(-1)


def consistency_score(picks: np.ndarray) -> np.ndarray:
    """Battery consistency score: mean v_j over graphemes (NaN graphemes skipped)."""
    return np.nanmean(grapheme_variation(picks), axis=-1)


def is_synesthete(score: np.ndarray | float, cutoff: float = SYNESTHETE_CUTOFF) -> np.ndarray:
    return np.asarray(score) < cutoff


def city_block(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """City-block RGB distance, the metric the Battery score is built from."""
    return np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).sum(-1)
