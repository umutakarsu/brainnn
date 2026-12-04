"""Loader for the Witthoft, Winawer & Eagleman (2015) grapheme-colour dataset.

Source: Zenodo record 14285 (DOI 10.5281/zenodo.14285), ``Synesthesia-v1.0.zip``
(11.2 MB, md5 817b3b05a1c700296775db805038f4e7), a snapshot of the GitHub repo
eagleman25/Synesthesia. The Zenodo record is open access with licence GPL-2.0;
the bundled README adds "For other uses please contact David M Eagleman". The
data are therefore downloaded at run time and never committed.

Files used (MATLAB v5 .mat, readable with scipy.io.loadmat):

``data/EaglemanColoredAlphabets.mat``
    ``u_rgb``  float64 (6588, 4, 26): subjects x [userid, R, G, B] x letters A-Z.
    RGB in 0-1 (a few values fall slightly outside from colour-space conversion;
    the authors clip them). NaN = no colour given for that letter (4.3% of
    cells; 4,269 subjects have all 26). One colour per letter per subject: the
    three repeated picks behind each subject's consistency score are NOT in the
    archive, so within-subject consistency cannot be recomputed from it.
    ``u_rlab``, ``u_rab``: the same colours in other colour spaces. ``labels``:
    the 26 letters. ``userid``.
``data/lRGBnathan.mat``
    ``labeledRGB`` uint8 (9, 9, 12): a hand-labelled R x G x B grid; each cell
    is a colour-category index 0-10 in the order of :data:`COLOR_NAMES`.
``data/AgeMatrix.mat``
    ``AgeMatrix`` int32 (59377, 4): birth-date bookkeeping (unused here).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ZENODO_URL = "https://zenodo.org/api/records/14285/files/Synesthesia-v1.0.zip/content"
ZENODO_MD5 = "817b3b05a1c700296775db805038f4e7"

LETTERS = [chr(ord("A") + i) for i in range(26)]

# Category order of the authors' hand-labelled RGB grid (s_MainAnalysisForPaper.m).
COLOR_NAMES = [
    "black", "white", "red", "green", "yellow", "blue",
    "brown", "purple", "pink", "orange", "grey", "none",
]
NO_COLOR = 11

# Display RGB the authors use for each category (``histcolors`` in their script).
CATEGORY_RGB = np.array([
    [0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1],
    [0.8, 0.4, 0.12], [0.8, 0, 0.8], [1, 0.1, 0.55], [1, 0.6, 0], [0.5, 0.5, 0.5],
])

# Fisher-Price magnet set as coded in the authors' fpMagnetColors.m:
# red, orange, yellow, green, blue, purple repeating over A-Z.
_MAGNET_CYCLE = ["red", "orange", "yellow", "green", "blue", "purple"]
MAGNET_LABELS = np.array([COLOR_NAMES.index(_MAGNET_CYCLE[i % 6]) for i in range(26)])
_MAGNET_CYCLE_RGB = np.array(
    [[1, 0, 0], [1, 0.5, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [0.5, 0, 1]], dtype=float
)
MAGNET_RGB = _MAGNET_CYCLE_RGB[np.arange(26) % 6]
MAGNET_MATCH_CRITERION = 10  # ">= 10 of 26 letters" defines a magnet synesthete


def default_data_dir() -> Path:
    """``$BRAINNN_SYNESTHESIA_DATA`` if set, else ``<repo>/data/synesthesia/witthoft2015``."""
    import os

    env = os.environ.get("BRAINNN_SYNESTHESIA_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "data" / "synesthesia" / "witthoft2015"


def find_mat_dir(root: Path | None = None) -> Path | None:
    """Locate the extracted ``data`` folder holding EaglemanColoredAlphabets.mat."""
    root = Path(root) if root is not None else default_data_dir()
    if not root.exists():
        return None
    hits = sorted(root.rglob("EaglemanColoredAlphabets.mat"))
    return hits[0].parent if hits else None


@dataclass
class WitthoftData:
    rgb: np.ndarray        # (n_subjects, 26, 3) in [0, 1], NaN where no colour
    labels: np.ndarray     # (n_subjects, 26) category index, NO_COLOR where missing
    label_grid: np.ndarray  # (9, 9, 12) the authors' hand-labelled RGB grid

    @property
    def n_subjects(self) -> int:
        return self.rgb.shape[0]


def label_rgb(rgb: np.ndarray, label_grid: np.ndarray | None = None) -> np.ndarray:
    """Map RGB in [0, 1] to colour-category indices.

    With ``label_grid`` this reproduces the authors' ``f_RGB2Colors.m`` (round
    ``rgb * [8, 8, 11]`` onto the 9x9x12 hand-labelled grid). Without it, falls
    back to the nearest of :data:`CATEGORY_RGB` - an approximation used only
    when the dataset is not available. NaN rows map to :data:`NO_COLOR`.
    """
    rgb = np.asarray(rgb, dtype=float)
    ok = np.isfinite(rgb).all(-1)
    safe = np.clip(np.nan_to_num(rgb), 0.0, 1.0)
    if label_grid is not None:
        # MATLAB round() is half-away-from-zero; values are non-negative here.
        idx = np.floor(safe * np.array([8, 8, 11]) + 0.5).astype(int)
        out = label_grid[idx[..., 0], idx[..., 1], idx[..., 2]].astype(int)
    else:
        d = np.abs(safe[..., None, :] - CATEGORY_RGB).sum(-1)
        out = d.argmin(-1)
    return np.where(ok, out, NO_COLOR)


def load_witthoft(root: Path | None = None) -> WitthoftData | None:
    """Load the dataset, or return ``None`` if it has not been downloaded."""
    mat_dir = find_mat_dir(root)
    if mat_dir is None:
        return None
    import scipy.io as sio

    d = sio.loadmat(mat_dir / "EaglemanColoredAlphabets.mat")
    grid = sio.loadmat(mat_dir / "lRGBnathan.mat")["labeledRGB"].astype(int)
    rgb = d["u_rgb"][:, 1:4, :].transpose(0, 2, 1)  # subjects x letters x RGB
    rgb = np.where(np.isfinite(rgb), np.clip(rgb, 0.0, 1.0), np.nan)
    return WitthoftData(rgb=rgb, labels=label_rgb(rgb, grid), label_grid=grid)


def magnet_matches(labels: np.ndarray) -> np.ndarray:
    """Number of letters (0-26) whose category equals the magnet set's, per subject."""
    return (np.asarray(labels) == MAGNET_LABELS).sum(-1)


def letter_color_frequencies(labels: np.ndarray, n_categories: int = 12) -> np.ndarray:
    """(26, n_categories) share of subjects giving each category to each letter."""
    labels = np.asarray(labels)
    return np.stack([
        np.bincount(labels[:, i], minlength=n_categories)[:n_categories] / labels.shape[0]
        for i in range(labels.shape[1])
    ])
