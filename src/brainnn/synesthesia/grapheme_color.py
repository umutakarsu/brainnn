"""Grapheme-colour synesthesia as a one-way lateral connection trained by a Hebbian rule.

Setup
-----
Inducer pathway   : a rendered letter glyph (1 x 20 x 20) goes through the
                    existing :class:`VisualEncoder`, trained once to recognise
                    letters ("learning to read"). Its latent, centred on the mean
                    letter, partially decorrelated across letters and
                    length-normalised, is the grapheme code ``g``.
Concurrent pathway: 256 colour units (a 4x4x4 RGB grid of preferred colours,
                    4 units per colour) with Gaussian tuning. A shown colour drives them bottom-up;
                    the reported colour is the preferred colour of the winning
                    units (a sharp softmax read-out).
Lateral           : one :class:`HebbianLateralConnection` grapheme -> colour.
                    There is no colour -> grapheme connection, so the coupling
                    is unidirectional by construction.

Each simulated person has their own random initial lateral weights, wiring mask
and exposure history; the letter encoder is shared.

Mechanisms (separately switchable through :class:`MechanismParams`)
-------------------------------------------------------------------
(a) Hebbian co-activation learning during "development", followed by pruning in
    which each cross-modal synapse escapes removal with probability
    ``pruning_failure_rate``.
(b) Disinhibited feedback: ``feedback_gain`` multiplies the adult lateral signal
    without changing any synapse.
(c) Structural hyperconnectivity: ``initial_density`` of the lateral wiring.

During development the colour units compete (softmax), so a unit that happens
to respond to a letter strengthens its synapses from that letter's code. With no
coloured-letter exposure the mapping that results is set by the random initial
weights; with paired exposure (``Exposure``) the shown colour drives the colour
units and the mapping is pulled toward it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn

from brainnn.core.config import ModalityConfig, ModalityType
from brainnn.modalities.visual import VisualEncoder
from brainnn.synesthesia.lateral import HebbianLateralConnection

N_LETTERS = 26
GLYPH_SIZE = 20


# --------------------------------------------------------------------------- #
# Inducer pathway: glyphs -> VisualEncoder -> grapheme code
# --------------------------------------------------------------------------- #

def render_glyphs(size: int = GLYPH_SIZE) -> torch.Tensor:
    """Render A-Z as (26, 1, size, size) float images in [0, 1] with PIL's built-in font."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=size - 4)
    except TypeError:  # very old Pillow: fixed-size bitmap font
        font = ImageFont.load_default()
    out = np.zeros((N_LETTERS, 1, size, size), dtype=np.float32)
    for i in range(N_LETTERS):
        img = Image.new("L", (size, size), 0)
        draw = ImageDraw.Draw(img)
        ch = chr(ord("A") + i)
        left, top, right, bottom = draw.textbbox((0, 0), ch, font=font)
        draw.text(((size - (right - left)) / 2 - left, (size - (bottom - top)) / 2 - top),
                  ch, fill=255, font=font)
        out[i, 0] = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(out)


def jitter_glyphs(glyphs: torch.Tensor, noise_std: float, generator: torch.Generator) -> torch.Tensor:
    """Random +-1 pixel shift plus Gaussian pixel noise - a noisy view of each glyph."""
    out = torch.empty_like(glyphs)
    shifts = torch.randint(-1, 2, (glyphs.shape[0], 2), generator=generator)
    for i in range(glyphs.shape[0]):
        out[i] = torch.roll(glyphs[i], (int(shifts[i, 0]), int(shifts[i, 1])), dims=(-2, -1))
    return out + noise_std * torch.randn(out.shape, generator=generator)


class GraphemeEncoder(nn.Module):
    """The existing VisualEncoder plus a letter-classification head."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.encoder = VisualEncoder(ModalityConfig(
            modality_type=ModalityType.VISUAL, input_channels=1,
            latent_dim=latent_dim, num_layers=3, hidden_dim=64,
        ))
        self.head = nn.Linear(latent_dim, N_LETTERS)
        self.register_buffer("center", torch.zeros(latent_dim))
        self.register_buffer("transform", torch.eye(latent_dim))

    def forward(self, glyphs: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.encoder(glyphs)))

    @torch.no_grad()
    def set_decorrelation(self, prototypes: torch.Tensor, alpha: float, ridge: float = 0.01) -> None:
        """Centre the code on the mean letter and partially decorrelate letters.

        ``prototypes`` is (26, latent_dim), the mean latent of each letter. The
        raw latents of different letters are strongly correlated (a few
        directions carry most of the variance). ``alpha`` rescales each principal
        direction of the letter prototypes by ``sigma ** -alpha``: 0 leaves the
        code as it is, 1 makes the letter prototypes (nearly) orthogonal, i.e. a
        pure identity code with no trace of shape similarity.
        """
        self.center.copy_(prototypes.mean(0))
        if alpha == 0:
            self.transform.copy_(torch.eye(len(self.center)))
            return
        _, sv, vt = torch.linalg.svd(prototypes - self.center, full_matrices=False)
        scale = (sv ** 2 + ridge * sv.max() ** 2) ** (-alpha / 2)
        scale = scale / scale.min()
        # rescale inside the prototype subspace, leave the orthogonal complement alone
        self.transform.copy_(
            torch.eye(len(self.center)) + vt.T @ torch.diag(scale - 1.0) @ vt
        )

    @torch.no_grad()
    def grapheme_code(self, glyphs: torch.Tensor) -> torch.Tensor:
        """Centred, unit-length grapheme code (batch, latent_dim)."""
        z = (torch.relu(self.encoder(glyphs)) - self.center) @ self.transform
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def train_grapheme_encoder(
    seed: int = 0,
    steps: int = 300,
    noise_std: float = 0.3,
    latent_dim: int = 256,
    decorrelation: float = 0.5,
) -> tuple[GraphemeEncoder, float]:
    """Train the encoder to name noisy letters. Returns (encoder in eval mode, accuracy).

    ``decorrelation`` is passed to :meth:`GraphemeEncoder.set_decorrelation`.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    glyphs = render_glyphs()
    enc = GraphemeEncoder(latent_dim)
    enc(glyphs)  # materialise lazy layers
    opt = torch.optim.Adam(enc.parameters(), lr=2e-3)
    target = torch.arange(N_LETTERS).repeat(4)
    for _ in range(steps):
        x = jitter_glyphs(glyphs.repeat(4, 1, 1, 1), noise_std, gen)
        loss = nn.functional.cross_entropy(enc(x), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    enc.eval()
    with torch.no_grad():
        x = jitter_glyphs(glyphs.repeat(20, 1, 1, 1), noise_std, gen)
        acc = float((enc(x).argmax(-1) == torch.arange(N_LETTERS).repeat(20)).float().mean())
        z = torch.relu(enc.encoder(x)).view(20, N_LETTERS, -1).mean(0)
        enc.set_decorrelation(z, decorrelation)
    return enc, acc


@torch.no_grad()
def grapheme_code_pool(
    enc: GraphemeEncoder, n_per_letter: int = 200, noise_std: float = 0.3, seed: int = 1
) -> torch.Tensor:
    """(26, n_per_letter, latent_dim) grapheme codes of independently jittered glyphs."""
    gen = torch.Generator().manual_seed(seed)
    glyphs = render_glyphs()
    x = jitter_glyphs(glyphs.repeat_interleave(n_per_letter, 0), noise_std, gen)
    return enc.grapheme_code(x).view(N_LETTERS, n_per_letter, -1)


# --------------------------------------------------------------------------- #
# Concurrent pathway: colour units
# --------------------------------------------------------------------------- #

class ColorLayer:
    """Colour units with preferred colours on a regular RGB grid.

    Each grid colour is coded by ``copies`` units with identical tuning, so
    several letters can each recruit their own unit for the same colour.
    """

    def __init__(self, levels: int = 4, copies: int = 4, tuning_width: float = 0.2) -> None:
        axis = torch.linspace(0.0, 1.0, levels)
        # (copies * levels**3, 3)
        self.preferred = torch.cartesian_prod(axis, axis, axis).repeat(copies, 1)
        self.n_units = self.preferred.shape[0]
        self.tuning_width = tuning_width

    def tuning(self, rgb: torch.Tensor) -> torch.Tensor:
        """Bottom-up response (batch, n_units) to shown colours (batch, 3); peak 1."""
        d2 = ((rgb[:, None, :] - self.preferred[None]) ** 2).sum(-1)
        return torch.exp(-d2 / (2 * self.tuning_width ** 2))

    def nearest_unit(self, rgb: torch.Tensor) -> torch.Tensor:
        return ((rgb[:, None, :] - self.preferred[None]) ** 2).sum(-1).argmin(-1)

    def decode(self, activity: torch.Tensor, sharpness: float) -> torch.Tensor:
        """Reported RGB: preferred colours weighted by a sharp softmax of activity."""
        return torch.softmax(sharpness * activity, dim=-1) @ self.preferred


# --------------------------------------------------------------------------- #
# Mechanisms and exposure
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MechanismParams:
    """One simulated person's developmental and adult parameters."""

    # (c) structural hyperconnectivity: fraction of grapheme->colour synapses present at birth
    initial_density: float = 0.25
    # (a) Hebbian learning during development, then pruning
    hebbian: bool = True
    hebbian_lr: float = 0.05
    pruning: bool = True
    pruning_failure_rate: float = 0.1
    # (b) disinhibited feedback: gain on the adult lateral signal
    feedback_gain: float = 1.0
    # shared, not mechanism-specific
    init_scale: float = 0.01
    dev_epochs: int = 150
    dev_competition: float = 100.0   # softmax sharpness among colour units while learning
    dev_noise: float = 0.01
    adult_noise: float = 0.015       # spontaneous colour-unit activity per trial
    report_sharpness: float = 200.0  # read-out sharpness when reporting a colour


# The control point and the three single-mechanism departures from it. Values
# are hand-set (not fitted); scripts/validate_synesthesia.py sweeps each knob.
REGIMES: dict[str, MechanismParams] = {
    "control": MechanismParams(),
    "pruning_failure": MechanismParams(pruning_failure_rate=0.9),
    "disinhibition": MechanismParams(feedback_gain=10.0),
    "hyperconnectivity": MechanismParams(initial_density=1.0),
}


def regime(name: str, **overrides) -> MechanismParams:
    return replace(REGIMES[name], **overrides)


@dataclass(frozen=True)
class Exposure:
    """Coloured-letter exposure during development (e.g. a magnet set).

    ``colors`` is (26, 3) RGB; a NaN row means that letter is never shown
    coloured. ``fraction`` is the share of encounters with a letter in which it
    appears in its colour; ``strength`` is the bottom-up drive of that colour.
    """

    colors: np.ndarray
    fraction: float = 0.2
    strength: float = 1.0


# --------------------------------------------------------------------------- #
# One simulated person
# --------------------------------------------------------------------------- #

class GraphemeColorModel:
    """A grapheme encoder's codes, a colour layer and one Hebbian lateral between them."""

    def __init__(
        self,
        code_pool: torch.Tensor,
        params: MechanismParams,
        seed: int = 0,
        color_layer: ColorLayer | None = None,
    ) -> None:
        self.codes = code_pool
        self.params = params
        self.colors = color_layer or ColorLayer()
        self.gen = torch.Generator().manual_seed(seed)
        self.lateral = HebbianLateralConnection(
            source_dim=code_pool.shape[-1],
            target_dim=self.colors.n_units,
            density=params.initial_density,
            gain=1.0,
            init_scale=params.init_scale,
            generator=self.gen,
        )
        self.developed = False

    # -- sampling ---------------------------------------------------------- #
    def _sample_codes(self, letters: torch.Tensor) -> torch.Tensor:
        idx = torch.randint(0, self.codes.shape[1], letters.shape, generator=self.gen)
        return self.codes[letters, idx]

    def _noise(self, n: int, std: float) -> torch.Tensor:
        return std * torch.randn(n, self.colors.n_units, generator=self.gen)

    # -- development ------------------------------------------------------- #
    @torch.no_grad()
    def develop(self, exposure: Exposure | None = None) -> None:
        """Hebbian learning over ``dev_epochs`` passes through the alphabet, then pruning."""
        p = self.params
        letters = torch.arange(N_LETTERS)
        if exposure is not None:
            shown = torch.as_tensor(exposure.colors, dtype=torch.float32)
            has_color = torch.isfinite(shown).all(-1)
            bottom_up = self.colors.tuning(torch.nan_to_num(shown)) * exposure.strength
        if p.hebbian:
            for _ in range(p.dev_epochs):
                g = self._sample_codes(letters)
                drive = self.lateral(g) + self._noise(N_LETTERS, p.dev_noise)
                if exposure is not None:
                    paired = has_color & (
                        torch.rand(N_LETTERS, generator=self.gen) < exposure.fraction
                    )
                    drive = drive + bottom_up * paired[:, None]
                post = torch.softmax(p.dev_competition * drive, dim=-1)
                self.lateral.hebbian_update(g, post, p.hebbian_lr)
        if p.pruning:
            self.lateral.prune(p.pruning_failure_rate, generator=self.gen)
        self.lateral.set_gain(p.feedback_gain)
        self.developed = True

    # -- adult behaviour ---------------------------------------------------- #
    @torch.no_grad()
    def concurrent_drive(self, letters: torch.Tensor, noisy: bool = True) -> torch.Tensor:
        """Lateral input to the colour units for achromatic letters (batch, n_units)."""
        if noisy:
            return self.lateral(self._sample_codes(letters)) + self._noise(
                len(letters), self.params.adult_noise
            )
        return self.lateral(self.codes[letters].mean(1))

    @torch.no_grad()
    def pick_colors(self, n_repeats: int = 3) -> np.ndarray:
        """Consistency-test picks: (26, n_repeats, 3) RGB, one noisy trial each."""
        letters = torch.arange(N_LETTERS).repeat_interleave(n_repeats)
        rgb = self.colors.decode(self.concurrent_drive(letters), self.params.report_sharpness)
        return rgb.view(N_LETTERS, n_repeats, 3).numpy()

    @torch.no_grad()
    def congruency_trials(
        self,
        palette: np.ndarray,
        n_per_letter: int = 4,
        min_distance: float = 1.0,
        stimulus_strength: float = 1.0,
    ) -> dict[str, np.ndarray]:
        """Coloured-letter trials, half in the palette colour and half in another.

        ``palette`` is (26, 3), the person's own colour per letter (as in the
        Battery, the mean of their consistency-test picks). An incongruent colour
        is another letter's palette colour at city-block distance
        ``>= min_distance`` from the letter's own.

        Returns per-trial arrays:
          ``congruent``     bool
          ``margin``        colour-naming evidence: activity of the unit coding the
                            shown colour minus the strongest unit coding a clearly
                            different colour (drives the Stroop read-out)
          ``report_dist``   city-block distance between the shown colour and the
                            concurrent the model reports for the letter on that
                            trial (drives the speeded match / no-match test)
        """
        pref = self.colors.preferred
        # Snap the palette to colour units so every shown colour drives its unit equally.
        pal = pref[self.colors.nearest_unit(torch.as_tensor(palette, dtype=torch.float32))]
        letters = torch.arange(N_LETTERS).repeat_interleave(2 * n_per_letter)
        congruent = torch.arange(len(letters)) % 2 == 0
        shown = pal[letters].clone()
        for i in torch.nonzero(~congruent).flatten().tolist():
            # Prefer another letter's palette colour (same colour set in both
            # conditions); fall back to any sufficiently different colour unit.
            own = pal[letters[i]]
            options = pal[(pal - own).abs().sum(-1) >= min_distance]
            if len(options) == 0:
                options = pref[(pref - own).abs().sum(-1) >= min_distance]
            shown[i] = options[torch.randint(0, len(options), (1,), generator=self.gen)]
        lateral = self.concurrent_drive(letters)
        activity = lateral + stimulus_strength * self.colors.tuning(shown)
        target = self.colors.nearest_unit(shown)
        rivals = (shown[:, None, :] - pref[None]).abs().sum(-1) >= min_distance
        rival_max = activity.masked_fill(~rivals, float("-inf")).max(-1).values
        margin = activity[torch.arange(len(letters)), target] - rival_max
        reported = self.colors.decode(lateral, self.params.report_sharpness)
        return {
            "congruent": congruent.numpy(),
            "margin": margin.numpy(),
            "report_dist": (reported - shown).abs().sum(-1).numpy(),
        }


# --------------------------------------------------------------------------- #
# Behavioural read-outs
# --------------------------------------------------------------------------- #

def diffusion_rt_accuracy(
    margin: np.ndarray, drift_per_margin: float = 2.0, bound: float = 1.0, t0: float = 0.3
) -> tuple[np.ndarray, np.ndarray]:
    """Mean RT (s) and accuracy of a unit-noise diffusion with drift ``k * margin``.

    Closed forms for a symmetric two-bound diffusion started midway:
    ``DT = (b / v) tanh(b v)`` and ``P(correct) = 1 / (1 + exp(-2 b v))``. The
    time scale (``drift_per_margin``, ``bound``, ``t0``) is arbitrary, so only the
    sign and relative size of RT differences mean anything.
    """
    v = drift_per_margin * np.asarray(margin, dtype=float)
    safe = np.where(np.abs(v) < 1e-6, 1e-6, v)
    dt = bound / safe * np.tanh(bound * safe)
    return t0 + dt, 1.0 / (1.0 + np.exp(-2.0 * bound * v))


def stroop_effect(trials: dict[str, np.ndarray]) -> dict[str, float]:
    """Colour-naming congruency effect: incongruent minus congruent mean RT."""
    rt, acc = diffusion_rt_accuracy(trials["margin"])
    c = trials["congruent"]
    return {
        "rt_congruent": float(rt[c].mean()),
        "rt_incongruent": float(rt[~c].mean()),
        "rt_effect": float(rt[~c].mean() - rt[c].mean()),
        "acc_congruent": float(acc[c].mean()),
        "acc_incongruent": float(acc[~c].mean()),
    }


def speeded_congruency_accuracy(trials: dict[str, np.ndarray], criterion: float = 0.5) -> float:
    """Battery-style match / no-match accuracy.

    The model answers "match" when the concurrent it reports on that trial is
    within ``criterion`` (city-block RGB) of the shown colour.
    """
    says_match = trials["report_dist"] < criterion
    return float((says_match == trials["congruent"]).mean())
