"""Tests for the neuromodulator-conditioned decoder."""

import numpy as np
import torch

from brainnn.bci.models import EEGTransformer, EEGTransformerConfig
from brainnn.bci.neuromod_decoder import (
    NeuromodConditionedDecoder,
    fit_film_head,
    neuromod_features,
)


def _decoder():
    torch.manual_seed(0)
    return NeuromodConditionedDecoder(EEGTransformer(EEGTransformerConfig(n_subjects=2))).eval()


def _epochs(n=40, alpha_amp=None, seed=0):
    """Unit-variance noise epochs with an optional 10 Hz component."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 22, 751)).astype(np.float32)
    if alpha_amp is not None:
        t = np.arange(751) / 250.0
        x += (alpha_amp[:, None, None] * np.sin(2 * np.pi * 10 * t)).astype(np.float32)
    return x


def test_ne_proxy_tracks_alpha_and_is_not_pinned():
    """Regression: NE used to sit at the clip floor for every real trial."""
    amp = np.linspace(0.0, 3.0, 40)
    nm = neuromod_features(_epochs(alpha_amp=amp))
    ne = nm[:, 1].numpy()
    assert ne.std() > 0.05
    assert np.corrcoef(amp, ne)[0, 1] < -0.9  # more alpha -> lower arousal proxy


def test_untrained_film_is_identity():
    dec = _decoder()
    x = torch.from_numpy(_epochs(4))
    with torch.no_grad():
        a = dec(x, neuromod=torch.full((4, 5), 0.9))
        b = dec(x, neuromod=torch.full((4, 5), 0.1))
    assert torch.equal(a, b)


def test_fit_film_head_makes_state_matter():
    """When the label is carried only by the state, a fitted FiLM head must use it."""
    dec = _decoder()
    g = torch.Generator().manual_seed(0)
    feat = torch.randn(400, 128, generator=g)
    y = torch.randint(0, 4, (400,), generator=g)
    nm = torch.full((400, 5), 0.5)
    nm[:, 0] = 0.2 + 0.2 * y  # ACh encodes the class
    fit_film_head(dec, feat, nm, y, n_epochs=60)
    with torch.no_grad():
        true_acc = (dec.condition(feat, nm)[0].argmax(-1) == y).float().mean().item()
        shuf = nm[torch.randperm(400, generator=g)]
        shuf_acc = (dec.condition(feat, shuf)[0].argmax(-1) == y).float().mean().item()
    assert true_acc > 0.9
    assert shuf_acc < 0.5
