"""EEGNet with state conditioning trained jointly with the backbone.

The first FiLM ablation (``scripts/run_film_ablation.py``) fitted a FiLM head
on a frozen transformer's features. Here the conditioning sits inside EEGNet
and is trained end to end, so the backbone can learn features that are worth
modulating.

Three ways of using a per-trial state vector ``s``:

    mode="none"    plain EEGNet, ``s`` ignored
    mode="film"    feature maps after block 2 are scaled and shifted per filter:
                   ``h * (1 + gamma(s)) + beta(s)`` (Perez et al. 2018). The
                   generator's last layer is zero-initialised, so the model
                   starts as exactly the plain EEGNet.
    mode="concat"  ``s`` is appended to the flattened features before the
                   linear classifier (a non-multiplicative comparison)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from brainnn.decoder.eegnet import EEGNet

MODES = ("none", "film", "concat")


class FiLMEEGNet(nn.Module):
    """EEGNet backbone with optional FiLM or concatenation conditioning.

    Args:
        n_channels, n_classes, n_samples: as for :class:`EEGNet`.
        state_dim: size of the per-trial state vector.
        mode: one of ``"none"``, ``"film"``, ``"concat"``.
        film_hidden: hidden width of the FiLM generator MLP.
        **eegnet_kwargs: forwarded to :class:`EEGNet` (F1, D, F2, dropout,
            kernel_length).
    """

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        n_samples: int,
        state_dim: int = 2,
        mode: str = "film",
        film_hidden: int = 16,
        **eegnet_kwargs,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.state_dim = state_dim
        self.backbone = EEGNet(n_channels=n_channels, n_classes=n_classes,
                               n_samples=n_samples, **eegnet_kwargs)
        self.n_filters = self.backbone.sep_pointwise.out_channels
        feat_dim = self.backbone.fc.in_features

        if mode == "film":
            self.film = nn.Sequential(
                nn.Linear(state_dim, film_hidden),
                nn.ELU(),
                nn.Linear(film_hidden, 2 * self.n_filters),
            )
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        elif mode == "concat":
            # Replace the classifier with one that also sees the state. The
            # state weights start at zero so the initial function matches the
            # plain EEGNet with the same seed.
            old = self.backbone.fc
            self.backbone.fc = nn.Linear(feat_dim + state_dim, n_classes)
            with torch.no_grad():
                self.backbone.fc.weight[:, :feat_dim] = old.weight
                self.backbone.fc.weight[:, feat_dim:] = 0.0
                self.backbone.fc.bias.copy_(old.bias)

    def film_params(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(gamma, beta), each (batch, n_filters). Only for ``mode="film"``."""
        gamma, beta = self.film(state).chunk(2, dim=-1)
        return gamma, beta

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (batch, n_channels, n_samples) EEG.
            state: (batch, state_dim). Required unless ``mode="none"``.
        Returns:
            (batch, n_classes) logits.
        """
        b = self.backbone
        if self.mode != "none":
            if state is None:
                raise ValueError(f"mode={self.mode!r} needs a state tensor")
            if state.shape != (x.shape[0], self.state_dim):
                raise ValueError(f"state must be {(x.shape[0], self.state_dim)}, got {tuple(state.shape)}")
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = b.bn1(b.temporal_conv(x))
        x = F.elu(b.bn2(b.depthwise_conv(x)))
        x = b.drop1(b.pool1(x))
        x = b.sep_depthwise(x)
        x = F.elu(b.bn3(b.sep_pointwise(x)))          # (B, F2, 1, T')
        if self.mode == "film":
            gamma, beta = self.film_params(state)
            x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        x = b.drop2(b.pool2(x)).flatten(1)
        if self.mode == "concat":
            x = torch.cat([x, state], dim=1)
        return b.fc(x)
