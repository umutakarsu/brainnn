"""Lateral connections between modality encoder layers — the core of synesthesia."""

from __future__ import annotations

import torch
import torch.nn as nn


class LateralConnection(nn.Module):
    """Learnable connection between two modality encoder layers.

    Models the cross-modal "bleed" that characterizes synesthesia.
    A gating mechanism controls how much information flows between modalities.

    Input:  source tensor (batch, latent_dim)
    Output: projected tensor (batch, latent_dim) to be injected into target modality
    """

    def __init__(
        self,
        latent_dim: int,
        synesthesia_strength: float = 0.5,
        learnable_gating: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.base_strength = synesthesia_strength

        # Linear projection from source to target feature space
        self.projection = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Learnable gate that controls connection strength
        if learnable_gating:
            self.gate = nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        """Project source modality features for injection into target modality."""
        projected = self.projection(source)

        if self.gate is not None:
            gate_values = self.gate(source)
            projected = projected * gate_values

        return projected * self.base_strength


class HebbianLateralConnection(nn.Module):
    """One-way lateral connection trained by a local Hebbian rule, not backprop.

    A single weight matrix ``W`` (target x source) with three separately
    controllable properties, one per mechanistic account of synesthesia:

    * ``mask``  - which synapses anatomically exist. Its initial ``density`` is
      the structural-hyperconnectivity knob (Ramachandran & Hubbard 2001), and
      :meth:`prune` removes synapses after development; the fraction that
      escapes removal is the pruning-failure knob.
    * ``gain``  - a scalar on the transmitted signal. Raising it on otherwise
      unchanged weak connections is the disinhibited-feedback knob
      (Grossenbacher & Lovelace 2001).
    * ``W``     - changed only by :meth:`hebbian_update` from paired pre/post
      activity.

    Output is ``gain * (W * mask) @ source``; there is no bias, so zero gain or an
    empty mask transmits exactly nothing.
    """

    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        density: float = 1.0,
        gain: float = 1.0,
        init_scale: float = 0.01,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be in [0, 1]")
        self.source_dim = source_dim
        self.target_dim = target_dim
        w = torch.randn(target_dim, source_dim, generator=generator) * init_scale
        m = (torch.rand(target_dim, source_dim, generator=generator) < density).float()
        # Not a gradient-trained parameter: only the Hebbian rule changes it.
        self.weight = nn.Parameter(w * m, requires_grad=False)
        self.register_buffer("mask", m)
        self.register_buffer("gain", torch.tensor(float(gain)))

    @property
    def density(self) -> float:
        """Fraction of possible synapses that currently exist."""
        return float(self.mask.mean())

    def effective_weight(self) -> torch.Tensor:
        return self.gain * self.weight * self.mask

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        return source @ self.effective_weight().T

    def set_gain(self, gain: float) -> None:
        self.gain.fill_(float(gain))

    @torch.no_grad()
    def hebbian_update(self, pre: torch.Tensor, post: torch.Tensor, lr: float) -> float:
        """Postsynaptically gated Hebbian (instar) step on existing synapses.

        ``dW[k, j] = lr * sum_b post[b, k] * (pre[b, j] - W[k, j])``

        The ``post * pre`` term is plain Hebbian co-activation; the ``-post * W``
        term is a decay gated by the same postsynaptic activity, which keeps
        weights bounded: each row moves toward the average presynaptic pattern
        seen while that target unit was active. Absent synapses (mask 0) never
        change. Returns the norm of the applied update.

        Args:
            pre:  (batch, source_dim) presynaptic activity
            post: (batch, target_dim) postsynaptic activity, non-negative
        """
        delta = lr * (post.T @ pre - post.sum(0).unsqueeze(1) * self.weight) * self.mask
        self.weight.add_(delta)
        return float(delta.norm())

    @torch.no_grad()
    def prune(self, failure_rate: float, generator: torch.Generator | None = None) -> int:
        """Developmental pruning: every synapse is slated for removal and escapes
        with probability ``failure_rate``. Returns the number of synapses removed.

        ``failure_rate=1`` leaves the connection intact; ``failure_rate=0``
        removes it entirely.
        """
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError("failure_rate must be in [0, 1]")
        before = int(self.mask.sum())
        survive = (torch.rand(self.mask.shape, generator=generator) < failure_rate).float()
        self.mask.mul_(survive)
        self.weight.mul_(self.mask)
        return before - int(self.mask.sum())
