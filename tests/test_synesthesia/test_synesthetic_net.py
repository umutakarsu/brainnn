"""Tests for SynestheticNet and lateral connections."""

import torch
import pytest

from brainnn.core.config import BrainConfig, ModalityType, ModalityConfig, SynesthesiaConfig
from brainnn.synesthesia.lateral import LateralConnection
from brainnn.synesthesia.cross_modal import CrossModalProjectionBank
from brainnn.synesthesia.network import SynestheticNet


BATCH = 2
LATENT = 64


def _make_config(num_layers=3, strength=0.5):
    modalities = {
        ModalityType.VISUAL: ModalityConfig(
            modality_type=ModalityType.VISUAL, input_channels=3,
            latent_dim=LATENT, num_layers=num_layers, hidden_dim=128,
        ),
        ModalityType.AUDITORY: ModalityConfig(
            modality_type=ModalityType.AUDITORY, input_channels=1,
            latent_dim=LATENT, num_layers=num_layers, hidden_dim=128,
        ),
        ModalityType.TACTILE: ModalityConfig(
            modality_type=ModalityType.TACTILE, input_channels=1,
            latent_dim=LATENT, num_layers=num_layers, hidden_dim=128,
        ),
    }
    return BrainConfig(
        modalities=modalities,
        latent_dim=LATENT,
        synesthesia=SynesthesiaConfig(
            connection_layers=[0, 1, 2][:num_layers],
            synesthesia_strength=strength,
        ),
    )


class TestLateralConnection:
    def test_output_shape(self):
        conn = LateralConnection(latent_dim=LATENT, synesthesia_strength=0.5)
        x = torch.randn(BATCH, LATENT)
        out = conn(x)
        assert out.shape == (BATCH, LATENT)

    def test_strength_zero_gives_zero(self):
        conn = LateralConnection(latent_dim=LATENT, synesthesia_strength=0.0, learnable_gating=False)
        x = torch.randn(BATCH, LATENT)
        out = conn(x)
        assert torch.allclose(out, torch.zeros_like(out))

    def test_gradient_flow(self):
        conn = LateralConnection(latent_dim=LATENT)
        x = torch.randn(BATCH, LATENT, requires_grad=True)
        out = conn(x)
        out.sum().backward()
        assert x.grad is not None


class TestCrossModalProjectionBank:
    def test_all_modalities_get_lateral(self):
        mods = [ModalityType.VISUAL, ModalityType.AUDITORY, ModalityType.TACTILE]
        bank = CrossModalProjectionBank(mods, LATENT, SynesthesiaConfig())
        features = {m: torch.randn(BATCH, LATENT) for m in mods}
        laterals = bank(features)
        assert set(laterals.keys()) == set(mods)
        for v in laterals.values():
            assert v.shape == (BATCH, LATENT)


class TestSynestheticNet:
    def test_forward_all_modalities(self):
        config = _make_config()
        net = SynestheticNet(config)
        inputs = {
            ModalityType.VISUAL: torch.randn(BATCH, 3, 32, 32),
            ModalityType.AUDITORY: torch.randn(BATCH, 1, 1024),
            ModalityType.TACTILE: torch.randn(BATCH, 1, 16, 16),
        }
        fused, per_mod = net(inputs)
        assert fused.shape == (BATCH, LATENT)
        assert len(per_mod) == 3

    def test_forward_subset_modalities(self):
        config = _make_config()
        net = SynestheticNet(config)
        inputs = {
            ModalityType.VISUAL: torch.randn(BATCH, 3, 32, 32),
            ModalityType.AUDITORY: torch.randn(BATCH, 1, 1024),
        }
        fused, per_mod = net(inputs)
        assert fused.shape == (BATCH, LATENT)
        assert len(per_mod) == 2

    def test_gradient_flows_through_laterals(self):
        config = _make_config()
        net = SynestheticNet(config)
        inputs = {
            ModalityType.VISUAL: torch.randn(BATCH, 3, 32, 32, requires_grad=True),
            ModalityType.AUDITORY: torch.randn(BATCH, 1, 1024, requires_grad=True),
            ModalityType.TACTILE: torch.randn(BATCH, 1, 16, 16, requires_grad=True),
        }
        fused, _ = net(inputs)
        fused.sum().backward()
        for v in inputs.values():
            assert v.grad is not None

    @staticmethod
    def _inputs(seed=0):
        g = torch.Generator().manual_seed(seed)
        return {
            ModalityType.VISUAL: torch.randn(BATCH, 3, 32, 32, generator=g),
            ModalityType.AUDITORY: torch.randn(BATCH, 1, 1024, generator=g),
            ModalityType.TACTILE: torch.randn(BATCH, 1, 16, 16, generator=g),
        }

    def _net(self, strength):
        torch.manual_seed(0)
        net = SynestheticNet(_make_config(strength=strength)).eval()
        net(self._inputs())  # materialise lazy layers
        return net

    def test_coupling_strength_changes_output(self):
        """Regression: laterals used to be computed and then discarded."""
        inputs = self._inputs()
        off, on = self._net(0.0), self._net(1.0)
        on.load_state_dict(off.state_dict())
        with torch.no_grad():
            fused_off, per_off = off(inputs)
            fused_on, per_on = on(inputs)
        assert not torch.allclose(fused_off, fused_on)
        for mod in per_off:
            assert not torch.allclose(per_off[mod], per_on[mod])

    def test_one_modality_reaches_another(self):
        """Changing only the auditory input must change the visual latent."""
        net = self._net(1.0)
        a, b = self._inputs(), self._inputs()
        b[ModalityType.AUDITORY] = b[ModalityType.AUDITORY] + 1.0
        with torch.no_grad():
            _, per_a = net(a)
            _, per_b = net(b)
        assert not torch.allclose(per_a[ModalityType.VISUAL], per_b[ModalityType.VISUAL])

    def test_zero_coupling_isolates_modalities(self):
        net = self._net(0.0)
        a, b = self._inputs(), self._inputs()
        b[ModalityType.AUDITORY] = b[ModalityType.AUDITORY] + 1.0
        with torch.no_grad():
            _, per_a = net(a)
            _, per_b = net(b)
        assert torch.allclose(per_a[ModalityType.VISUAL], per_b[ModalityType.VISUAL])
