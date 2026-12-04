"""Tests for directional coupling, the Hebbian lateral rule and Battery scoring."""

import numpy as np
import pytest
import torch

from brainnn.core.config import BrainConfig, ModalityConfig, ModalityType, SynesthesiaConfig
from brainnn.synesthesia import grapheme_color as G
from brainnn.synesthesia import witthoft as W
from brainnn.synesthesia.battery import (
    UNIFORM_RANDOM_SCORE,
    consistency_score,
    grapheme_variation,
    is_synesthete,
)
from brainnn.synesthesia.cross_modal import CrossModalProjectionBank
from brainnn.synesthesia.lateral import HebbianLateralConnection
from brainnn.synesthesia.network import SynestheticNet

V, A, T = ModalityType.VISUAL, ModalityType.AUDITORY, ModalityType.TACTILE
BATCH, LATENT = 2, 32


def _config(direction_strengths=None, strength=1.0):
    mods = {
        V: ModalityConfig(V, input_channels=3, latent_dim=LATENT, num_layers=3, hidden_dim=64),
        A: ModalityConfig(A, input_channels=1, latent_dim=LATENT, num_layers=3, hidden_dim=64),
        T: ModalityConfig(T, input_channels=1, latent_dim=LATENT, num_layers=3, hidden_dim=64),
    }
    return BrainConfig(
        modalities=mods,
        latent_dim=LATENT,
        synesthesia=SynesthesiaConfig(
            synesthesia_strength=strength, direction_strengths=direction_strengths
        ),
    )


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        V: torch.randn(BATCH, 3, 32, 32, generator=g),
        A: torch.randn(BATCH, 1, 1024, generator=g),
        T: torch.randn(BATCH, 1, 16, 16, generator=g),
    }


def _net(direction_strengths, strength=1.0):
    torch.manual_seed(0)
    net = SynestheticNet(_config(direction_strengths, strength)).eval()
    net(_inputs())  # materialise lazy layers
    return net


def _perturbed(mod):
    b = _inputs()
    b[mod] = b[mod] + 1.0
    return b


class TestDirectionalCoupling:
    def test_default_is_all_pairs_both_ways(self):
        cfg = SynesthesiaConfig()
        assert cfg.direction_strengths is None
        assert cfg.direction_strength(A, V) == cfg.synesthesia_strength
        bank = CrossModalProjectionBank([V, A, T], LATENT, cfg)
        assert len(bank.connections) == 6

    def test_only_listed_directions_exist(self):
        cfg = SynesthesiaConfig(direction_strengths={(A, V): 1.0, (T, V): 0.0})
        bank = CrossModalProjectionBank([V, A, T], LATENT, cfg)
        assert bank.has_connection(A, V)
        assert not bank.has_connection(V, A)
        assert not bank.has_connection(T, V)  # zero strength = no connection
        assert cfg.direction_strength(V, A) == 0.0

    def test_per_direction_strength_scales_the_signal(self):
        cfg = SynesthesiaConfig(
            synesthesia_strength=0.5, direction_strengths={(A, V): 2.0, (V, A): 0.5}
        )
        bank = CrossModalProjectionBank([V, A], LATENT, cfg)
        assert bank.connections["auditory_to_visual"].base_strength == pytest.approx(1.0)
        assert bank.connections["visual_to_auditory"].base_strength == pytest.approx(0.25)

    def test_one_way_coupling_in_the_network(self):
        """Sound -> vision only: sound changes vision, vision does not change sound."""
        net = _net({(A, V): 1.0})
        with torch.no_grad():
            _, base = net(_inputs())
            _, sound_changed = net(_perturbed(A))
            _, sight_changed = net(_perturbed(V))
        assert not torch.allclose(base[V], sound_changed[V])
        assert torch.allclose(base[A], sight_changed[A])
        assert torch.allclose(base[T], sound_changed[T])

    def test_zero_coupling_still_isolates_modalities(self):
        for net in (_net(None, strength=0.0), _net({}), _net({(A, V): 0.0})):
            with torch.no_grad():
                _, base = net(_inputs())
                _, changed = net(_perturbed(A))
            assert torch.allclose(base[V], changed[V])
            assert torch.allclose(base[T], changed[T])


class TestHebbianLateralConnection:
    def _conn(self, **kw):
        return HebbianLateralConnection(8, 5, generator=torch.Generator().manual_seed(0), **kw)

    def test_zero_gain_or_empty_mask_transmits_nothing(self):
        x = torch.randn(3, 8)
        assert torch.equal(self._conn(gain=0.0)(x), torch.zeros(3, 5))
        assert torch.equal(self._conn(density=0.0)(x), torch.zeros(3, 5))

    def test_hebbian_update_strengthens_the_coactive_pair(self):
        conn = self._conn(init_scale=0.0)
        pre = torch.zeros(1, 8)
        pre[0, 2] = 1.0
        post = torch.zeros(1, 5)
        post[0, 3] = 1.0
        before = conn(pre)[0, 3].item()
        for _ in range(20):
            conn.hebbian_update(pre, post, lr=0.1)
        assert conn(pre)[0, 3].item() > before + 0.5
        # only the co-active synapse grew, and it stays bounded by the pre activity
        w = conn.weight.clone()
        assert 0.5 < w[3, 2].item() <= 1.0
        w[3, 2] = 0.0
        assert torch.equal(w, torch.zeros_like(w))

    def test_hebbian_update_never_touches_absent_synapses(self):
        conn = self._conn(density=0.5)
        absent = conn.mask == 0
        conn.hebbian_update(torch.randn(4, 8), torch.rand(4, 5), lr=0.5)
        assert torch.equal(conn.weight[absent], torch.zeros(int(absent.sum())))

    def test_pruning_failure_rate(self):
        gen = torch.Generator().manual_seed(1)
        intact = self._conn()
        assert intact.prune(1.0, generator=gen) == 0 and intact.density == 1.0
        gone = self._conn()
        assert gone.prune(0.0, generator=gen) == 40 and gone.density == 0.0
        big = HebbianLateralConnection(100, 100, generator=gen)
        big.prune(0.25, generator=gen)
        assert 0.2 < big.density < 0.3
        assert torch.equal(big.weight[big.mask == 0], torch.zeros(int((big.mask == 0).sum())))

    def test_gain_scales_output_without_changing_weights(self):
        conn = self._conn(init_scale=1.0)
        x = torch.randn(2, 8)
        w, y = conn.weight.clone(), conn(x)
        conn.set_gain(4.0)
        assert torch.allclose(conn(x), 4.0 * y)
        assert torch.equal(conn.weight, w)


class TestBatteryScoring:
    def test_hand_built_example(self):
        # grapheme 1: identical picks -> 0
        # grapheme 2: red channel 0, 0.5, 1 -> |0-.5| + |.5-1| + |1-0| = 2
        # grapheme 3: black, black, white -> each channel 0 + 1 + 1 = 2, x3 channels = 6
        picks = np.array([
            [[0.2, 0.4, 0.6]] * 3,
            [[0.0, 0.3, 0.3], [0.5, 0.3, 0.3], [1.0, 0.3, 0.3]],
            [[0, 0, 0], [0, 0, 0], [1, 1, 1]],
        ])
        np.testing.assert_allclose(grapheme_variation(picks), [0.0, 2.0, 6.0])
        assert consistency_score(picks) == pytest.approx(8.0 / 3.0)
        assert not is_synesthete(consistency_score(picks))
        assert is_synesthete(consistency_score(picks[:1]))

    def test_uniform_random_picks_score_three(self):
        picks = np.random.default_rng(0).random((2000, 26, 3, 3))
        assert consistency_score(picks).mean() == pytest.approx(UNIFORM_RANDOM_SCORE, abs=0.02)

    def test_graphemes_without_a_colour_are_skipped(self):
        picks = np.full((2, 3, 3), np.nan)
        picks[0] = 0.5
        assert consistency_score(picks) == 0.0


class TestWitthoftHelpers:
    def test_magnet_set_is_six_colours_repeating(self):
        names = [W.COLOR_NAMES[i] for i in W.MAGNET_LABELS]
        assert names[:7] == ["red", "orange", "yellow", "green", "blue", "purple", "red"]
        assert W.magnet_matches(W.MAGNET_LABELS[None])[0] == 26

    def test_fallback_labelling(self):
        rgb = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.nan, 0.0, 0.0]])
        labels = W.label_rgb(rgb)
        assert [W.COLOR_NAMES[i] for i in labels] == ["red", "blue", "none"]


def _toy_codes(n_samples=20, dim=40, noise=0.05, seed=0):
    """Stand-in for the encoder: 26 random unit codes plus a little per-sample noise."""
    g = torch.Generator().manual_seed(seed)
    proto = torch.randn(G.N_LETTERS, 1, dim, generator=g)
    x = proto + noise * torch.randn(G.N_LETTERS, n_samples, dim, generator=g)
    x = x - x.mean((0, 1))
    return x / x.norm(dim=-1, keepdim=True)


class TestGraphemeColorModel:
    def test_glyphs_are_distinct(self):
        glyphs = G.render_glyphs()
        assert glyphs.shape == (26, 1, G.GLYPH_SIZE, G.GLYPH_SIZE)
        assert len({tuple(g.flatten().tolist()) for g in glyphs}) == 26

    def test_learning_from_near_zero_cross_talk_gives_a_consistent_mapping(self):
        params = G.MechanismParams(initial_density=1.0, pruning=False)
        trained = G.GraphemeColorModel(_toy_codes(), params, seed=0)
        start = float(trained.lateral.weight.norm(dim=1).max())
        trained.develop()
        # the colour units that won a letter have grown strong synapses from its code
        assert float(trained.lateral.weight.norm(dim=1).max()) > 5 * start
        untrained = G.GraphemeColorModel(
            _toy_codes(), G.MechanismParams(initial_density=1.0, pruning=False, hebbian=False),
            seed=0,
        )
        untrained.develop()
        assert consistency_score(trained.pick_colors()) < 1.0
        assert consistency_score(untrained.pick_colors()) > 1.0

    def test_complete_pruning_removes_the_concurrent(self):
        m = G.GraphemeColorModel(
            _toy_codes(), G.MechanismParams(initial_density=1.0, pruning_failure_rate=0.0), seed=0
        )
        m.develop()
        drive = m.concurrent_drive(torch.arange(26), noisy=False)
        assert torch.equal(drive, torch.zeros_like(drive))

    def test_paired_exposure_pulls_the_mapping_toward_the_shown_colour(self):
        colors = G.ColorLayer()
        shown = np.full((26, 3), np.nan)
        shown[0] = [1.0, 0.0, 0.0]  # A is always shown red
        params = G.MechanismParams(initial_density=1.0, pruning=False)
        m = G.GraphemeColorModel(_toy_codes(), params, seed=3, color_layer=colors)
        m.develop(G.Exposure(shown, fraction=1.0))
        winner = m.concurrent_drive(torch.tensor([0]), noisy=False).argmax(-1)
        assert colors.preferred[winner][0].tolist() == [1.0, 0.0, 0.0]

    def test_congruency_effect_needs_the_lateral_connection(self):
        on = G.GraphemeColorModel(
            _toy_codes(), G.MechanismParams(initial_density=1.0, pruning=False), seed=1
        )
        on.develop()
        effect_on = G.stroop_effect(on.congruency_trials(on.pick_colors().mean(1)))
        assert effect_on["rt_effect"] > 0  # incongruent slower than congruent

        off = G.GraphemeColorModel(
            _toy_codes(), G.MechanismParams(initial_density=1.0, pruning_failure_rate=0.0), seed=1
        )
        off.develop()
        trials = off.congruency_trials(off.pick_colors().mean(1))
        # no lateral signal: evidence for the shown colour is the same in both conditions
        m, c = trials["margin"], trials["congruent"]
        assert abs(m[c].mean() - m[~c].mean()) < 0.02

    def test_diffusion_readout_is_faster_and_more_accurate_with_more_evidence(self):
        rt, acc = G.diffusion_rt_accuracy(np.array([0.2, 1.0]))
        assert rt[1] < rt[0] and acc[1] > acc[0] > 0.5
