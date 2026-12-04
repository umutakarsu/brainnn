"""Demo: grapheme-colour synesthesia from a Hebbian lateral connection.

Part 1 builds two simulated people who differ in a single developmental
parameter (how many letter->colour synapses escape pruning), lets both learn
from the same kind of experience, and gives them the Synesthesia Battery's
consistency test. Nothing here is fitted to data; see
scripts/validate_synesthesia.py for the comparison with real synesthetes.

Part 2 shows one-way coupling in the multi-modal SynestheticNet. Those weights
are random and untrained - it only demonstrates the wiring.
"""

import torch

from brainnn.core.config import BrainConfig, ModalityType
from brainnn.synesthesia import grapheme_color as G
from brainnn.synesthesia.battery import SYNESTHETE_CUTOFF, consistency_score
from brainnn.synesthesia.network import SynestheticNet
from brainnn.synesthesia.witthoft import COLOR_NAMES, label_rgb


def grapheme_color_demo() -> None:
    encoder, accuracy = G.train_grapheme_encoder(seed=0)
    codes = G.grapheme_code_pool(encoder)
    print(f"Letter encoder accuracy on noisy glyphs: {accuracy:.2f}\n")

    for name in ["control", "pruning_failure"]:
        person = G.GraphemeColorModel(codes, G.regime(name), seed=7)
        person.develop()  # Hebbian learning, then pruning; no coloured letters shown
        picks = person.pick_colors()  # each letter three times
        score = float(consistency_score(picks))
        trials = person.congruency_trials(picks.mean(1))
        stroop = G.stroop_effect(trials)
        names = [COLOR_NAMES[i] for i in label_rgb(picks.mean(1))]
        verdict = "synesthete" if score < SYNESTHETE_CUTOFF else "not a synesthete"
        print(f"{name}: pruning failure rate {person.params.pruning_failure_rate}, "
              f"surviving wiring {person.lateral.density:.2f}")
        print(f"  consistency score {score:.2f} (cutoff {SYNESTHETE_CUTOFF}) -> {verdict}")
        print(f"  colour naming, incongruent - congruent: {1000 * stroop['rt_effect']:+.0f} ms "
              "(arbitrary time scale)")
        print("  A-H: " + ", ".join(f"{chr(65 + i)}={names[i]}" for i in range(8)) + "\n")


def directional_coupling_demo() -> None:
    config = BrainConfig.default_three_modality()
    # Sound -> vision only, the usual shape of real synesthesia.
    config.synesthesia.direction_strengths = {
        (ModalityType.AUDITORY, ModalityType.VISUAL): 1.0
    }
    net = SynestheticNet(config).eval()
    sound, sight = torch.randn(1, 1, 16000), torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        _, base = net({ModalityType.AUDITORY: sound, ModalityType.VISUAL: sight})
        _, other_sound = net({ModalityType.AUDITORY: sound + 1.0, ModalityType.VISUAL: sight})
        _, other_sight = net({ModalityType.AUDITORY: sound, ModalityType.VISUAL: sight + 1.0})
    v, a = ModalityType.VISUAL, ModalityType.AUDITORY
    print("One-way sound -> vision coupling (untrained weights):")
    print(f"  changing the sound moves the visual code by {(base[v] - other_sound[v]).norm():.3f}")
    print(f"  changing the image moves the auditory code by {(base[a] - other_sight[a]).norm():.3f}")


def main() -> None:
    grapheme_color_demo()
    directional_coupling_demo()


if __name__ == "__main__":
    main()
