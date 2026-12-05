"""EEG data acquisition, generation, and preprocessing."""

from brainnn.eeg.channels import MONTAGES, get_montage, channel_distances
from brainnn.eeg.preprocessing import bandpass_filter, notch_filter, normalize, epoch
from brainnn.eeg.forward_sim import (
    ForwardEEGSimulator,
    ForwardSimConfig,
    SimulatedEEG,
    StateEffects,
    simulate_decoding_dataset,
    to_decoding_epochs,
)
from brainnn.eeg.synthetic import SyntheticEEGConfig, SyntheticMotorImagery

__all__ = [
    "ForwardEEGSimulator",
    "ForwardSimConfig",
    "MONTAGES",
    "SimulatedEEG",
    "StateEffects",
    "SyntheticEEGConfig",
    "SyntheticMotorImagery",
    "bandpass_filter",
    "channel_distances",
    "epoch",
    "get_montage",
    "normalize",
    "notch_filter",
    "simulate_decoding_dataset",
    "to_decoding_epochs",
]
