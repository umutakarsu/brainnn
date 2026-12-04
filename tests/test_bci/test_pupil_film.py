"""Tests for pupil preprocessing, the ds003838 range reader and FiLM-EEGNet."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from brainnn.bci import ds003838 as ds
from brainnn.bci.film_eegnet import FiLMEEGNet
from brainnn.bci.pupil import (
    clean_pupil_trace,
    permute_states,
    state_vector,
    window_pupil_level,
    zscore_within_subject,
)

# ---------------------------------------------------------------------------
# Pupil preprocessing
# ---------------------------------------------------------------------------


def _trace(n=240, rate=120.0):
    t = np.arange(n) / rate
    return t, np.full(n, 40.0), np.ones(n), np.zeros(n, dtype=bool)


def test_clean_rejects_low_confidence_and_bad_values():
    t, d, conf, blink = _trace()
    conf[10:20] = 0.3
    d[30] = np.nan
    d[31] = -1.0
    ok = clean_pupil_trace(t, d, conf, blink)
    assert not ok[10:20].any() and not ok[30] and not ok[31]
    assert ok.sum() == len(t) - 12


def test_clean_pads_around_blinks():
    t, d, conf, blink = _trace()
    blink[100:110] = True
    ok = clean_pupil_trace(t, d, conf, blink, blink_pad_s=0.1)
    pad = int(0.1 * 120)
    assert not ok[100 - pad + 1:110 + pad - 1].any()
    assert ok[100 - pad - 2] and ok[110 + pad + 2]


def test_clean_rejects_outliers():
    t, d, conf, blink = _trace()
    d = d + np.random.default_rng(0).normal(0, 0.1, len(d))
    d[50] = 80.0
    ok = clean_pupil_trace(t, d, conf, blink)
    assert not ok[50] and ok.mean() > 0.95


def test_window_level_ignores_invalid_and_flags_sparse_windows():
    t, d, _, _ = _trace()
    d[:120] = 30.0
    valid = np.ones(len(t), dtype=bool)
    level, frac = window_pupil_level(t, d, valid, 0.0, 1.0, expected_rate=120.0)
    assert level == pytest.approx(30.0) and frac == pytest.approx(1.0)

    valid[:100] = False            # only 20 of 120 samples left -> below 30 %
    level, frac = window_pupil_level(t, d, valid, 0.0, 1.0, expected_rate=120.0)
    assert np.isnan(level) and frac == pytest.approx(20 / 120)

    level, frac = window_pupil_level(t, d, valid, 5.0, 6.0, expected_rate=120.0)   # no samples at all
    assert np.isnan(level) and frac == 0.0


def test_window_never_reads_samples_after_the_window():
    """The state must be strictly pre-stimulus: later samples cannot move it."""
    t, d, _, _ = _trace()
    valid = np.ones(len(t), dtype=bool)
    before, _ = window_pupil_level(t, d, valid, 0.0, 1.0)
    d2 = d.copy()
    d2[t >= 1.0] += 100.0
    after, _ = window_pupil_level(t, d2, valid, 0.0, 1.0)
    assert before == after


def test_zscore_keeps_nans_and_standardises_the_rest():
    v = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    z = zscore_within_subject(v)
    assert np.isnan(z[2])
    assert np.nanmean(z) == pytest.approx(0.0) and np.nanstd(z) == pytest.approx(1.0)
    assert np.isnan(zscore_within_subject(np.array([np.nan, 1.0]))).all()
    assert (zscore_within_subject(np.array([2.0, 2.0, 2.0])) == 0).all()


def test_state_vector_marks_missing():
    s = state_vector(np.array([0.5, np.nan, 10.0]))
    assert s.shape == (3, 2) and s.dtype == np.float32
    np.testing.assert_allclose(s, [[0.5, 0.0], [0.0, 1.0], [4.0, 0.0]])


# ---------------------------------------------------------------------------
# Shuffle utilities
# ---------------------------------------------------------------------------


def test_permute_states_respects_groups_and_labels():
    rng = np.random.default_rng(0)
    n = 400
    groups = np.repeat(np.arange(4), 100)
    labels = np.tile([0, 1], 200)
    # encode (group, label) in the state so any leak across strata is visible
    state = np.stack([np.arange(n, dtype=float), groups * 10.0 + labels], axis=1)

    free = permute_states(state, rng)
    assert sorted(free[:, 0]) == sorted(state[:, 0]) and (free[:, 0] != state[:, 0]).mean() > 0.9

    within_subject = permute_states(state, rng, groups=groups)
    assert (within_subject[:, 1] // 10 == groups).all()
    assert (within_subject[:, 1] % 10 != labels).any()          # labels are mixed
    assert (within_subject[:, 0] != state[:, 0]).mean() > 0.9

    within_class = permute_states(state, rng, groups=groups, labels=labels)
    np.testing.assert_array_equal(within_class[:, 1], state[:, 1])   # stratum preserved exactly
    assert (within_class[:, 0] != state[:, 0]).mean() > 0.9
    assert sorted(within_class[:, 0]) == sorted(state[:, 0])


def test_permute_states_does_not_modify_input():
    state = np.arange(20, dtype=float).reshape(10, 2)
    before = state.copy()
    permute_states(state, np.random.default_rng(1))
    np.testing.assert_array_equal(state, before)


# ---------------------------------------------------------------------------
# FiLM-EEGNet
# ---------------------------------------------------------------------------


def _net(mode, seed=0):
    torch.manual_seed(seed)
    return FiLMEEGNet(n_channels=8, n_classes=2, n_samples=128, state_dim=2, mode=mode, kernel_length=32)


def test_all_modes_start_as_the_same_function():
    """Zero-initialised conditioning: at init every mode equals plain EEGNet."""
    x, s = torch.randn(5, 8, 128), torch.randn(5, 2)
    base = _net("none").eval()(x)
    assert base.shape == (5, 2)
    for mode in ("film", "concat"):
        torch.testing.assert_close(_net(mode).eval()(x, s), base)


@pytest.mark.parametrize("mode", ["film", "concat"])
def test_state_changes_output_after_training_and_gets_gradients(mode):
    net = _net(mode)
    x, s = torch.randn(16, 8, 128), torch.randn(16, 2)
    y = (s[:, 0] > 0).long()                       # label only recoverable from the state
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        loss = F.cross_entropy(net(x, s), y)
        first = loss.item() if first is None else first
        opt.zero_grad()
        loss.backward()
        opt.step()
    grad = net.film[-1].weight.grad if mode == "film" else net.backbone.fc.weight.grad[:, -2:]
    assert grad is not None and grad.abs().sum() > 0
    assert net.backbone.temporal_conv.weight.grad.abs().sum() > 0   # backbone trains jointly
    assert loss.item() < first
    net.eval()
    assert not torch.allclose(net(x, s), net(x, torch.zeros_like(s)), atol=1e-4)


def test_none_mode_ignores_state_and_conditioned_modes_require_it():
    x, s = torch.randn(3, 8, 128), torch.randn(3, 2)
    net = _net("none").eval()
    torch.testing.assert_close(net(x), net(x, s))
    with pytest.raises(ValueError):
        _net("film")(x)
    with pytest.raises(ValueError):
        _net("film")(x, torch.randn(3, 5))
    with pytest.raises(ValueError):
        FiLMEEGNet(8, 2, 128, mode="bogus")


def test_film_params_shape():
    net = _net("film")
    gamma, beta = net.film_params(torch.randn(7, 2))
    assert gamma.shape == beta.shape == (7, net.n_filters)


# ---------------------------------------------------------------------------
# ds003838: events, range reader, pupil TSV, EEG filtering
# ---------------------------------------------------------------------------


def test_decode_trigger():
    assert ds.decode_trigger("500105") == ("control", 1, 5, -1)
    assert ds.decode_trigger("501313") == ("control", 13, 13, -1)
    assert ds.decode_trigger("6004091") == ("memory", 4, 9, 1)
    assert ds.decode_trigger("6013130") == ("memory", 13, 13, 0)
    assert ds.decode_trigger("boundary") is None


def test_parse_sequences_groups_digits_and_flags_incomplete():
    codes = ["boundary"] + [f"500{p}05" for p in range(1, 6)] + [f"600{p}05{p % 2}" for p in range(1, 4)] \
        + [f"60{p:02d}091" for p in range(1, 10)]
    times = list(np.arange(len(codes)) * 2.0)
    seqs = ds.parse_sequences(codes, times)
    assert [(s.task, s.length, s.complete) for s in seqs] == [
        ("control", 5, True), ("memory", 5, False), ("memory", 9, True)]
    assert seqs[0].onsets == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert seqs[1].correct == [1, 0, 1]


def test_align_sequences_handles_a_device_missing_part_of_the_session():
    kinds = [("control", 5), ("memory", 9), ("memory", 13), ("control", 9), ("memory", 5), ("memory", 9)] * 5
    eeg = [ds.Sequence(task=k, length=n, onsets=[100.0 + 30.0 * i + 2 * p for p in range(n)])
           for i, (k, n) in enumerate(kinds)]
    # the eye tracker runs on another clock, drifts slightly, and missed sequences 6..11
    pup = [ds.Sequence(task=s.task, length=s.length, onsets=[t + 5e8 + 1e-4 * t for t in s.onsets])
           for i, s in enumerate(eeg) if not 6 <= i < 12]
    pairs = ds.align_sequences(eeg, pup)
    assert [i for i, _ in pairs] == [i for i in range(30) if not 6 <= i < 12]
    assert [j for _, j in pairs] == list(range(24))
    assert ds.align_sequences(eeg, eeg) == [(i, i) for i in range(30)]
    assert ds.align_sequences(eeg, []) == []


def test_read_events_tsv():
    text = "onset\tduration\tvalue\n0.0\tn/a\tboundary\n1.5\t1.0\t500105\n"
    codes, times = ds.read_events_tsv(text, "onset", "value")
    assert codes == ["boundary", "500105"] and times == [0.0, 1.5]


def _range_file(data: bytes, block_size=64):
    calls = []

    def fetch(a, b):
        calls.append((a, b))
        return data[a:b]

    return ds.RangeFile(fetch, len(data), block_size=block_size), calls


def test_range_file_reads_and_caches():
    data = bytes(range(256)) * 10
    f, calls = _range_file(data)
    f.seek(100)
    assert f.read(300) == data[100:400]
    assert f.tell() == 400
    n = len(calls)
    f.seek(120)
    assert f.read(50) == data[120:170] and len(calls) == n          # served from cache
    f.seek(-10, 2)
    assert f.read(100) == data[-10:]                                 # clipped at EOF
    f.prefetch([(1000, 1500)], threads=4)
    n = len(calls)
    assert f.read_range(1000, 1500) == data[1000:1500] and len(calls) == n


def _pupil_tsv(n_frames=600, rate=120.0, t_start=1000.0):
    """Synthetic file in the real layout: header, pupil rows (4 per frame), gaze rows."""
    header = "\t".join(f"c{i}" for i in range(57))
    lines = [header]
    for k in range(n_frames):
        t = t_start + k / rate
        for eye in (1, 0):
            for method in ("3d c++", "2d c++"):
                row = [""] * 57
                row[0] = f"{t:.5f}"
                row[2] = str(eye)
                row[3] = "0.99"
                row[6] = f"{40 + eye + 0.01 * k:.4f}"
                row[7] = method
                row[13] = "5.5" if method.startswith("3d") else ""
                row[35] = "1" if 100 <= k < 105 else "0"
                row[36] = "pupil"
                lines.append("\t".join(row))
    for k in range(200):
        row = [""] * 57
        row[3], row[35], row[36], row[37] = "0.9", "0", "gaze", f"{t_start + k / rate:.5f}"
        lines.append("\t".join(row))
    return ("\n".join(lines) + "\n").encode()


def test_pupil_window_reader_finds_exact_rows():
    raw = _pupil_tsv()
    f, _ = _range_file(raw, block_size=4096)
    wins = [(1001.0, 1002.0), (1000.0, 1000.5), (1004.5, 1006.0), (2000.0, 2001.0)]
    out = ds.read_pupil_windows(f, wins, threads=2)
    full = ds.parse_pupil_rows(b"\n" + raw)      # leading newline: keep the first data row
    for (t0, t1), rows in zip(wins, out):
        expect = (full["t"] >= t0) & (full["t"] < t1)
        assert len(rows["t"]) == expect.sum()
        np.testing.assert_allclose(np.sort(rows["t"]), np.sort(full["t"][expect]))
    assert len(out[0]["t"]) == 120 * 4 and len(out[3]["t"]) == 0
    r = out[0]
    assert set(r["eye"]) == {0, 1} and r["is3d"].mean() == 0.5
    assert np.isnan(r["diameter_3d"][~r["is3d"]]).all() and (r["diameter_3d"][r["is3d"]] == 5.5).all()


def test_parse_pupil_rows_skips_gaze_section_and_reads_blinks():
    rows = ds.parse_pupil_rows(b"\n" + _pupil_tsv())
    assert len(rows["t"]) == 600 * 4            # gaze rows dropped
    assert rows["blink"].sum() == 5 * 4


def test_filter_and_epoch_preprocessing():
    fs = 1000.0
    t = np.arange(int(3 * fs)) / fs
    x = np.stack([np.sin(2 * np.pi * 10 * t) + 5.0 + 2.0 * t,        # 10 Hz + offset + drift
                  np.sin(2 * np.pi * 200 * t)])                       # out of band
    y = ds.preprocess_eeg_window(x, fs, pad_s=0.5, decim=8)
    assert y.shape == (2, 250) and y.dtype == np.float32
    assert abs(y[0].mean()) < 0.05 and y[0].std() == pytest.approx(np.sqrt(0.5), rel=0.05)
    assert y[1].std() < 0.15          # out-of-band input: only a small edge transient remains


def test_band_power_picks_the_right_band():
    fs = 1000.0
    t = np.arange(2000) / fs
    x = np.stack([np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 5.5 * t)])
    alpha, theta = ds.band_power(x, fs, (8, 12)), ds.band_power(x, fs, (4, 7))
    assert alpha[0] > 50 * alpha[1] and theta[1] > 50 * theta[0]
