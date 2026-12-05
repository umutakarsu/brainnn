"""Build the EEG leadfield used by ``brainnn.eeg.forward_sim``.

Computes an MNE forward solution on the fsaverage template head (3-layer BEM,
``fsaverage-5120-5120-5120-bem-sol.fif``) for the 22 EEG channels of
BNCI2014_001 / BCI Competition IV-2a plus the left-mastoid reference electrode
(M1), on the fsaverage ico-5 source space decimated to ico-4 (up to 2562 vertices
per hemisphere, about 6 mm apart), with free source orientation. The result is stored as a small ``.npz`` next to the
simulator so that simulation and tests need neither MNE nor the fsaverage
download.

Channel names are read from the dataset itself (MOABB raw for subject 1) unless
``--no-dataset`` is given, in which case the names stored in
``forward_sim.BNCI_CH_NAMES`` are used; the script asserts the two agree.

Stored arrays
    gain        (23, n_src, 3) float32, V per A*m, row order = ch_names + [ref]
    src_pos     (n_src, 3) source positions, metres, MRI (surface RAS) frame
    src_nn      (n_src, 3) outward cortical surface normals
    hemi        (n_src,) 0 = left, 1 = right
    ch_names    22 EEG channel names
    ch_pos      (23, 3) electrode positions in the same frame, metres

Usage:
    python scripts/build_synthetic_leadfield.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from brainnn.eeg.forward_sim import BNCI_CH_NAMES, LEADFIELD_PATH, REFERENCE_CH


def dataset_channel_names() -> list[str]:
    from moabb.datasets import BNCI2014_001

    data = BNCI2014_001().get_data(subjects=[1])
    session = next(iter(data[1].values()))
    raw = next(iter(session.values()))
    types = raw.get_channel_types()
    return [n for n, t in zip(raw.ch_names, types) if t == "eeg"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-dataset", action="store_true",
                    help="skip reading channel names from the dataset")
    ap.add_argument("--out", type=Path, default=LEADFIELD_PATH)
    args = ap.parse_args()

    import mne

    names = list(BNCI_CH_NAMES)
    if not args.no_dataset:
        real = dataset_channel_names()
        assert real == names, f"dataset channels {real} != BNCI_CH_NAMES {names}"
        print("channel names match the dataset:", real)

    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False))
    all_names = names + [REFERENCE_CH]
    info = mne.create_info(all_names, sfreq=250.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"))

    # The ico-5 source space ships with fsaverage (no nibabel needed).
    src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
    bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=str(bem),
                                    eeg=True, meg=False, mindist=5.0, n_jobs=2, verbose=False)
    # Free orientation, expressed in the MRI (surface RAS) frame so that the
    # stored normals and positions are directly usable.
    fwd = mne.convert_forward_solution(fwd, surf_ori=False, force_fixed=False, verbose=False)
    gain_head = fwd["sol"]["data"].reshape(len(all_names), -1, 3)  # xyz in head frame
    assert fwd["sol"]["row_names"] == all_names

    head_mri = fwd["mri_head_t"]["trans"]  # mri -> head
    R = head_mri[:3, :3]
    # dipole moment q_head = R q_mri  =>  gain_mri = gain_head @ R
    gain = gain_head @ R

    pos, nn, hemi = [], [], []
    for h, s in enumerate(fwd["src"]):
        used = s["vertno"]
        # fwd src is in head frame; map back to MRI frame
        inv = np.linalg.inv(head_mri)
        pos.append(s["rr"][used] @ inv[:3, :3].T + inv[:3, 3])
        nn.append(s["nn"][used] @ inv[:3, :3].T)
        hemi.append(np.full(len(used), h))
    pos, nn, hemi = np.concatenate(pos), np.concatenate(nn), np.concatenate(hemi)
    vert = np.concatenate([s["vertno"] for s in fwd["src"]])
    assert gain.shape[1] == len(pos)
    # Decimate ico-5 -> ico-4: FreeSurfer's icosahedral meshes are nested, so
    # the ico-4 vertices are the first 2562 vertex numbers of each hemisphere.
    keep = vert < 2562
    gain, pos, nn, hemi = gain[:, keep], pos[keep], nn[keep], hemi[keep]

    ch_pos_head = np.array([info["chs"][i]["loc"][:3] for i in range(len(all_names))])
    inv = np.linalg.inv(head_mri)
    ch_pos = ch_pos_head @ inv[:3, :3].T + inv[:3, 3]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        gain=gain.astype(np.float32), src_pos=pos.astype(np.float32),
        src_nn=nn.astype(np.float32), hemi=hemi.astype(np.int8),
        ch_names=np.array(names), ch_pos=ch_pos.astype(np.float32),
        reference=np.array(REFERENCE_CH),
        provenance=np.array(
            f"mne {mne.__version__}; fsaverage; ico5 src decimated to ico4; BEM 5120-5120-5120 "
            "(default conductivities 0.3/0.006/0.3 S/m); standard_1005 montage; "
            "trans='fsaverage'; mindist 5 mm; free orientation in MRI frame"),
    )
    print(f"{gain.shape[1]} sources, gain {gain.shape}, "
          f"{args.out.stat().st_size / 1e6:.2f} MB -> {args.out}")


if __name__ == "__main__":
    main()
