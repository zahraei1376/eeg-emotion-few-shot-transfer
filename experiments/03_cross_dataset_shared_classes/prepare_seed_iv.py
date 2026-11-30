"""Extract the common trial-level DE features from the SEED-IV release."""

import argparse
from pathlib import Path
import re
import sys

import numpy as np
from scipy.io import loadmat, whosmat

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.eeg_features import trial_features, worksheet_rows
from src.seed_iv import load_trials


def session_labels(readme):
    text = readme.read_text(encoding="utf-8-sig", errors="replace")
    labels = {}
    for session in (1, 2, 3):
        match = re.search(rf"session{session}_label\s*=\s*\[([^]]+)\]", text)
        if not match:
            raise ValueError(f"Missing SEED-IV session {session} labels.")
        sequence = [int(number) for number in re.findall(r"\d+", match[1])]
        if len(sequence) != 24 or set(sequence) != {0, 1, 2, 3}:
            raise ValueError(f"Malformed SEED-IV session {session} labels.")
        labels[session] = sequence
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="SEED-IV directory.")
    parser.add_argument("--seed-vii-dataset", required=True, type=Path, help="SEED-VII directory for channel-order verification.")
    parser.add_argument("--output", required=True, type=Path, help="Destination NPZ file.")
    args = parser.parse_args()
    iv_channels = worksheet_rows(args.dataset / "Channel Order.xlsx")
    vii_channels = worksheet_rows(args.seed_vii_dataset / "Channel Order.xlsx")
    if iv_channels != vii_channels or len(iv_channels) != 62:
        raise ValueError("The two channel order files must list the same 62 channels in order.")
    labels = session_labels(args.dataset / "ReadMe.txt")
    files = sorted((args.dataset / "eeg_raw_data").rglob("*.mat"))
    if not files:
        parser.error("No MAT files found under SEED-IV/eeg_raw_data.")
    features, subjects, trials, targets = [], [], [], []
    for path in files:
        subject, session = int(path.stem.split("_")[0]), int(path.parent.name)
        keys = {}
        for name, _, _ in whosmat(path):
            match = re.fullmatch(r".*_eeg(\d+)", name)
            if match:
                clip = int(match[1])
                if clip in keys:
                    raise ValueError(f"Multiple entries for trial {clip} in {path.name}.")
                keys[clip] = name
        if set(keys) != set(range(1, 25)):
            raise ValueError(f"Expected all 24 trials in {path.name}.")
        data = loadmat(path, variable_names=list(keys.values()))
        for clip, key in sorted(keys.items()):
            features.append(trial_features(data[key]))
            subjects.append(subject)
            trials.append(100 * session + clip)
            targets.append(labels[session][clip - 1])
        print(f"Processed session {session}, participant {subject}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, source_X=features, source_y=targets,
                        source_subject=subjects, source_trial=trials)
    try:
        load_trials(temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
