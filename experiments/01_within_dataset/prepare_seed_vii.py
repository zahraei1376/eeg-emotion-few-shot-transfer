"""Rebuild the pilot's trial-level DE features from preprocessed SEED-VII EEG."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, whosmat

from run import CLASSES, load_trials
from src.eeg_features import trial_features, worksheet_rows


def read_labels(workbook):
    rows = worksheet_rows(workbook)
    labels = {}
    for index, row in enumerate(rows[1:], 1):
        if row and row[0].lower().startswith("session"):
            previous = rows[index - 1]
            if len(previous) != len(row):
                raise ValueError("Mismatched SEED-VII stimulus IDs and labels.")
            for stimulus, label in zip(previous[1:], row[1:]):
                key = int(float(stimulus))
                if key in labels:
                    raise ValueError(f"Repeated SEED-VII stimulus {key}.")
                labels[key] = label.lower()
    if set(labels) != set(range(1, 81)):
        raise ValueError("Expected the official worksheet with 80 labeled stimuli.")
    return {str(trial): CLASSES.index(label) for trial, label in labels.items() if label in CLASSES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="SEED-VII directory.")
    parser.add_argument("--output", required=True, type=Path, help="Destination NPZ file.")
    args = parser.parse_args()
    folder = args.dataset / "EEG_preprocessed"
    paths = sorted(folder.rglob("*.mat"))
    if not paths:
        parser.error(f"No preprocessed MAT files found in {folder}.")
    labels = read_labels(args.dataset / "emotion_label_and_stimuli_order.xlsx")
    features, subjects, trials, targets = [], [], [], []
    for path in paths:
        subject = int(path.stem.split("_")[0])
        keys = sorted((name for name, _, _ in whosmat(path) if name in labels), key=int)
        if not keys:
            continue
        data = loadmat(path, variable_names=keys)
        for key in keys:
            features.append(trial_features(data[key]))
            subjects.append(subject)
            trials.append(int(key))
            targets.append(labels[key])
        print(f"Processed {path.name} ({len(keys)} trials)", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Validate the complete cohort before replacing a previously prepared file.
    temporary = args.output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, target_X=features, target_y=targets,
                        target_subject=subjects, target_trial=trials)
    try:
        load_trials(temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
