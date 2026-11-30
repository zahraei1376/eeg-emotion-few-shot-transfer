"""Rebuild the pilot's trial-level DE features from preprocessed SEED-VII EEG."""

import argparse
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import butter, sosfiltfilt

from run import CLASSES, load_trials


NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
BANDS = ((1, 4), (4, 8), (8, 14), (14, 31), (31, 49))
WINDOW = 800
FILTERS = [butter(4, band, btype="bandpass", fs=200, output="sos") for band in BANDS]


def read_labels(workbook):
    # Reuse the dataset worksheet layout from the pilot's target_labels reader.
    with ZipFile(workbook) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(text.text or "" for text in item.findall(".//s:t", NS))
                for item in root.findall("s:si", NS)
            ]
        root = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    rows = []
    for row in root.findall(".//s:row", NS):
        values = []
        for cell in row.findall("s:c", NS):
            value = cell.findtext("s:v", default="", namespaces=NS)
            if cell.get("t") == "s":
                value = shared[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(text.text or "" for text in cell.findall(".//s:t", NS))
            values.append(value.strip())
        rows.append(values)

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


def trial_features(signal):
    signal = np.asarray(signal, dtype=np.float64)
    if (signal.ndim != 2 or signal.shape[0] != 62 or signal.shape[1] < WINDOW
            or not np.isfinite(signal).all()):
        raise ValueError("Expected a finite 62-channel EEG trial at least four seconds long.")
    signal = signal - signal.mean(axis=0, keepdims=True)
    windows = signal.shape[1] // WINDOW
    by_band = []
    for sos in FILTERS:
        filtered = sosfiltfilt(sos, signal, axis=1)[:, :windows * WINDOW]
        variance = filtered.reshape(62, windows, WINDOW).var(axis=2)
        if np.any(variance <= 0):
            raise ValueError("Found a zero-variance EEG band in a trial.")
        by_band.append(0.5 * np.log(2 * np.pi * np.e * variance))
    de = np.stack(by_band, axis=2).transpose(1, 0, 2).reshape(windows, 310).astype(np.float32)
    return de.mean(axis=0, dtype=np.float64).astype(np.float32)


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
