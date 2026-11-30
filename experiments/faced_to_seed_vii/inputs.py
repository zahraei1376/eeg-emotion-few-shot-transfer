"""Load and audit compatible FACED and SEED-VII trial-level DE features."""

import csv
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.io import loadmat

from src.eeg_features import BANDS, WINDOW, trial_features, worksheet_rows
from src.transfer import digest


CLASSES = ("neutral", "sad", "fear", "surprise")
CHANNELS = tuple((
    "FP1 FP2 FZ F3 F4 F7 F8 FC1 FC2 FC5 FC6 CZ C3 C4 T7 T8 CP1 CP2 CP5 CP6 "
    "PZ P3 P4 P7 P8 PO3 PO4 OZ O1 O2"
).split())
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
FEATURES = {
    "channels": CHANNELS, "rate_hz": 200, "window_samples": WINDOW,
    "bands_hz": BANDS, "referencing": "common average across the selected 30 electrodes",
    "filter": "order-4 Butterworth SOS with zero-phase filtering, independently per trial",
    "features": "Gaussian DE per complete window; arithmetic mean across windows",
    "vector_layout": "channel-major, band-minor", "feature_count": 150,
}
FACED_TRIAL_LABELS = {trial: label for first, last, label in (
    (7, 9, 2), (10, 12, 1), (13, 16, 0), (23, 25, 3),
) for trial in range(first, last + 1)}


def canonical(name):
    name = name.strip().upper()
    return ALIASES.get(name, name)


def picks(names):
    names = [canonical(name) for name in names]
    if len(set(names)) != len(names) or not set(CHANNELS).issubset(names):
        raise ValueError("Missing or duplicated EEG channels after canonicalizing names.")
    return [names.index(name) for name in CHANNELS]


def read_cache(folder, expected_people, expected_counts, faced=False):
    arrays, files, rates = [], {}, []
    for path in sorted(folder.glob("sub_*.npz")):
        subject = int(path.stem.split("_")[1])
        with np.load(path, allow_pickle=False) as blob:
            features, labels, trials = (blob[key] for key in ("features", "label", "trial"))
            if faced:
                rates.append(int(blob["sfreq"].item()))
        if (features.shape != (sum(expected_counts), 150) or not np.isfinite(features).all()
                or labels.shape != (len(features),) or trials.shape != (len(features),)
                or len(np.unique(trials)) != len(trials)
                or np.bincount(labels, minlength=len(expected_counts)).tolist() != expected_counts):
            raise ValueError(f"Unexpected features, duplicate trials or class counts in {path}.")
        if faced and dict(zip(trials, labels)) != FACED_TRIAL_LABELS:
            raise ValueError(f"FACED clip IDs and emotion labels do not match in {path}.")
        files[subject] = digest(path)
        keep = labels < 3
        arrays.append((features[keep], labels[keep], np.full(keep.sum(), subject), trials[keep]))
    if len(arrays) != len(expected_people) or set(files) != set(expected_people):
        raise ValueError(f"Unexpected participant IDs in {folder}.")
    return tuple(np.concatenate(columns) for columns in zip(*arrays)), files, rates


def load_faced(pilot):
    faced = pilot / "faced_results"
    data, hashes, rates = read_cache(faced / "target_cache", range(123), [4, 3, 3, 3], faced=True)
    reported = json.loads((faced / "confirmation_verification.json").read_text(encoding="utf-8"))
    rate_counts = {str(rate): rates.count(rate) for rate in sorted(set(rates))}
    if rate_counts != reported["header_and_tsv_sampling_rates"]:
        raise ValueError("FACED cache sampling rates disagree with the audited releases.")
    checked = []
    for subject in (1, 15):
        preflight = json.loads((faced / f"preflight_sub_{subject:03d}.json").read_text(encoding="utf-8"))
        stem = faced / "technical_input" / f"sub-{subject:03d}_task-watchingVideoClips"
        bdf = stem.with_name(stem.name + "_eeg.bdf")
        if tuple(preflight["channels"]) != CHANNELS or digest(bdf) != preflight["bdf_sha256"]:
            raise ValueError(f"FACED BDF or electrode audit changed for participant {subject}.")
        with bdf.open("rb") as file:
            fixed = file.read(256)
            channel_count = int(fixed[252:256])
            names = [file.read(16).decode("ascii").strip() for _ in range(channel_count)]
        bdf_picks = picks(names)
        with stem.with_name(stem.name + "_channels.tsv").open(encoding="utf-8-sig", newline="") as file:
            channel_rows = list(csv.DictReader(file, delimiter="\t"))
        for index in picks([row["name"] for row in channel_rows]):
            row = channel_rows[index]
            if (row["type"] != "EEG" or row["status"] != "good"
                    or float(row["sampling_frequency"]) != preflight["original_hz"]):
                raise ValueError(f"Unexpected channel metadata for participant {subject}.")
        with np.load(faced / f"faced_sub_{subject:03d}_features.npz", allow_pickle=False) as old:
            with np.load(faced / "target_cache" / f"sub_{subject:03d}.npz", allow_pickle=False) as cached:
                for key in ("features", "label", "trial"):
                    np.testing.assert_array_equal(old[key], cached[key])
        checked.append({"participant": subject, "bdf": str(bdf), "sha256": preflight["bdf_sha256"],
                        "bdf_one_based_channel_rows": [index + 1 for index in bdf_picks]})
    return data, {"archive_sha256_by_subject": hashes, "sampling_rates_hz": rate_counts,
                  "bdf_spot_checks": checked, "release": "NEMAR nm000112 v1.1.4"}


def load_seed_shared_cache(pilot):
    protocol = json.loads((pilot / "seed_sd_results/protocol.json").read_text(encoding="utf-8"))
    people = protocol["source_training_subjects"]
    data, hashes, _ = read_cache(pilot / "faced_results/source_cache", people, [8, 12, 12, 12])
    extraction = (pilot / "faced_confirmation_protocol.json").read_text(encoding="utf-8")
    description = json.loads(extraction)["feature_extraction"]
    return data, {"archive_sha256_by_subject": hashes, "prior_protocol": description}


def load_labels(path):
    names = {}
    rows = worksheet_rows(path)
    for index, row in enumerate(rows[1:], 1):
        if row and row[0].lower().startswith("session"):
            preceding = rows[index - 1]
            if len(preceding) != len(row):
                raise ValueError("SEED-VII stimulus IDs and labels do not match.")
            for trial, label in zip(preceding[1:], row[1:]):
                trial = int(float(trial))
                if trial in names:
                    raise ValueError("Duplicate SEED-VII stimulus ID.")
                names[trial] = label.strip().lower()
    if set(names) != set(range(1, 81)):
        raise ValueError("Expected all 80 SEED-VII stimulus IDs in the metadata.")
    return {trial: CLASSES.index(name) for trial, name in names.items() if name in CLASSES}


def extract_seed_subject(path, channel_picks, trial_label, available, cache, signature):
    trial_ids = np.asarray(sorted(trial_label))
    status = path.stat()
    stamp = json.dumps([signature, status.st_size, status.st_mtime_ns])
    checkpoint = cache / f"sub_{int(path.stem):03d}.npz"
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as file:
            if file["stamp"].item() == stamp:
                vectors = file["features"]
                if vectors.shape == (len(trial_ids), 150) and np.isfinite(vectors).all():
                    return vectors, file["max_probe_error"].item(), True

    probes = {min(trial for trial in available if trial_label[trial] == label)
              for label in (0, 1, 2)} if available else set()
    to_extract = [trial for trial in trial_ids if trial not in available or trial in probes]
    signals = loadmat(path, variable_names=list(map(str, to_extract)))
    new_vectors = {}
    max_probe_error = 0.0
    for trial in to_extract:
        signal = signals.pop(str(trial))
        if signal.ndim != 2 or signal.shape[0] != 62:
            raise ValueError(f"Invalid channel layout in {path.name}, trial {trial}.")
        vector = trial_features(signal[channel_picks], channel_count=len(CHANNELS))
        if trial in probes:
            expected = available[trial]
            np.testing.assert_allclose(vector, expected, rtol=1e-6, atol=1e-6)
            max_probe_error = max(max_probe_error, float(np.max(np.abs(vector - expected))))
        else:
            new_vectors[trial] = vector
    observed = path.stat()
    if (observed.st_size, observed.st_mtime_ns) != (status.st_size, status.st_mtime_ns):
        raise RuntimeError(f"Input changed during extraction: {path}")
    vectors = np.stack([(available if trial in available else new_vectors)[trial] for trial in trial_ids])
    temporary = checkpoint.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, stamp=stamp, max_probe_error=max_probe_error, features=vectors)
    temporary.replace(checkpoint)
    return vectors, max_probe_error, False


def prepare_seed(root, output, cached_shared, cached_metadata):
    channels_path = root / "Channel Order.xlsx"
    labels_path = root / "emotion_label_and_stimuli_order.xlsx"
    names = [row[0] for row in worksheet_rows(channels_path) if row]
    if len(names) != 62:
        raise ValueError("Expected the 62-channel SEED-VII metadata.")
    channel_picks = picks(names)
    trial_label = load_labels(labels_path)
    reference = {}
    for vector, label, subject, trial in zip(*cached_shared):
        if trial_label.get(trial) != label:
            raise ValueError(f"SEED-VII label changed for participant {subject}, trial {trial}.")
        reference.setdefault(subject, {})[trial] = vector
    if np.bincount(list(trial_label.values())).tolist() != [8, 12, 12, 12]:
        raise ValueError("Target class counts disagree with the metadata.")
    inputs = sorted((root / "EEG_preprocessed").glob("*.mat"))
    if sorted(int(path.stem) for path in inputs) != list(range(1, 21)):
        raise ValueError("Expected EEG_preprocessed/1.mat through 20.mat.")
    cache = output / "preparation_cache"
    cache.mkdir(parents=True, exist_ok=True)
    channel_hash, label_hash = digest(channels_path), digest(labels_path)
    signature = [
        channel_hash, label_hash, digest(Path(__file__)),
        digest(Path(__file__).resolve().parents[2] / "src/eeg_features.py"),
        cached_metadata["archive_sha256_by_subject"], np.__version__, scipy.__version__,
    ]
    features, subjects, labels, trials = [], [], [], []
    max_cached_error, input_files = 0.0, {}
    for person in sorted(inputs, key=lambda path: int(path.stem)):
        subject = int(person.stem)
        vectors, error, reused = extract_seed_subject(
            person, channel_picks, trial_label, reference.get(subject, {}), cache, signature
        )
        stat = person.stat()
        input_files[subject] = {"name": person.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        max_cached_error = max(max_cached_error, error)
        print(f"{'Reused' if reused else 'Prepared'} SEED-VII participant {subject}", flush=True)
        for (trial, label), vector in zip(sorted(trial_label.items()), vectors, strict=True):
            features.append(vector)
            labels.append(label)
            subjects.append(subject)
            trials.append(trial)
    data = tuple(map(np.asarray, (features, labels, subjects, trials)))
    output.mkdir(parents=True, exist_ok=True)
    prepared = output / "seed_vii_features.npz"
    np.savez_compressed(prepared, features=data[0],
                        labels=data[1], subjects=data[2], trials=data[3], channels=CHANNELS)
    return data, {
        **cached_metadata, "preprocessed_mat_by_subject": input_files,
        "prepared_features_sha256": digest(prepared),
        "channel_order_workbook_sha256": channel_hash, "label_workbook_sha256": label_hash,
        "seed_vii_one_based_channel_rows": [index + 1 for index in channel_picks],
        "cached_shared_trials_reused": len(cached_shared[1]),
        "cached_shared_trials_reextracted_for_verification": 3 * len(reference),
        "max_cached_feature_error": max_cached_error,
    }
