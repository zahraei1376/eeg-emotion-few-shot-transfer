"""Evaluate SEED-VII to SEED-IV transfer on shared classes without support."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.prototypes import fit_prototypes, nearest_prototype
from src.seed_iv import load_trials as load_seed_iv
from src.seed_vii import CLASSES, load_trials as load_seed_vii


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SEED-VII trial NPZ.")
    parser.add_argument("--target", type=Path, help="SEED-IV trial NPZ (defaults to the combined source archive).")
    parser.add_argument("--output", type=Path, required=True, help="Directory for results.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if (config["source_dataset"], config["target_dataset"]) != ("SEED-VII", "SEED-IV"):
        parser.error("This protocol is SEED-VII → SEED-IV.")
    names = config["shared_classes"]
    if len(names) != 3 or len(set(names)) != 3 or not set(names).issubset(CLASSES):
        parser.error("Pick three distinct shared classes from the SEED-VII subset.")
    ids = np.array([CLASSES.index(name) for name in names])

    sx, sy, subjects, _ = load_seed_vii(args.source)
    train = np.isin(sy, ids)
    scaler, prototypes = fit_prototypes(sx[train], sy[train], ids)

    target_path = args.target or args.source
    tx, ty, people, trials = load_seed_iv(target_path)
    test = np.isin(ty, ids)
    labels, people, trials = ty[test], people[test], trials[test]
    prediction = ids[nearest_prototype(scaler.transform(tx[test]), prototypes)]
    matrix = confusion_matrix(labels, prediction, labels=ids)
    summary = {
        "config": config,
        "source_input_sha256": digest(args.source),
        "target_input_sha256": digest(target_path),
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "n_source_subjects": len(np.unique(subjects[train])),
        "n_source_train_trials": int(train.sum()),
        "source_train_trials_by_class": {name: int(np.count_nonzero(sy[train] == idx))
                                         for name, idx in zip(names, ids)},
        "n_target_subjects": len(np.unique(people)),
        "n_target_test_trials": len(labels),
        "n_target_support_trials": 0,
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "accuracy": accuracy_score(labels, prediction),
        "recall_by_class": dict(zip(names, (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
        "confusion_matrix": matrix.tolist(),
        "balanced_accuracy_by_subject": {
            int(person): balanced_accuracy_score(labels[people == person], prediction[people == person])
            for person in np.unique(people)
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    class_names = np.asarray(CLASSES)
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["subject", "session", "trial", "label", "prediction"])
        writer.writerows(zip(people, trials // 100, trials, class_names[labels], class_names[prediction]))
    print(f"Balanced accuracy: {summary['balanced_accuracy']:.2%}")
    print(f"Accuracy: {summary['accuracy']:.2%}")


if __name__ == "__main__":
    main()
