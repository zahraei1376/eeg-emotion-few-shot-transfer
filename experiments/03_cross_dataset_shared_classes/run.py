"""Evaluate SEED-VII to SEED-IV transfer on shared classes without support."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.prototypes import nearest_prototype
from src.seed_iv import load_trials as load_seed_iv
from src.seed_vii import CLASSES
from src.transfer import digest, fit_source, read_base_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SEED-VII trial NPZ.")
    parser.add_argument("--target", type=Path, help="SEED-IV trial NPZ (defaults to the combined source archive).")
    parser.add_argument("--output", type=Path, required=True, help="Directory for results.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config, ids = read_base_config(args.config)
    scaler, prototypes, source_people, counts = fit_source(args.source, ids)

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
        "n_source_subjects": source_people,
        "n_source_train_trials": sum(counts.values()),
        "source_train_trials_by_class": counts,
        "n_target_subjects": len(np.unique(people)),
        "n_target_test_trials": len(labels),
        "n_target_support_trials": 0,
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "accuracy": accuracy_score(labels, prediction),
        "recall_by_class": dict(zip(config["shared_classes"], (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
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
