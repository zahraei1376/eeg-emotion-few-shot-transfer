"""Evaluate a supervised DE baseline on held-out SEED-VII participants."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CLASSES = ("neutral", "sad", "fear", "happy")


def load_trials(path):
    with np.load(path, allow_pickle=False) as file:
        # The original pilot archive named SEED-VII "target" and SEED-IV "source".
        features, labels, subjects, trials = (
            file[f"target_{key}"] for key in ("X", "y", "subject", "trial")
        )

    if features.shape != (880, 310) or not np.isfinite(features).all():
        raise ValueError("Expected 880 finite SEED-VII trial vectors with 310 features each.")
    if any(column.shape != (len(features),) or column.dtype.kind not in "iu"
           for column in (labels, subjects, trials)):
        raise ValueError("Expected one integer label, participant ID and trial ID per row.")
    if set(subjects) != set(range(1, 21)) or set(labels) != set(range(len(CLASSES))):
        raise ValueError("Expected the 20 SEED-VII participants and four class IDs.")
    order = np.lexsort((trials, subjects))
    features, labels, subjects, trials = (
        column[order] for column in (features, labels, subjects, trials)
    )
    reference = subjects == 1
    expected_trials = trials[reference]
    if (len(np.unique(expected_trials)) != 44
            or np.bincount(labels[reference]).tolist() != [8, 12, 12, 12]):
        raise ValueError("Expected 44 unique trials with the published subset's class counts.")
    for subject in np.unique(subjects):
        mask = subjects == subject
        if (not np.array_equal(trials[mask], expected_trials)
                or not np.array_equal(labels[mask], labels[reference])):
            raise ValueError(f"Unexpected trial or label mapping for participant {subject}.")

    return features, labels, subjects, trials


def evaluate(features, labels, subjects, config):
    split = config["split"]
    splitter = GroupKFold(n_splits=split["folds"], shuffle=True, random_state=split["seed"])
    prediction = np.full(len(labels), -1, dtype=int)
    fold_id = np.zeros(len(labels), dtype=int)
    folds = []
    for number, (train, test) in enumerate(splitter.split(features, labels, groups=subjects), 1):
        train_subjects = np.unique(subjects[train])
        test_subjects = np.unique(subjects[test])
        if np.intersect1d(train_subjects, test_subjects).size or np.any(fold_id[test]):
            raise RuntimeError("Overlapping participants or repeated test predictions.")

        model = make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", **config["model"]))
        model.fit(features[train], labels[train])
        prediction[test] = model.predict(features[test])
        fold_id[test] = number
        folds.append({
            "fold": number,
            "train_subjects": train_subjects.tolist(),
            "test_subjects": test_subjects.tolist(),
            "balanced_accuracy": balanced_accuracy_score(labels[test], prediction[test]),
        })
    if np.any(fold_id == 0):
        raise RuntimeError("Missing test predictions.")
    return prediction, fold_id, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Trial feature NPZ.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for results.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["dataset"] != "SEED-VII" or tuple(config["classes"]) != CLASSES:
        parser.error("This experiment uses the fixed SEED-VII class mapping in config.yaml.")

    features, labels, subjects, trials = load_trials(args.input)
    prediction, fold_id, folds = evaluate(features, labels, subjects, config)
    matrix = confusion_matrix(labels, prediction, labels=np.arange(len(CLASSES)))
    per_subject = {
        int(subject): balanced_accuracy_score(labels[subjects == subject], prediction[subjects == subject])
        for subject in np.unique(subjects)
    }
    with args.input.open("rb") as file:
        input_digest = hashlib.file_digest(file, "sha256").hexdigest()
    summary = {
        "config": config,
        "input_sha256": input_digest,
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "n_subjects": len(per_subject),
        "n_trials": len(labels),
        "balanced_accuracy": balanced_accuracy_score(labels, prediction),
        "accuracy": accuracy_score(labels, prediction),
        "recall_by_class": dict(zip(CLASSES, (matrix.diagonal() / matrix.sum(axis=1)).tolist())),
        "confusion_matrix": matrix.tolist(),
        "balanced_accuracy_by_subject": per_subject,
        "folds": folds,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["subject", "trial", "fold", "label", "prediction"])
        writer.writerows(zip(subjects, trials, fold_id, np.asarray(CLASSES)[labels],
                             np.asarray(CLASSES)[prediction]))
    print(f"Balanced accuracy: {summary['balanced_accuracy']:.2%}")
    print(f"Accuracy: {summary['accuracy']:.2%}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
