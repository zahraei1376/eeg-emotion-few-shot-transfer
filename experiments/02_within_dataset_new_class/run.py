"""Introduce a held-out SEED-VII emotion using one or two labeled trials."""

import argparse
import csv
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
import yaml
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.seed_vii import CLASSES, load_trials, subject_folds


def score(labels, predictions, novel):
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(CLASSES)))
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    shared_trials = labels != novel
    return {
        "balanced_accuracy": float(recalls.mean()),
        "shared_recall": float(np.delete(recalls, novel).mean()),
        "novel_recall": float(recalls[novel]),
        "shared_predicted_as_novel": float(np.mean(predictions[shared_trials] == novel)),
        **{f"recall_{name}": float(recalls[i]) for i, name in enumerate(CLASSES)},
    }


def evaluate(features, labels, subjects, trials, config):
    novel = CLASSES.index(config["novel_class"])
    shared = [i for i in range(len(CLASSES)) if i != novel]
    support = config["support"]
    results, folds = [], []
    for fold, (train, test) in enumerate(
        subject_folds(features, labels, subjects, config["split"]), 1
    ):
        # Novel trials are excluded before any parameters are fitted.
        base = train[labels[train] != novel]
        scaler = StandardScaler().fit(features[base])
        base_vectors = scaler.transform(features[base])
        prototypes = np.empty((len(CLASSES), features.shape[1]), dtype=np.float64)
        for label in shared:
            prototypes[label] = base_vectors[labels[base] == label].mean(axis=0)

        test_subjects = np.unique(subjects[test])
        folds.append({
            "fold": fold,
            "base_subjects": np.unique(subjects[base]).tolist(),
            "test_subjects": test_subjects.tolist(),
            "base_trials_by_class": {
                CLASSES[label]: int(np.count_nonzero(labels[base] == label))
                for label in range(len(CLASSES))
            },
        })
        for subject in test_subjects:
            person = test[subjects[test] == subject]
            vectors = scaler.transform(features[person])
            novel_indices = np.flatnonzero(labels[person] == novel)
            pairs = list(permutations(novel_indices, 2))
            episodes = support["episodes_per_subject"]
            if not 1 <= episodes <= len(pairs):
                raise ValueError(f"Choose between 1 and {len(pairs)} episodes per subject.")
            rng = np.random.default_rng([support["seed"], int(subject)])
            for episode, pair_index in enumerate(rng.choice(len(pairs), episodes, replace=False), 1):
                pair = list(pairs[pair_index])
                # Reserve both trials so the paired budgets get exactly the same query.
                query = np.ones(len(person), dtype=bool)
                query[pair] = False
                for budget in (1, 2):
                    support_indices = pair[:budget]
                    prototypes[novel] = vectors[support_indices].mean(axis=0)
                    distance = ((vectors[query, None, :] - prototypes[None, :, :]) ** 2).sum(axis=2)
                    predictions = distance.argmin(axis=1)
                    results.append({
                        "fold": fold,
                        "subject": int(subject),
                        "episode": episode,
                        "shots": budget,
                        "support_trials": " ".join(map(str, trials[person[support_indices]])),
                        "reserved_trials": " ".join(map(str, trials[person[pair]])),
                        "query_trials": " ".join(map(str, trials[person[query]])),
                        **score(labels[person[query]], predictions, novel),
                    })
    return results, folds


def summarize(results):
    metrics = ["balanced_accuracy", "shared_recall", "novel_recall", "shared_predicted_as_novel"]
    metrics += [f"recall_{name}" for name in CLASSES]
    participants = sorted({row["subject"] for row in results})
    by_budget = {}
    for budget in (1, 2):
        by_subject = {}
        for subject in participants:
            group = [row for row in results if row["shots"] == budget and row["subject"] == subject]
            by_subject[subject] = {metric: float(np.mean([row[metric] for row in group])) for metric in metrics}
        by_budget[str(budget)] = {
            "mean": {metric: float(np.mean([row[metric] for row in by_subject.values()])) for metric in metrics},
            "by_subject": by_subject,
        }
    change = {metric: by_budget["2"]["mean"][metric] - by_budget["1"]["mean"][metric] for metric in metrics}
    return by_budget, change


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Same SEED-VII NPZ as Stage 1.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for results.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["dataset"] != "SEED-VII" or config["novel_class"] not in CLASSES:
        parser.error("Choose a SEED-VII emotion from the Stage 1 subset.")

    results, folds = evaluate(*load_trials(args.input), config)
    by_budget, change = summarize(results)
    with args.input.open("rb") as file:
        input_digest = hashlib.file_digest(file, "sha256").hexdigest()
    summary = {
        "config": config,
        "input_sha256": input_digest,
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "folds": folds,
        "n_subjects": len(by_budget["1"]["by_subject"]),
        "n_paired_episodes": len(results) // 2,
        "by_shots": by_budget,
        "change_two_minus_one": change,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for shots, budget in by_budget.items():
        mean = budget["mean"]
        print(f"{shots}-shot: overall {mean['balanced_accuracy']:.2%}, "
              f"shared {mean['shared_recall']:.2%}, novel {mean['novel_recall']:.2%}")


if __name__ == "__main__":
    main()
