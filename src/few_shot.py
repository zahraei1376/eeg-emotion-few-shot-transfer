"""Shared protocol for paired one-shot and two-shot evaluations."""

import csv
from itertools import permutations
import json

import numpy as np
from sklearn.metrics import confusion_matrix

from src.prototypes import nearest_prototype
from src.seed_vii import CLASSES


def score(labels, predictions, novel, classes=CLASSES):
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(classes)))
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    shared_trials = labels != novel
    return {
        "balanced_accuracy": float(recalls.mean()),
        "shared_recall": float(np.delete(recalls, novel).mean()),
        "novel_recall": float(recalls[novel]),
        "shared_predicted_as_novel": float(np.mean(predictions[shared_trials] == novel)),
        **{f"recall_{name}": float(recalls[i]) for i, name in enumerate(classes)},
    }


def score_support(query_vectors, query_labels, support_vectors, prototypes, novel, classes=CLASSES):
    fitted = prototypes.copy()
    fitted[novel] = support_vectors.mean(axis=0)
    return score(query_labels, nearest_prototype(query_vectors, fitted), novel, classes)


def evaluate_person(vectors, labels, trials, subject, prototypes, novel, support, classes=CLASSES):
    # Reserve both trials in each pair for identical queries in the two budgets.
    results = []
    novel_indices = np.flatnonzero(labels == novel)
    pairs = list(permutations(novel_indices, 2))
    episodes = support["episodes_per_subject"]
    if not 1 <= episodes <= len(pairs):
        raise ValueError(f"Choose between 1 and {len(pairs)} episodes per subject.")
    rng = np.random.default_rng([support["seed"], int(subject)])
    for episode, pair_index in enumerate(rng.choice(len(pairs), episodes, replace=False), 1):
        pair = list(pairs[pair_index])
        query = np.ones(len(labels), dtype=bool)
        query[pair] = False
        for budget in (1, 2):
            support_indices = pair[:budget]
            metrics = score_support(vectors[query], labels[query], vectors[support_indices], prototypes, novel, classes)
            results.append({
                "subject": int(subject),
                "episode": episode,
                "shots": budget,
                "support_trials": " ".join(map(str, trials[support_indices])),
                "reserved_trials": " ".join(map(str, trials[pair])),
                "query_trials": " ".join(map(str, trials[query])),
                **metrics,
            })
    return results


def summarize(results, classes=CLASSES):
    metrics = ["balanced_accuracy", "shared_recall", "novel_recall", "shared_predicted_as_novel"]
    metrics += [f"recall_{name}" for name in classes]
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


def write_results(output, summary, results, by_budget):
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for shots, budget in by_budget.items():
        mean = budget["mean"]
        print(f"{shots}-shot: overall {mean['balanced_accuracy']:.2%}, "
              f"shared {mean['shared_recall']:.2%}, novel {mean['novel_recall']:.2%}")
