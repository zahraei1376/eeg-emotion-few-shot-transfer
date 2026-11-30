"""Evaluate FACED → SEED-VII and introduce surprise with paired support budgets."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inputs import CLASSES, FEATURES, load_faced, load_seed_shared_cache, prepare_seed
from src.few_shot import evaluate_person, summarize
from src.prototypes import fit_prototypes, nearest_prototype


SHARED = (0, 1, 2)
SUPPORT = {"seed": 2026, "episodes_per_subject": 20}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline(target, vectors, prototypes):
    _, labels, subjects, trials = target
    shared = labels < len(SHARED)
    predictions = nearest_prototype(vectors[shared], prototypes)
    matrix = confusion_matrix(labels[shared], predictions, labels=SHARED)
    recall = matrix.diagonal() / matrix.sum(axis=1)
    average = float(recall.mean())
    metrics = {
        "balanced_accuracy": average, "shared_recall": average, "surprise_recall": None,
        "recall_by_class": dict(zip(CLASSES[:len(SHARED)], recall.tolist())),
        "confusion_matrix": matrix.tolist(), "n_trials": int(shared.sum()),
    }
    rows = [{"subject": subject, "trial": trial, "label": CLASSES[label], "prediction": CLASSES[prediction]}
            for subject, trial, label, prediction in zip(subjects[shared], trials[shared], labels[shared], predictions)]
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True, help="Existing pilot with audited FACED caches.")
    parser.add_argument("--seed-vii", type=Path, help="SEED-VII folder with preprocessed MAT files and metadata.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for this experiment.")
    args = parser.parse_args()
    source, source_audit = load_faced(args.pilot)
    target, target_audit = load_seed_shared_cache(args.pilot)
    if args.seed_vii:
        target, target_audit = prepare_seed(args.seed_vii, args.output, target, target_audit)

    sx, sy, source_people, _ = source
    scaler, prototypes = fit_prototypes(sx, sy, SHARED)
    tx, ty, target_people, trials = target
    target_vectors = scaler.transform(tx)
    zero, baseline_rows = baseline(target, target_vectors, prototypes)
    summary = {
        "source": "FACED", "target": "SEED-VII",
        "status": "full_four_class_experiment" if args.seed_vii else "provisional_shared_classes_only",
        "classes": CLASSES, "source_classes": CLASSES[:len(SHARED)], "features": FEATURES,
        "label_source": "stimulus emotion category in both datasets",
        "n_source_subjects": len(np.unique(source_people)), "n_source_trials": len(sy),
        "n_target_subjects": len(np.unique(target_people)),
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "baseline_without_support": zero,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "baseline_predictions.csv", baseline_rows)
    print(f"Three classes without support: {zero['balanced_accuracy']:.2%}")

    if args.seed_vii:
        novel = len(SHARED)
        four_prototypes = np.empty((len(CLASSES), prototypes.shape[1]), dtype=np.float64)
        four_prototypes[list(SHARED)] = prototypes
        episodes = []
        for person in np.unique(target_people):
            mask = target_people == person
            episodes.extend(evaluate_person(target_vectors[mask], ty[mask], trials[mask], person,
                                            four_prototypes, novel, SUPPORT, classes=CLASSES))
        by_shots, differences = summarize(episodes, classes=CLASSES)
        summary.update(support=SUPPORT, n_paired_episodes=len(episodes) // 2,
                       by_shots=by_shots, change_two_minus_one=differences)
        write_csv(args.output / "episodes.csv", episodes)
        for shots, result in by_shots.items():
            mean = result["mean"]
            print(f"{shots}-shot: overall {mean['balanced_accuracy']:.2%}, "
                  f"shared {mean['shared_recall']:.2%}, surprise {mean['novel_recall']:.2%}")
    else:
        summary["missing_for_full_experiment"] = (
            "SEED-VII EEG_preprocessed MAT files and label/channel workbooks. "
            "The matched pilot archive contains no surprise features."
        )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    audit = {"protocol": FEATURES, "faced": source_audit, "seed_vii": target_audit}
    (args.output / "input_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
