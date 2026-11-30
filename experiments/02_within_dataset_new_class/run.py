"""Introduce a held-out SEED-VII emotion using one or two labeled trials."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import sklearn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.few_shot import evaluate_person, summarize, write_results
from src.prototypes import fit_prototypes
from src.seed_vii import CLASSES, load_trials, subject_folds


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
        scaler, shared_prototypes = fit_prototypes(features[base], labels[base], shared)
        prototypes = np.empty((len(CLASSES), features.shape[1]), dtype=np.float64)
        prototypes[shared] = shared_prototypes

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
            episodes = evaluate_person(vectors, labels[person], trials[person], subject,
                                       prototypes, novel, support)
            results.extend({"fold": fold, **episode} for episode in episodes)
    return results, folds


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
    write_results(args.output, summary, results, by_budget)


if __name__ == "__main__":
    main()
