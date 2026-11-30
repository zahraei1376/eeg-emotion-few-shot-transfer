"""Add a new emotion to a SEED-VII model using labeled SEED-IV trials."""

import argparse
from pathlib import Path
import sys

import numpy as np
import sklearn
import yaml
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.few_shot import evaluate_person, summarize, write_results
from src.prototypes import nearest_prototype
from src.seed_iv import load_trials as load_seed_iv
from src.seed_vii import CLASSES
from src.transfer import digest, fit_source, read_base_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SEED-VII trial NPZ.")
    parser.add_argument("--target", type=Path, help="SEED-IV NPZ (defaults to the combined source archive).")
    parser.add_argument("--output", type=Path, required=True, help="Directory for results.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    stage3_config = Path(__file__).resolve().parents[1] / "03_cross_dataset_shared_classes/config.yaml"
    parser.add_argument("--base-config", type=Path, default=stage3_config)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base_config, shared_ids = read_base_config(args.base_config)
    if config["novel_class"] not in set(CLASSES).difference(base_config["shared_classes"]):
        parser.error("The novel class must be the class excluded from the source model.")
    novel = CLASSES.index(config["novel_class"])
    scaler, base_prototypes, source_people, counts = fit_source(args.source, shared_ids)
    prototypes = np.empty((len(CLASSES), base_prototypes.shape[1]), dtype=np.float64)
    prototypes[shared_ids] = base_prototypes

    target_path = args.target or args.source
    features, labels, subjects, trials = load_seed_iv(target_path)
    vectors = scaler.transform(features)
    results = []
    for subject in np.unique(subjects):
        person = subjects == subject
        results.extend(evaluate_person(vectors[person], labels[person], trials[person], subject,
                                       prototypes, novel, config["support"]))
    by_budget, change = summarize(results)

    # This control evaluates the same shared trials without adding a novel output class.
    shared = np.isin(labels, shared_ids)
    base_prediction = shared_ids[nearest_prototype(vectors[shared], base_prototypes)]
    shared_control = balanced_accuracy_score(labels[shared], base_prediction)
    summary = {
        "config": config,
        "base_config": base_config,
        "source_input_sha256": digest(args.source),
        "target_input_sha256": digest(target_path),
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "n_source_subjects": source_people,
        "source_train_trials_by_class": counts,
        "n_subjects": len(by_budget["1"]["by_subject"]),
        "n_paired_episodes": len(results) // 2,
        "shared_only_control_balanced_accuracy": shared_control,
        "by_shots": by_budget,
        "change_two_minus_one": change,
    }
    write_results(args.output, summary, results, by_budget)
    print(f"Shared-only control: {shared_control:.2%}")


if __name__ == "__main__":
    main()
