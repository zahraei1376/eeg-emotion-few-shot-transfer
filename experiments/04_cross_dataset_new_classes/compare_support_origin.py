"""Compare self and other-person support on the exact Stage 4 query trials."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.few_shot import score_support, summarize
from src.seed_iv import load_trials as load_seed_iv
from src.seed_vii import CLASSES
from src.transfer import digest, fit_source


def read_stage4(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    episodes = defaultdict(dict)
    with (folder / "episodes.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            key = int(row["subject"]), int(row["episode"])
            shots = int(row["shots"])
            if shots in episodes[key]:
                raise ValueError(f"Repeated Stage 4 row for episode {key}, budget {shots}.")
            episodes[key][shots] = row
    if len(episodes) != summary["n_paired_episodes"]:
        raise ValueError("Stage 4 summary and episode file disagree.")
    return summary, episodes


def ids(text):
    return tuple(map(int, text.split()))


def choose_donor(subject, reserved, novel, available, use_counts, rng):
    eligible = [
        person for person, records in available.items()
        if person != subject and all(records.get(trial) == novel for trial in reserved)
    ]
    if not eligible:
        return None
    least_used = min(use_counts[person] for person in eligible)
    return int(rng.choice([person for person in eligible if use_counts[person] == least_used]))


def compare(episodes, config, prototypes, novel, vectors, labels, subjects, trials, donor_seed):
    available = defaultdict(dict)
    row_index = {}
    for index, (subject, trial, label) in enumerate(zip(subjects, trials, labels)):
        available[int(subject)][int(trial)] = int(label)
        row_index[int(subject), int(trial)] = index

    results, skipped = [], []
    donor_counts = defaultdict(Counter)
    rng_by_subject = {
        subject: np.random.default_rng([donor_seed, subject]) for subject in available
    }
    expected_episodes = {
        (subject, episode)
        for subject in available
        for episode in range(1, config["support"]["episodes_per_subject"] + 1)
    }
    if set(episodes) != expected_episodes:
        raise ValueError("Stage 4 rows do not cover the configured participants and episodes.")

    for (subject, episode), budgets in sorted(episodes.items()):
        if set(budgets) != {1, 2}:
            raise ValueError(f"Missing paired budgets for participant {subject}, episode {episode}.")
        one, two = budgets[1], budgets[2]
        reserved = ids(two["reserved_trials"])
        query = ids(two["query_trials"])
        if (len(reserved) != 2 or len(set(reserved)) != 2
                or len(query) != len(set(query))
                or set(query) != set(available[subject]).difference(reserved)
                or ids(one["reserved_trials"]) != reserved or ids(one["query_trials"]) != query
                or ids(one["support_trials"]) != reserved[:1] or ids(two["support_trials"]) != reserved
                or any(available[subject].get(trial) != novel for trial in reserved)):
            raise ValueError(f"Invalid original split for participant {subject}, episode {episode}.")

        # Donor selection uses only the reserved stimulus IDs and other people's labels.
        donor = choose_donor(subject, reserved, novel, available,
                             donor_counts[subject], rng_by_subject[subject])
        if donor is None:
            skipped.append({"subject": subject, "episode": episode, "class": CLASSES[novel],
                            "reserved_trials": list(reserved), "missing_budgets": [1, 2],
                            "reason": "No other participant has both matched labeled trials."})
            continue
        donor_counts[subject][donor] += 1

        query_rows = [row_index[subject, trial] for trial in query]
        for shots in (1, 2):
            support_ids = reserved[:shots]
            for origin, support_subject in (("self", subject), ("other", donor)):
                support_rows = [row_index[support_subject, trial] for trial in support_ids]
                metrics = score_support(vectors[query_rows], labels[query_rows],
                                        vectors[support_rows], prototypes, novel)
                if origin == "self" and any(value != float(budgets[shots][key])
                                            for key, value in metrics.items()):
                    raise ValueError(f"Stage 4 self scores changed for participant {subject}, episode {episode}.")
                results.append({
                    "subject": subject, "episode": episode, "shots": shots,
                    "support_origin": origin, "support_subject": support_subject,
                    "support_trials": budgets[shots]["support_trials"],
                    "query_trials": budgets[shots]["query_trials"], **metrics,
                })
    return results, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Same SEED-VII NPZ as Stage 4.")
    parser.add_argument("--target", type=Path, help="SEED-IV NPZ (defaults to combined archive).")
    parser.add_argument("--stage4-output", type=Path, required=True, help="Original summary.json and episodes.csv directory.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--donor-seed", type=int, default=2026)
    args = parser.parse_args()
    original, episodes = read_stage4(args.stage4_output)
    target = args.target or args.source
    if (digest(args.source) != original["source_input_sha256"]
            or digest(target) != original["target_input_sha256"]):
        parser.error("Use the same source and target NPZ files as in the original Stage 4 run.")
    config = original["config"]
    novel = CLASSES.index(config["novel_class"])
    shared = [CLASSES.index(name) for name in original["base_config"]["shared_classes"]]
    if set(shared) != set(range(len(CLASSES))).difference({novel}):
        parser.error("Unexpected shared and novel class mapping.")
    scaler, base, n_source_people, counts = fit_source(args.source, shared)
    if counts != original["source_train_trials_by_class"] or n_source_people != original["n_source_subjects"]:
        raise ValueError("Stage 4 source training counts changed.")
    prototypes = np.empty((len(CLASSES), base.shape[1]), dtype=np.float64)
    prototypes[shared] = base
    features, labels, subjects, trials = load_seed_iv(target)
    results, skipped = compare(episodes, config, prototypes, novel, scaler.transform(features),
                               labels, subjects, trials, args.donor_seed)
    by_origin = {}
    for origin in ("self", "other"):
        rows = [row for row in results if row["support_origin"] == origin]
        if rows:
            by_origin[origin], _ = summarize(rows)
    # JSON object keys for participant IDs are stored as strings.
    if results and not skipped and json.loads(json.dumps(by_origin["self"])) != original["by_shots"]:
        raise ValueError("Aggregated self-support results differ from the original Stage 4 run.")
    differences = {}
    if by_origin:
        for shots in ("1", "2"):
            own = by_origin["self"][shots]["mean"]
            other = by_origin["other"][shots]["mean"]
            differences[shots] = {metric: other[metric] - value for metric, value in own.items()}
    summary = {
        "stage4_config": config,
        "base_config": original["base_config"],
        "source_input_sha256": original["source_input_sha256"],
        "target_input_sha256": original["target_input_sha256"],
        "original_episodes_sha256": digest(args.stage4_output / "episodes.csv"),
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "donor_seed": args.donor_seed,
        "n_matched_subjects": len({row["subject"] for row in results}),
        "n_matched_episodes": len(results) // 4,
        "skipped_episodes": skipped,
        "by_support_origin": by_origin,
        "other_minus_self": differences,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    fields = ["subject", "episode", "shots", "support_origin",
              "support_subject", "support_trials", "query_trials"]
    fields += list(original["by_shots"]["1"]["mean"])
    with (args.output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    for origin, budgets in by_origin.items():
        for shots, item in budgets.items():
            mean = item["mean"]
            print(f"{origin} {shots}-shot: overall {mean['balanced_accuracy']:.2%}, "
                  f"shared {mean['shared_recall']:.2%}, novel {mean['novel_recall']:.2%}, "
                  f"shared predicted as novel {mean['shared_predicted_as_novel']:.2%}")
    print(f"Matched {summary['n_matched_episodes']} episodes; skipped {len(skipped)}.")


if __name__ == "__main__":
    main()
