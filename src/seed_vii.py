"""SEED-VII trial loading and participant splits shared by experiments."""

import numpy as np
from sklearn.model_selection import GroupKFold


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


def subject_folds(features, labels, subjects, split):
    splitter = GroupKFold(
        n_splits=split["folds"], shuffle=True, random_state=split["seed"]
    )
    return splitter.split(features, labels, groups=subjects)
