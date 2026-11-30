"""Load the SEED-IV portion of the original pilot archive or a fresh extraction."""

import numpy as np


TRIAL_IDS = [100 * session + clip for session in (1, 2, 3) for clip in range(1, 25)]


def load_trials(path):
    with np.load(path, allow_pickle=False) as file:
        # "source" was the old pilot's role for SEED-IV.
        features, labels, subjects, trials = (
            file[f"source_{key}"] for key in ("X", "y", "subject", "trial")
        )
    if features.shape != (1080, 310) or not np.isfinite(features).all():
        raise ValueError("Expected 1,080 finite SEED-IV trials of 310 features each.")
    if any(column.shape != (len(features),) or column.dtype.kind not in "iu"
           for column in (labels, subjects, trials)):
        raise ValueError("Expected one integer label, participant ID and trial ID per row.")
    if set(subjects) != set(range(1, 16)) or set(labels) != {0, 1, 2, 3}:
        raise ValueError("Expected the 15 SEED-IV participants and four class IDs.")
    order = np.lexsort((trials, subjects))
    features, labels, subjects, trials = (column[order] for column in (features, labels, subjects, trials))
    reference_labels = labels[subjects == 1]
    for subject in np.unique(subjects):
        mask = subjects == subject
        if (not np.array_equal(trials[mask], TRIAL_IDS)
                or not np.array_equal(labels[mask], reference_labels)):
            raise ValueError(f"Unexpected trial or label mapping for SEED-IV participant {subject}.")
    for session in (1, 2, 3):
        if np.bincount(reference_labels[trials[subjects == 1] // 100 == session]).tolist() != [6] * 4:
            raise ValueError(f"SEED-IV session {session} must have six trials per class.")
    return features, labels, subjects, trials
