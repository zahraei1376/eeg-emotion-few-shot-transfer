"""The fixed SEED-VII source model used by both transfer experiments."""

import hashlib

import numpy as np
import yaml

from src.prototypes import fit_prototypes
from src.seed_vii import CLASSES, load_trials


def read_base_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (config["source_dataset"], config["target_dataset"]) != ("SEED-VII", "SEED-IV"):
        raise ValueError("This protocol is SEED-VII → SEED-IV.")
    names = config["shared_classes"]
    if len(names) != 3 or len(set(names)) != 3 or not set(names).issubset(CLASSES):
        raise ValueError("Pick three distinct shared classes from the SEED-VII subset.")
    return config, np.array([CLASSES.index(name) for name in names])


def fit_source(path, shared_ids):
    features, labels, subjects, _ = load_trials(path)
    train = np.isin(labels, shared_ids)
    scaler, prototypes = fit_prototypes(features[train], labels[train], shared_ids)
    counts = {CLASSES[idx]: int(np.count_nonzero(labels[train] == idx)) for idx in shared_ids}
    return scaler, prototypes, len(np.unique(subjects[train])), counts


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
