"""Prototype classifier primitives for stages 2–4."""

import numpy as np
from sklearn.preprocessing import StandardScaler


def fit_prototypes(features, labels, class_ids):
    """Fit scaling and class means on an already filtered training set."""
    scaler = StandardScaler().fit(features)
    vectors = scaler.transform(features)
    means = np.stack([vectors[labels == label].mean(axis=0) for label in class_ids])
    return scaler, means


def nearest_prototype(vectors, prototypes):
    """Return the position of the nearest class mean for each trial."""
    distances = ((vectors[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=2)
    return distances.argmin(axis=1)
