"""Determinism: the same seed must produce identical labels."""

from __future__ import annotations

import numpy as np
import pytest

from src.clustering import kmeans as km
from src.clustering.selection import detect_knee, fit_pca
from src.features import preprocess as pp
from src.utils.seeds import rng, set_global_seeds


@pytest.fixture
def sample_matrix() -> np.ndarray:
    """A fixed synthetic matrix with genuine cluster structure."""
    generator = np.random.default_rng(12345)
    centres = generator.random((4, 48))
    blocks = [centres[i] + generator.normal(0, 0.05, size=(50, 48)) for i in range(4)]
    return np.vstack(blocks)


def test_kmeans_labels_identical_across_runs_with_the_same_seed(sample_matrix, config):
    _, first, _ = km.fit_kmeans(sample_matrix, 4, config, seed=42)
    _, second, _ = km.fit_kmeans(sample_matrix, 4, config, seed=42)
    np.testing.assert_array_equal(first, second)


def test_kmeans_inertia_identical_across_runs(sample_matrix, config):
    _, _, first = km.fit_kmeans(sample_matrix, 4, config, seed=42)
    _, _, second = km.fit_kmeans(sample_matrix, 4, config, seed=42)
    assert first["inertia"] == second["inertia"]


def test_kmeans_is_reproducible_after_reseeding_globally(sample_matrix, config):
    """Global reseeding must not disturb an explicitly seeded estimator."""
    set_global_seeds(42)
    _, first, _ = km.fit_kmeans(sample_matrix, 4, config, seed=7)
    _ = np.random.random(1000)                 # perturb the global state
    set_global_seeds(999)
    _, second, _ = km.fit_kmeans(sample_matrix, 4, config, seed=7)
    np.testing.assert_array_equal(first, second)


def test_pca_is_deterministic(sample_matrix, config):
    import pandas as pd

    frame = pd.DataFrame(sample_matrix, index=pd.Index(
        [f"H{i}" for i in range(len(sample_matrix))], name="LCLid"))
    _, first_scores, first_explained = fit_pca(frame, config)
    _, second_scores, second_explained = fit_pca(frame, config)
    np.testing.assert_allclose(first_scores, second_scores)
    np.testing.assert_allclose(first_explained, second_explained)


def test_explicit_generator_is_reproducible():
    assert np.array_equal(rng(42).random(10), rng(42).random(10))
    assert not np.array_equal(rng(42).random(10), rng(43).random(10))


def test_normalisation_is_deterministic(sample_matrix):
    first, first_flags = pp.minmax_normalise(sample_matrix)
    second, second_flags = pp.minmax_normalise(sample_matrix)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first_flags, second_flags)


def test_knee_detection_is_deterministic():
    ks = np.arange(2, 16)
    inertia = 1000 / ks + np.linspace(0, 1, len(ks))
    assert detect_knee(ks, inertia) == detect_knee(ks, inertia)


def test_bootstrap_resampling_is_reproducible(config):
    """Two stability runs with the same config must draw identical resamples."""
    from src.clustering.kmeans import fit_kmeans
    from src.validation.stability import bootstrap_stability

    generator = np.random.default_rng(3)
    space = np.vstack([generator.normal(0, 1, (40, 4)), generator.normal(8, 1, (40, 4))])
    labels = np.array([0] * 40 + [1] * 40)
    small = config.with_override("stability.bootstrap_n", 5)

    def refit(matrix, k):
        _, fitted, _ = fit_kmeans(matrix, k, small, n_init=3)
        return fitted

    first = bootstrap_stability(space, labels, refit, small, k=2)
    second = bootstrap_stability(space, labels, refit, small, k=2)
    np.testing.assert_allclose(first["mean_jaccard"], second["mean_jaccard"])
