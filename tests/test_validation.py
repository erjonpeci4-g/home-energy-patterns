"""Tests for the validation layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import external as ex
from src.validation import internal as iv
from src.validation import stability as st


# ---------------------------------------------------------------------------
# Internal metrics
# ---------------------------------------------------------------------------

def _two_blobs(n: int = 60, separation: float = 10.0, seed: int = 0):
    """Two well-separated Gaussian blobs with known labels."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, size=(n, 5))
    b = rng.normal(separation, 1, size=(n, 5))
    return np.vstack([a, b]), np.array([0] * n + [1] * n)


def test_internal_metrics_recognise_well_separated_clusters():
    space, labels = _two_blobs()
    metrics = iv.internal_metrics(space, labels)
    assert metrics["silhouette"] > 0.8
    assert metrics["davies_bouldin"] < 0.5
    assert metrics["n_clusters"] == 2


def test_internal_metrics_return_nan_for_a_single_cluster():
    """NaN, not 0.0: zero is a legitimate silhouette meaning 'on the boundary',
    and conflating it with 'undefined' would misreport a degenerate solution.
    """
    space, _ = _two_blobs()
    metrics = iv.internal_metrics(space, np.zeros(len(space), dtype=int))
    assert np.isnan(metrics["silhouette"])
    assert np.isnan(metrics["davies_bouldin"])


# ---------------------------------------------------------------------------
# The DBSCAN three-number rule (Section 3.3)
# ---------------------------------------------------------------------------

def test_dbscan_three_numbers_reports_all_three():
    space, labels = _two_blobs()
    labels = labels.copy()
    labels[:10] = -1                       # mark 10 points as noise
    result = iv.dbscan_three_numbers(space, labels)
    for key in ("silhouette_excluding_noise", "coverage_pct",
                "silhouette_noise_as_cluster", "noise_pct"):
        assert key in result


def test_excluding_noise_inflates_the_silhouette():
    """The core reason the rule exists."""
    space, labels = _two_blobs(n=60, separation=10.0)
    rng = np.random.default_rng(1)
    between = rng.normal(5.0, 0.5, size=(30, 5))     # midway, genuinely ambiguous
    space = np.vstack([space, between])
    labels = np.concatenate([labels, np.full(30, -1)])

    result = iv.dbscan_three_numbers(space, labels)
    assert result["silhouette_excluding_noise"] > result["silhouette_noise_as_cluster"]
    assert result["coverage_pct"] == pytest.approx(100 * 120 / 150)


def test_coverage_is_100_when_there_is_no_noise():
    space, labels = _two_blobs()
    result = iv.dbscan_three_numbers(space, labels)
    assert result["coverage_pct"] == 100.0
    assert result["n_noise"] == 0


# ---------------------------------------------------------------------------
# Cluster size balance
# ---------------------------------------------------------------------------

def test_size_entropy_is_one_for_perfectly_balanced_clusters():
    labels = np.array([0] * 50 + [1] * 50 + [2] * 50)
    assert iv.cluster_size_balance(labels)["size_entropy_normalised"] == pytest.approx(1.0)


def test_size_entropy_is_low_when_one_cluster_dominates():
    labels = np.array([0] * 970 + [1] * 20 + [2] * 10)
    balance = iv.cluster_size_balance(labels)
    assert balance["size_entropy_normalised"] < 0.3
    assert balance["largest_cluster_pct"] == pytest.approx(97.0)


def test_size_balance_ignores_noise_points():
    labels = np.array([-1] * 100 + [0] * 50 + [1] * 50)
    assert iv.cluster_size_balance(labels)["n_clusters"] == 2


# ---------------------------------------------------------------------------
# Circular peak spread
# ---------------------------------------------------------------------------

def test_peak_spread_is_small_for_peaks_straddling_midnight():
    """The reason circular SD is used instead of ordinary SD."""
    profiles = np.zeros((3, 48))
    for row, slot in enumerate([47, 0, 1]):
        profiles[row, slot] = 1.0
    spread = iv.peak_hour_spread(profiles, np.zeros(3, dtype=int))
    assert spread.loc[0, "circular_sd_slots"] < 3.0
    assert np.std([47, 0, 1]) > 20        # what the naive computation would give


def test_peak_spread_is_large_for_dispersed_peaks():
    profiles = np.zeros((4, 48))
    for row, slot in enumerate([0, 12, 24, 36]):
        profiles[row, slot] = 1.0
    spread = iv.peak_hour_spread(profiles, np.zeros(4, dtype=int))
    assert spread.loc[0, "circular_sd_slots"] > 5.0


# ---------------------------------------------------------------------------
# Shape-Based Distance
# ---------------------------------------------------------------------------

def test_sbd_matrix_is_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(3)
    series = rng.normal(size=(12, 48))
    series = (series - series.mean(axis=1, keepdims=True)) / series.std(axis=1, keepdims=True)
    distances = iv.shape_based_distance_matrix(series)
    np.testing.assert_allclose(distances, distances.T, atol=1e-6)
    np.testing.assert_allclose(np.diag(distances), 0.0, atol=1e-6)


def test_sbd_is_near_zero_for_a_shifted_copy():
    """Shift invariance, the defining property of SBD."""
    base = np.sin(np.linspace(0, 2 * np.pi, 48))
    shifted = np.roll(base, 6)
    series = np.vstack([base, shifted])
    series = (series - series.mean(axis=1, keepdims=True)) / series.std(axis=1, keepdims=True)

    distances = iv.shape_based_distance_matrix(series)
    euclidean = float(np.linalg.norm(series[0] - series[1]))

    # Not exactly zero: SBD uses *linear* cross-correlation, so the six samples
    # that np.roll wraps around the end do not find partners, and the maximum
    # achievable correlation is slightly below 1. The point of the test is the
    # two-order-of-magnitude gap between the metrics, not an exact zero.
    assert distances[0, 1] < 0.05
    assert euclidean > 5.0
    assert euclidean / max(distances[0, 1], 1e-9) > 100


# ---------------------------------------------------------------------------
# External validation
# ---------------------------------------------------------------------------

def test_correspondence_is_one_for_identical_partitions():
    labels = np.array([0, 0, 1, 1, 2, 2])
    metrics = ex.correspondence_metrics(labels, labels)
    assert metrics["ari"] == pytest.approx(1.0)
    assert metrics["nmi"] == pytest.approx(1.0)


def test_correspondence_is_near_zero_for_independent_labellings():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 5, size=2000)
    groups = rng.integers(0, 3, size=2000)
    metrics = ex.correspondence_metrics(labels, groups)
    assert abs(metrics["ari"]) < 0.02
    assert abs(metrics["ami"]) < 0.02


def test_cramers_v_is_zero_under_independence():
    table = pd.DataFrame([[100, 100], [100, 100]])
    assert ex.chi_square_and_cramers_v(table)["cramers_v"] == pytest.approx(0.0, abs=1e-9)


def test_cramers_v_is_near_one_for_perfect_association():
    """Perfect association gives V just below 1.0 on a 2x2 table, not exactly 1.0."""
    table = pd.DataFrame([[100, 0], [0, 100]])
    assert ex.chi_square_and_cramers_v(table)["cramers_v"] == pytest.approx(0.99, abs=1e-6)


def test_cramers_v_is_one_on_a_larger_perfectly_associated_table():
    """With no continuity correction (3x3), perfect association gives exactly 1.0."""
    table = pd.DataFrame([[100, 0, 0], [0, 100, 0], [0, 0, 100]])
    assert ex.chi_square_and_cramers_v(table)["cramers_v"] == pytest.approx(1.0, abs=1e-9)


def test_lift_is_one_when_composition_matches_the_base_rate():
    """No enrichment must read as exactly 1.0, since that is the reference line
    on every lift figure and in every recommendation threshold.
    """
    table = pd.DataFrame([[50, 50], [50, 50]], columns=["A", "B"])
    lift = ex.lift_table(table)
    assert lift["lift_A"].iloc[0] == pytest.approx(1.0)
    assert lift["lift_B"].iloc[0] == pytest.approx(1.0)


def test_lift_detects_enrichment():
    table = pd.DataFrame([[90, 10], [10, 90]], columns=["A", "B"])
    lift = ex.lift_table(table)
    assert lift["lift_A"].iloc[0] == pytest.approx(1.8)


def test_permutation_p_value_is_never_zero(config):
    """The +1 correction. A finite permutation test cannot licence p = 0."""
    rng = np.random.default_rng(9)
    labels = rng.integers(0, 3, size=300)
    groups = labels.copy()                      # perfect association
    small = config.with_override("external_validation.permutation_n", 50)
    _, summary = ex.permutation_null(labels, groups, small)
    assert summary["ari"]["empirical_p"] > 0
    assert summary["ari"]["empirical_p"] == pytest.approx(1 / 51)


def test_permutation_null_centres_near_zero_for_ari(config):
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 4, size=500)
    groups = rng.integers(0, 3, size=500)
    small = config.with_override("external_validation.permutation_n", 100)
    nulls, summary = ex.permutation_null(labels, groups, small)
    assert abs(summary["ari"]["null_mean"]) < 0.01
    assert len(nulls["ari"]) == 100


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------

def test_jaccard_basic_cases():
    assert st.jaccard({1, 2, 3}, {1, 2, 3}) == pytest.approx(1.0)
    assert st.jaccard({1, 2}, {3, 4}) == pytest.approx(0.0)
    assert st.jaccard({1, 2, 3}, {2, 3, 4}) == pytest.approx(0.5)
    assert st.jaccard(set(), set()) == 0.0        # must not raise


def test_align_labels_recovers_a_permuted_labelling():
    """Cluster ids are arbitrary; the same partition can be labelled any way."""
    reference = np.array([0, 0, 1, 1, 2, 2])
    permuted = np.array([2, 2, 0, 0, 1, 1])
    np.testing.assert_array_equal(st.align_labels(reference, permuted), reference)


def test_temporal_persistence_is_total_for_identical_labellings():
    labels = np.array([0, 1, 2, 0, 1, 2])
    result = st.temporal_persistence(labels, labels)
    assert result["ari_between_halves"] == pytest.approx(1.0)
    assert result["pct_same_cluster_after_alignment"] == pytest.approx(100.0)


def test_seed_sensitivity_reports_mean_and_minimum(config):
    """Stage 10.2. The minimum matters as much as the mean: a mean of 0.85 with a
    minimum of 0.30 means one seed in twenty finds a materially different
    partition, which the mean alone conceals.
    """
    from src.clustering.kmeans import fit_kmeans

    space, _ = _two_blobs(n=60, separation=12.0)
    small = config.with_override("seeds.stability_seeds_n", 4)

    def refit(matrix, k, seed=None):
        _, labels, _ = fit_kmeans(matrix, k, small, seed=seed, n_init=5)
        return labels

    pairs, summary = st.seed_sensitivity(space, refit, small, k=2)
    assert summary["n_seeds"] == 4
    assert summary["n_pairs"] == 6                     # 4 choose 2
    assert len(pairs) == 6
    for key in ("mean_pairwise_ari", "min_pairwise_ari", "max_pairwise_ari"):
        assert key in summary
    # Well-separated blobs must be seed-invariant.
    assert summary["min_pairwise_ari"] == pytest.approx(1.0)


def test_compare_to_primary_returns_a_robustness_row(config):
    space, labels = _two_blobs(n=40)
    row = st.compare_to_primary(labels, labels, "PRIMARY (reference)", space)
    assert row["ari_vs_primary"] == pytest.approx(1.0)
    assert row["n_clusters"] == 2
    assert row["n_households"] == 80
    assert "silhouette" in row


def test_compare_to_primary_detects_a_different_partition(config):
    space, labels = _two_blobs(n=40)
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(labels)
    row = st.compare_to_primary(labels, shuffled, "shuffled", space)
    assert row["ari_vs_primary"] < 0.1


def test_bootstrap_stability_is_high_for_well_separated_clusters(config):
    """A genuinely separated structure must survive resampling."""
    from src.clustering.kmeans import fit_kmeans

    space, labels = _two_blobs(n=100, separation=12.0)
    small = config.with_override("stability.bootstrap_n", 10)

    def refit(matrix, k):
        _, fitted, _ = fit_kmeans(matrix, k, small, n_init=5)
        return fitted

    result = st.bootstrap_stability(space, labels, refit, small, k=2)
    assert (result["mean_jaccard"] > 0.9).all()
    assert (result["verdict"] == "stable").all()
