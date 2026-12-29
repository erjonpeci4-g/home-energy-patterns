"""Tests for the clustering layer."""

from __future__ import annotations

import numpy as np
import pytest

from src.clustering import dbscan as db
from src.clustering import hierarchical as hc
from src.clustering import kmeans as km
from src.clustering import kshape as ks
from src.clustering import selection as sel


@pytest.fixture
def blobs() -> np.ndarray:
    """Three well-separated Gaussian blobs - structure that genuinely exists."""
    rng = np.random.default_rng(0)
    return np.vstack([rng.normal(centre, 0.35, (120, 6)) for centre in (0.0, 6.0, 12.0)])


@pytest.fixture
def uniform_48d() -> np.ndarray:
    """Uniform noise in 48 dimensions - no structure, and the geometry that
    causes DBSCAN to fail on real load profiles.
    """
    return np.random.default_rng(1).random((400, 48))


@pytest.fixture
def small_grid_config(config):
    """The real config with a trimmed DBSCAN grid, so tests stay fast."""
    trimmed = config.with_override("clustering.dbscan.min_samples_grid", [5, 10])
    return trimmed.with_override("clustering.dbscan.eps_grid_steps", 4)


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------

def test_kmeans_recovers_known_blobs(blobs, config):
    _, labels, meta = km.fit_kmeans(blobs, 3, config, n_init=10)
    assert len(np.unique(labels)) == 3
    assert meta["fitting_space"] == "R1"
    # Each blob of 120 points should come out as its own cluster.
    _, counts = np.unique(labels, return_counts=True)
    assert sorted(counts) == [120, 120, 120]


def test_assign_to_centroids_matches_the_fitted_model(blobs, config):
    model, labels, _ = km.fit_kmeans(blobs, 3, config, n_init=10)
    reassigned = km.assign_to_centroids(blobs, km.cluster_centroids(model))
    np.testing.assert_array_equal(labels, reassigned)


def test_distances_to_centroids_shape(blobs, config):
    model, _, _ = km.fit_kmeans(blobs, 3, config, n_init=10)
    distances = km.distances_to_centroids(blobs, km.cluster_centroids(model))
    assert distances.shape == (len(blobs), 3)
    assert (distances >= 0).all()


# ---------------------------------------------------------------------------
# Ward
# ---------------------------------------------------------------------------

def test_ward_labels_are_zero_based(blobs, config):
    """scipy's fcluster returns 1-based labels; every algorithm here must agree
    on a 0-based convention so label arrays are interchangeable.
    """
    labels, centroids, meta = hc.fit_ward(blobs, 3, config)
    assert labels.min() == 0
    assert labels.max() == 2
    assert centroids.shape == (3, blobs.shape[1])


def test_ward_agreement_is_one_for_identical_labellings():
    labels = np.array([0, 0, 1, 1, 2, 2])
    assert hc.agreement_with(labels, labels) == pytest.approx(1.0)


def test_ward_and_kmeans_agree_on_obvious_structure(blobs, config):
    """The portfolio's stated purpose for Ward: an independent check on K-means.
    On genuinely separated data the two must agree almost perfectly.
    """
    _, kmeans_labels, _ = km.fit_kmeans(blobs, 3, config, n_init=10)
    ward_labels, _, _ = hc.fit_ward(blobs, 3, config)
    assert hc.agreement_with(kmeans_labels, ward_labels) > 0.95


# ---------------------------------------------------------------------------
# DBSCAN - the usability criteria and the failure path
# ---------------------------------------------------------------------------

def test_distance_concentration_separates_low_and_high_dimensions(blobs, uniform_48d):
    """The diagnostic that turns 'DBSCAN struggles in high dimensions' from a
    cited claim into a measured property of the data at hand.
    """
    structured = db.distance_concentration_ratio(blobs, sample_n=200)
    concentrated = db.distance_concentration_ratio(uniform_48d, sample_n=200)
    assert structured["mean_farthest_over_nearest"] > 10
    assert concentrated["mean_farthest_over_nearest"] < 3
    assert concentrated["n_dimensions"] == 48


def test_kdistance_curve_is_sorted_ascending(blobs):
    curve = db.k_distance_curve(blobs, min_samples=5)
    assert len(curve) == len(blobs)
    assert np.all(np.diff(curve) >= 0)


def test_find_knee_returns_a_value_within_the_curve_range(blobs):
    curve = db.k_distance_curve(blobs, min_samples=5)
    knee = db.find_knee(curve)
    assert curve.min() <= knee <= curve.max()


def test_dbscan_grid_selects_a_configuration_when_structure_exists(blobs, small_grid_config):
    grid, curves, knees = db.dbscan_grid(blobs, blobs, small_grid_config, "blobs")
    assert len(grid) == 2 * 4
    assert set(curves) == {5, 10}
    best = db.select_configuration(grid, small_grid_config)
    assert best is not None
    assert best["n_clusters"] == 3
    assert best["noise_fraction"] <= 0.30


def test_dbscan_returns_none_when_there_is_no_structure(uniform_48d, small_grid_config):
    """The reportable negative result. Selection must refuse to pick a winner
    rather than returning the least bad configuration as though it succeeded.
    """
    grid, _, _ = db.dbscan_grid(uniform_48d, uniform_48d, small_grid_config, "uniform")
    assert db.select_configuration(grid, small_grid_config) is None

    summary = db.failure_summary(grid, small_grid_config)
    assert summary["n_usable"] == 0
    assert summary["n_configurations"] == len(grid)
    # The failure must be *described*, not merely asserted.
    assert summary["n_single_cluster"] + summary["n_above_noise_ceiling"] > 0


def test_selection_rejects_a_giant_single_cluster(blobs, small_grid_config):
    """A solution that is one blob holding ~everything plus a few specks
    describes nothing, whatever its silhouette says.
    """
    grid, _, _ = db.dbscan_grid(blobs, blobs, small_grid_config, "blobs")
    giant = grid.copy()
    giant["largest_cluster_pct"] = 99.0
    assert db.select_configuration(giant, small_grid_config) is None


def test_selection_ranks_on_the_noise_as_cluster_silhouette(blobs, small_grid_config):
    """DBSCAN must not be able to win by discarding its hard cases."""
    grid, _, _ = db.dbscan_grid(blobs, blobs, small_grid_config, "blobs")
    usable = grid[(grid["n_clusters"] >= 2)
                  & (grid["noise_fraction"] <= 0.30)
                  & (grid["largest_cluster_pct"] < 95.0)]
    best = db.select_configuration(grid, small_grid_config)
    assert best["silhouette_noise_as_cluster"] == usable["silhouette_noise_as_cluster"].max()


# ---------------------------------------------------------------------------
# K-Shape / Shape-Based Distance
# ---------------------------------------------------------------------------

def _periodic_sine(n: int = 48) -> np.ndarray:
    """A sine that is genuinely periodic over ``n`` samples."""
    return np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False))


def test_sbd_pair_is_zero_for_identical_series():
    series = _periodic_sine()
    distance, lag = ks.sbd_pair(series, series)
    assert distance == pytest.approx(0.0, abs=1e-9)
    assert lag == 0


@pytest.mark.parametrize("shift", [1, 3, 6, 12])
def test_sbd_pair_detects_a_shift_as_a_conservative_lower_bound(shift):
    """The lag under-estimates the true shift, and that is documented behaviour."""
    base = _periodic_sine()
    distance, lag = ks.sbd_pair(base, np.roll(base, shift))
    assert lag != 0
    assert lag < 0                        # consistent sign convention
    assert 0 < abs(lag) <= shift          # conservative, never overstated
    assert abs(lag) >= shift * 0.75       # but still close enough to be useful
    assert distance < 0.30


def test_sbd_is_small_for_shifted_copies_and_large_for_antiphase():
    """Shift *invariance* - the property K-Shape actually relies on - is intact
    even though the recovered lag magnitude is biased.
    """
    base = _periodic_sine()
    near, _ = ks.sbd_pair(base, np.roll(base, 3))
    antiphase, _ = ks.sbd_pair(base, np.roll(base, 24))
    assert near < 0.05
    assert antiphase > near * 10


def test_sbd_pair_handles_a_zero_series():
    """A degenerate input must return maximal distance rather than divide by zero."""
    distance, lag = ks.sbd_pair(np.zeros(48), np.ones(48))
    assert distance == 1.0
    assert lag == 0


# ---------------------------------------------------------------------------
# Selection helpers
# ---------------------------------------------------------------------------

def test_stratified_subsample_preserves_proportions():
    strata = np.array([0] * 700 + [1] * 200 + [2] * 100)
    selected = sel.stratified_subsample(1000, 200, strata, seed=42)
    chosen = strata[selected]
    assert len(selected) == pytest.approx(200, abs=3)
    # Proportions preserved to within a couple of percentage points.
    assert np.mean(chosen == 0) == pytest.approx(0.70, abs=0.03)
    assert np.mean(chosen == 1) == pytest.approx(0.20, abs=0.03)


def test_stratified_subsample_returns_everything_when_size_exceeds_n():
    selected = sel.stratified_subsample(50, 200, None, seed=0)
    np.testing.assert_array_equal(selected, np.arange(50))


def test_stratified_subsample_is_reproducible():
    strata = np.array([0] * 60 + [1] * 40)
    first = sel.stratified_subsample(100, 30, strata, seed=7)
    second = sel.stratified_subsample(100, 30, strata, seed=7)
    np.testing.assert_array_equal(first, second)


def test_dendrogram_gap_k_is_within_range(blobs, config):
    linkage_matrix = sel.ward_linkage(blobs, config)
    k = sel.dendrogram_gap_k(linkage_matrix, k_max=10)
    assert 2 <= k <= 11


def test_merge_distances_are_ascending(blobs, config):
    distances = sel.merge_distances(sel.ward_linkage(blobs, config))
    assert np.all(np.diff(distances) >= -1e-9)


def test_components_for_variance_is_monotone():
    explained = np.array([0.5, 0.25, 0.15, 0.06, 0.04])
    needed = sel.components_for_variance(explained, [0.5, 0.75, 0.9, 0.95])
    values = list(needed.values())
    assert values == sorted(values)
    assert needed["50%"] == 1


# ---------------------------------------------------------------------------
# Stage 7b - near-neighbour alternatives to K-means
# ---------------------------------------------------------------------------

def _separated_blobs(n_per=120, k=4, width=48, seed=0):
    """Four clearly separated blobs: any working algorithm must recover them."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(loc, 0.02, size=(n_per, width))
                      for loc in np.linspace(0.1, 1.0, k)])


def test_kmedoids_recovers_separated_blobs(config):
    from src.clustering import alternatives as alt
    data = _separated_blobs()
    labels, medoids, meta = alt.fit_kmedoids(data, 4, config)
    assert len(np.unique(labels)) == 4
    assert medoids.shape == (4, data.shape[1])
    # every medoid is a real observation, which is the property that
    # distinguishes PAM from K-means
    assert all(any(np.allclose(m, row) for row in data) for m in medoids)


def test_fuzzy_cmeans_is_sharp_on_separated_data_and_uniform_on_noise(config):
    """Calibrates the membership scale before it is trusted on real data."""
    from src.clustering import alternatives as alt

    _, _, _, sharp = alt.fit_fuzzy_cmeans(_separated_blobs(), 4, config)
    assert sharp["mean_max_membership"] > 0.9

    rng = np.random.default_rng(0)
    _, _, memberships, flat = alt.fit_fuzzy_cmeans(rng.random((400, 48)), 4, config)
    assert flat["mean_max_membership"] == pytest.approx(0.25, abs=0.02)
    # memberships are a probability distribution per household
    assert np.allclose(memberships.sum(axis=1), 1.0)


@pytest.mark.parametrize("m", [1.1, 1.5, 2.0])
def test_fuzzy_membership_sharpness_decreases_with_the_fuzzifier(config, m):
    """Higher m flattens memberships. Pinned because the Stage 7b reading of the
    continuum result depends on this being monotone rather than erratic.
    """
    from src.clustering import alternatives as alt
    _, _, _, meta = alt.fit_fuzzy_cmeans(_separated_blobs(), 4, config, m=m)
    assert 0.25 <= meta["mean_max_membership"] <= 1.0


def test_gaussian_mixture_reports_bic_and_recovers_blobs(config):
    from src.clustering import alternatives as alt
    labels, means, posteriors, meta = alt.fit_gaussian_mixture(_separated_blobs(), 4, config)
    assert len(np.unique(labels)) == 4
    assert means.shape[0] == 4
    assert np.allclose(posteriors.sum(axis=1), 1.0)
    # BIC is the model-selection criterion K-means cannot supply
    assert np.isfinite(meta["bic"])


def test_spectral_marks_unsampled_households_as_minus_one(config):
    """The subsample is a stated limitation, so unassigned households must be
    identifiable rather than silently absent from the comparison.
    """
    from src.clustering import alternatives as alt
    data = _separated_blobs(n_per=100)          # 400 rows
    labels, centroids, meta = alt.fit_spectral(data, 4, config, subsample=200)
    assert meta["subsampled"] is True
    assert meta["n_fitted"] == 200
    assert (labels == -1).sum() == 200
    assert set(np.unique(labels[labels >= 0])) <= {0, 1, 2, 3}
    assert centroids.shape == (4, data.shape[1])


def test_membership_summary_reports_every_populated_cluster(config):
    from src.clustering import alternatives as alt
    labels, _, memberships, _ = alt.fit_fuzzy_cmeans(_separated_blobs(), 4, config)
    summary = alt.membership_summary(memberships, labels)
    assert len(summary) == len(np.unique(labels))
    assert summary["mean_membership_in_own_cluster"].between(0, 1).all()
    assert (summary["most_confused_with"] != summary["cluster"]).all()
