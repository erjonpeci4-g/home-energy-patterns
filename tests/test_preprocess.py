"""Stage 3 tests: validity filter, interpolation, implausibility, normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from src.features import preprocess as pp

N_SLOTS = 48


# ---------------------------------------------------------------------------
# Day validity filter
# ---------------------------------------------------------------------------

def test_valid_halfhour_count_matches_non_nan(config):
    profiles = np.full((3, N_SLOTS), 1.0, dtype=np.float32)
    profiles[0, :8] = np.nan     # 40 valid
    profiles[1, :9] = np.nan     # 39 valid
    profiles[2, :] = np.nan      # 0 valid
    assert list(pp.count_valid_halfhours(profiles)) == [40, 39, 0]


def test_day_validity_is_inclusive_at_the_threshold(config):
    """Exactly ``min_valid_halfhours`` must pass, one fewer must fail."""
    threshold = config.section("preprocessing")["min_valid_halfhours"]
    profiles = np.full((2, N_SLOTS), 1.0, dtype=np.float32)
    profiles[0, : N_SLOTS - threshold] = np.nan          # exactly at threshold
    profiles[1, : N_SLOTS - threshold + 1] = np.nan      # one below
    assert list(pp.day_is_valid(profiles, config)) == [True, False]


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------

def test_interpolation_fills_a_linear_ramp_exactly():
    """A gap punched into a linear ramp must be filled with the original values."""
    ramp = np.arange(N_SLOTS, dtype=np.float32).reshape(1, -1)
    gapped = ramp.copy()
    gapped[0, 20:25] = np.nan
    filled, n_imputed = pp.interpolate_gaps(gapped)
    assert int(n_imputed[0]) == 5
    np.testing.assert_allclose(filled, ramp, atol=1e-5)


def test_interpolation_leaves_complete_rows_untouched():
    profiles = np.random.default_rng(0).random((4, N_SLOTS)).astype(np.float32)
    filled, n_imputed = pp.interpolate_gaps(profiles)
    assert n_imputed.sum() == 0
    np.testing.assert_array_equal(filled, profiles)


def test_interpolation_extends_edges_rather_than_producing_nan():
    """Leading and trailing gaps are edge-filled, never left as NaN."""
    profiles = np.full((1, N_SLOTS), 2.0, dtype=np.float32)
    profiles[0, :3] = np.nan
    profiles[0, -3:] = np.nan
    filled, _ = pp.interpolate_gaps(profiles)
    assert not np.isnan(filled).any()
    np.testing.assert_allclose(filled, 2.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Implausible values
# ---------------------------------------------------------------------------

def test_implausible_masks_use_the_configured_ceiling(config):
    ceiling = config.section("preprocessing")["max_daily_kwh"]
    totals = np.array([0.0, 1.0, ceiling, ceiling + 0.01], dtype=np.float64)
    zero_mask, excessive_mask = pp.implausible_day_mask(totals, config)
    assert list(zero_mask) == [True, False, False, False]
    # The ceiling itself is retained; only values strictly above it are dropped.
    assert list(excessive_mask) == [False, False, False, True]


def test_winsorise_clips_and_counts():
    profiles = np.array([[1.0, 5.0, 2.0], [0.5, 0.5, 9.0]], dtype=np.float32)
    clipped, n_clipped = pp.winsorise(profiles, cap=3.0)
    assert n_clipped == 2
    assert clipped.max() == pytest.approx(3.0)
    # Values below the cap are untouched.
    assert clipped[0, 0] == pytest.approx(1.0)


def test_winsorise_does_not_mutate_its_input():
    profiles = np.array([[10.0, 1.0]], dtype=np.float32)
    original = profiles.copy()
    pp.winsorise(profiles, cap=2.0)
    np.testing.assert_array_equal(profiles, original)


def test_global_percentile_ignores_non_finite_values():
    samples = np.array([1.0, 2.0, np.nan, np.inf, 3.0, 4.0], dtype=np.float32)
    assert pp.global_percentile_from_sample(samples, 50) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def test_minmax_maps_to_unit_range(evening_peak_profile):
    normalised, degenerate = pp.minmax_normalise(evening_peak_profile)
    assert not degenerate[0]
    assert normalised.min() == pytest.approx(0.0)
    assert normalised.max() == pytest.approx(1.0)
    # The peak slot is the one that maps to 1.0.
    assert int(np.argmax(normalised[0])) == 38


def test_minmax_flags_degenerate_profiles_instead_of_dividing_by_zero(flat_profile):
    """A constant profile has max == min. Stage 3.4 requires it to be flagged and
    excluded, not to become NaN or raise.
    """
    normalised, degenerate = pp.minmax_normalise(flat_profile)
    assert degenerate[0]
    assert np.isfinite(normalised).all()


def test_znormalise_gives_zero_mean_unit_std(evening_peak_profile):
    normalised, degenerate = pp.znormalise(evening_peak_profile)
    assert not degenerate[0]
    assert normalised[0].mean() == pytest.approx(0.0, abs=1e-5)
    assert normalised[0].std() == pytest.approx(1.0, abs=1e-5)


def test_znormalise_flags_constant_profiles(flat_profile):
    normalised, degenerate = pp.znormalise(flat_profile)
    assert degenerate[0]
    assert np.isfinite(normalised).all()


def test_normalisations_preserve_shape_ordering():
    """Both normalisations are monotone within a profile, so the ranking of slots
    is unchanged. This is what makes them shape-preserving.
    """
    rng = np.random.default_rng(7)
    profiles = rng.random((5, N_SLOTS)).astype(np.float32)
    minmax, _ = pp.minmax_normalise(profiles)
    z, _ = pp.znormalise(profiles)
    for row in range(profiles.shape[0]):
        expected = np.argsort(profiles[row])
        np.testing.assert_array_equal(np.argsort(minmax[row]), expected)
        np.testing.assert_array_equal(np.argsort(z[row]), expected)


def test_joint_minmax_preserves_the_level_difference_between_halves():
    """R2 requirement: normalising the weekday and weekend halves jointly must
    keep the level difference between them, which per-half normalisation erases.
    """
    weekday = np.full(N_SLOTS, 2.0)
    weekend = np.full(N_SLOTS, 1.0)
    weekday[10], weekend[10] = 4.0, 3.0        # give each half a peak
    joint = pp.minmax_normalise_joint(np.concatenate([weekday, weekend])[None, :])
    weekday_mean = joint[0, :N_SLOTS].mean()
    weekend_mean = joint[0, N_SLOTS:].mean()
    assert weekday_mean > weekend_mean


def test_joint_minmax_rejects_indivisible_width():
    with pytest.raises(ValueError):
        pp.minmax_normalise_joint(np.zeros((1, 47)), n_parts=2)


# ---------------------------------------------------------------------------
# Waterfall
# ---------------------------------------------------------------------------

def test_waterfall_percentages_are_relative_to_the_first_row():
    counts = [
        pp.FilterCounts("raw", 1000, 10),
        pp.FilterCounts("after filter", 750, 9, 250),
    ]
    frame = pp.build_waterfall(counts)
    assert list(frame["pct_of_raw_household_days"]) == [100.0, 75.0]
