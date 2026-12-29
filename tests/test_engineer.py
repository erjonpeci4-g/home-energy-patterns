"""Stage 4 tests: scalar features against hand-calculated expected values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_matrix as bm
from src.features import engineer as eng

N_SLOTS = 48


# ---------------------------------------------------------------------------
# Peak hour and circular encoding
# ---------------------------------------------------------------------------

def test_peak_halfhour_finds_the_constructed_peak(evening_peak_profile):
    """The fixture puts its only peak at slot 38."""
    assert int(eng.peak_halfhour(evening_peak_profile)[0]) == 38


def test_circular_encoding_places_slot_47_adjacent_to_slot_0():
    """The whole point of feature 3."""
    slots = np.array([0, 1, 24, 47])
    sin, cos = eng.circular_encoding(slots)
    encoded = np.column_stack([sin, cos])

    d_0_47 = np.linalg.norm(encoded[0] - encoded[3])
    d_0_1 = np.linalg.norm(encoded[0] - encoded[1])
    d_0_24 = np.linalg.norm(encoded[0] - encoded[2])

    assert d_0_47 == pytest.approx(d_0_1, rel=1e-9)   # symmetric neighbours
    assert d_0_47 < d_0_24
    assert d_0_24 == pytest.approx(2.0, rel=1e-9)     # antipodal on the unit circle


def test_circular_encoding_lies_on_the_unit_circle():
    slots = np.arange(N_SLOTS)
    sin, cos = eng.circular_encoding(slots)
    np.testing.assert_allclose(sin ** 2 + cos ** 2, 1.0, atol=1e-12)


def test_circular_distance_is_monotone_in_true_time_difference():
    """Encoded distance must increase with circular time gap, up to 12 hours."""
    sin, cos = eng.circular_encoding(np.arange(N_SLOTS))
    encoded = np.column_stack([sin, cos])
    distances = [np.linalg.norm(encoded[0] - encoded[gap]) for gap in range(1, 25)]
    assert all(a < b for a, b in zip(distances, distances[1:]))


# ---------------------------------------------------------------------------
# Time-window shares
# ---------------------------------------------------------------------------

def test_window_shares_sum_to_one(config, evening_peak_profile):
    shares = eng.window_shares(evening_peak_profile, config)
    assert sum(v[0] for v in shares.values()) == pytest.approx(1.0, abs=1e-7)


def test_windows_partition_all_48_slots(config):
    """A typo in config would make the shares quietly fail to sum to 1."""
    eng.assert_windows_partition(config)


def test_evening_share_matches_hand_calculation(config, evening_peak_profile):
    """Fixture: base 0.2 in all 48 slots, +1.8 at slot 38. Total = 11.4 kWh."""
    shares = eng.window_shares(evening_peak_profile, config)
    assert shares["evening_share"][0] == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_flat_profile_shares_equal_window_widths(config, flat_profile):
    """For a uniform profile each share is just that window's fraction of the day."""
    shares = eng.window_shares(flat_profile, config)
    assert shares["night_share"][0] == pytest.approx(16 / 48, abs=1e-6)
    assert shares["morning_share"][0] == pytest.approx(8 / 48, abs=1e-6)
    assert shares["daytime_share"][0] == pytest.approx(14 / 48, abs=1e-6)
    assert shares["evening_share"][0] == pytest.approx(10 / 48, abs=1e-6)


# ---------------------------------------------------------------------------
# Shape statistics
# ---------------------------------------------------------------------------

def test_load_factor_is_one_for_a_flat_profile(flat_profile):
    assert eng.load_factor(flat_profile)[0] == pytest.approx(1.0)


def test_load_factor_matches_hand_calculation(evening_peak_profile):
    """mean/max = (11.4/48) / 2.0 = 0.11875."""
    assert eng.load_factor(evening_peak_profile)[0] == pytest.approx(0.11875, abs=1e-6)


def test_entropy_is_maximal_for_a_flat_profile(flat_profile):
    """A uniform distribution over 48 slots has entropy log(48) = 3.8712."""
    assert eng.profile_entropy(flat_profile)[0] == pytest.approx(np.log(48), abs=1e-6)


def test_entropy_is_lower_for_a_peaked_profile(flat_profile, evening_peak_profile):
    flat = eng.profile_entropy(flat_profile)[0]
    peaked = eng.profile_entropy(evening_peak_profile)[0]
    assert peaked < flat


def test_entropy_is_minimal_for_a_single_active_slot():
    """All consumption in one slot gives entropy 0."""
    profile = np.zeros((1, N_SLOTS))
    profile[0, 10] = 5.0
    assert eng.profile_entropy(profile)[0] == pytest.approx(0.0, abs=1e-8)


def test_base_load_share_is_one_for_a_flat_profile(config, flat_profile):
    """p10 * 48 / sum = 0.5*48 / 24 = 1.0."""
    assert eng.base_load_share(flat_profile, config)[0] == pytest.approx(1.0, abs=1e-6)


def test_base_load_share_is_low_for_a_spiky_profile(config):
    profile = np.zeros((1, N_SLOTS))
    profile[0, :4] = 10.0
    assert eng.base_load_share(profile, config)[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------

def test_ratio_returns_nan_rather_than_inf_on_zero_denominator():
    """An infinity here would silently dominate every Euclidean distance it enters."""
    result = eng.ratio(np.array([1.0, 2.0]), np.array([0.0, 2.0]))
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(1.0)


def test_weekday_weekend_ratio_hand_calculation():
    result = eng.weekday_weekend_ratio(np.array([12.0]), np.array([15.0]))
    assert result[0] == pytest.approx(0.8)


def test_winter_summer_ratio_hand_calculation():
    result = eng.winter_summer_ratio(np.array([30.0]), np.array([10.0]))
    assert result[0] == pytest.approx(3.0)


def test_daily_cv_hand_calculation():
    """totals = [8, 10, 12]: mean 10, population std sqrt(8/3)=1.63299, cv=0.163299."""
    result = eng.daily_cv([np.array([8.0, 10.0, 12.0])])
    assert result[0] == pytest.approx(0.163299, abs=1e-5)


def test_daily_cv_is_zero_for_constant_totals():
    assert eng.daily_cv([np.array([5.0, 5.0, 5.0])])[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Column arithmetic - the R3 width contract
# ---------------------------------------------------------------------------

def test_sixteen_features_produce_seventeen_columns():
    assert len(eng.FEATURE_COLUMNS) == 17


def test_feature_definitions_table_lists_sixteen_features(config):
    """The full column arithmetic, stated end to end."""
    table = eng.feature_definitions_table(config)
    assert len(table) == 16
    assert len(eng.FEATURE_COLUMNS) == 17
    assert int(table["in_R3"].sum()) == 14
    assert config.section("representations")["r3_scalar_columns"] == 15


def test_r3_excludes_are_present_in_the_scalar_columns(config):
    """If an excluded name is not actually a column, the exclusion silently no-ops."""
    for name in config.section("representations")["r3_exclude"]:
        assert name in eng.FEATURE_COLUMNS


def _dummy_scalars(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        rng.normal(size=(n, len(eng.FEATURE_COLUMNS))),
        index=pd.Index([f"H{i}" for i in range(n)], name="LCLid"),
        columns=list(eng.FEATURE_COLUMNS),
    )


def _dummy_r1(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    return pd.DataFrame(
        rng.random((n, N_SLOTS)),
        index=pd.Index([f"H{i}" for i in range(n)], name="LCLid"),
        columns=[f"s{i}" for i in range(N_SLOTS)],
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_r3_width_is_63(config, weighted):
    r3 = bm.build_r3(_dummy_r1(), _dummy_scalars(), config, weighted=weighted)
    assert r3.shape[1] == 63, "48 profile + 15 scalars; 64 or 65 means an exclusion failed"


def test_r3_drops_the_two_excluded_columns(config):
    r3 = bm.build_r3(_dummy_r1(), _dummy_scalars(), config, weighted=False)
    assert "mean_daily_kwh" not in r3.columns
    assert "peak_hh" not in r3.columns
    assert "peak_sin" in r3.columns and "peak_cos" in r3.columns


def test_r3_raises_if_an_excluded_column_is_absent(config):
    scalars = _dummy_scalars().drop(columns=["peak_hh"])
    with pytest.raises(AssertionError, match="silently did not apply"):
        bm.build_r3(_dummy_r1(), scalars, config, weighted=False)


def test_r3_weighting_scales_only_the_scalar_block(config):
    unweighted = bm.build_r3(_dummy_r1(), _dummy_scalars(), config, weighted=False)
    weighted = bm.build_r3(_dummy_r1(), _dummy_scalars(), config, weighted=True)
    expected = np.sqrt(48 / 15)

    profile_columns = [c for c in unweighted.columns if c.startswith("s")]
    np.testing.assert_allclose(
        unweighted[profile_columns].to_numpy(), weighted[profile_columns].to_numpy()
    )
    scalar_columns = [c for c in unweighted.columns if not c.startswith("s")]
    np.testing.assert_allclose(
        weighted[scalar_columns].to_numpy(),
        unweighted[scalar_columns].to_numpy() * expected, atol=1e-9,
    )


def test_standardise_gives_unit_variance(config):
    standardised = bm.standardise(_dummy_scalars(200))
    np.testing.assert_allclose(standardised.mean().to_numpy(), 0.0, atol=1e-9)
    np.testing.assert_allclose(standardised.std(ddof=0).to_numpy(), 1.0, atol=1e-9)


def test_standardise_handles_a_constant_column(config):
    scalars = _dummy_scalars()
    scalars["load_factor"] = 3.0
    standardised = bm.standardise(scalars)
    assert np.isfinite(standardised["load_factor"]).all()


# ---------------------------------------------------------------------------
# Grouped OLS used for thermal sensitivity
# ---------------------------------------------------------------------------

def test_grouped_ols_recovers_a_known_slope():
    """Group 0 is y = 2 - 3x exactly, so slope = -3 and R2 = 1."""
    from src.features.weather import grouped_ols_slope

    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 2.0 - 3.0 * x
    codes = np.zeros(5, dtype=int)
    slope, r2, counts = grouped_ols_slope(x, y, codes, n_groups=1, min_points=3)
    assert slope[0] == pytest.approx(-3.0)
    assert r2[0] == pytest.approx(1.0)
    assert counts[0] == 5


def test_grouped_ols_returns_nan_below_the_minimum_point_count():
    from src.features.weather import grouped_ols_slope

    x = np.array([0.0, 1.0])
    y = np.array([0.0, 1.0])
    slope, r2, _ = grouped_ols_slope(x, y, np.zeros(2, dtype=int), n_groups=1, min_points=60)
    assert np.isnan(slope[0]) and np.isnan(r2[0])


def test_grouped_ols_separates_groups():
    from src.features.weather import grouped_ols_slope

    x = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0, 0.0, -1.0, -2.0])   # slope +1 then -1
    codes = np.array([0, 0, 0, 1, 1, 1])
    slope, _, _ = grouped_ols_slope(x, y, codes, n_groups=2, min_points=3)
    assert slope[0] == pytest.approx(1.0)
    assert slope[1] == pytest.approx(-1.0)
