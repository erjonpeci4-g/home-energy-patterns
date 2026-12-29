"""One function per registered figure."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import Config
from src.utils.logging import RunLogger
from src.viz.style import (
    cluster_colours, grid_dimensions, save_figure, slot_to_clock, style_profile_axis,
)


# ===========================================================================
# Chapter 4 - Data and Preprocessing
# ===========================================================================

def f4_1_completeness_hist(
    completeness: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F4.1 - distribution of valid half-hours per household-day."""
    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])
    threshold = config.section("preprocessing")["min_valid_halfhours"]

    ax_all.bar(completeness["n_valid_halfhours"], completeness["pct"],
               color="#4C72B0", width=0.9)
    ax_all.axvline(threshold - 0.5, color="#C44E52", ls="--", lw=1.4,
                   label=f"validity threshold ({threshold})")
    ax_all.set_yscale("log")
    ax_all.set_xlabel("Valid half-hourly readings in the day")
    ax_all.set_ylabel("Household-days (%, log scale)")
    ax_all.set_title("All completeness levels")
    ax_all.legend(loc="upper left")

    zoom = completeness[completeness["n_valid_halfhours"] >= 36]
    ax_zoom.bar(zoom["n_valid_halfhours"], zoom["pct"], color="#4C72B0", width=0.9)
    ax_zoom.axvline(threshold - 0.5, color="#C44E52", ls="--", lw=1.4)
    ax_zoom.set_xlabel("Valid half-hourly readings in the day")
    ax_zoom.set_ylabel("Household-days (%)")
    ax_zoom.set_title("Near-complete days (>= 36 readings)")

    fig.suptitle("Half-hourly completeness per household-day", y=1.01)
    return save_figure(fig, "F4_1_completeness_hist.png", config, logger)


def f4_2_coverage_per_household(
    coverage: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F4.2 - valid days per household, with the candidate inclusion thresholds."""
    fig, (ax_hist, ax_span) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])
    thresholds = config.section("preprocessing")["min_valid_days_sensitivity"]
    primary = config.section("preprocessing")["min_valid_days"]
    colours = ["#8C8C8C", "#C44E52", "#8C8C8C"]

    ax_hist.hist(coverage["n_valid_days"], bins=60, color="#4C72B0", edgecolor="white", lw=0.3)
    for threshold, colour in zip(thresholds, colours):
        style = "-" if threshold == primary else "--"
        width = 1.8 if threshold == primary else 1.1
        n_surviving = int((coverage["n_valid_days"] >= threshold).sum())
        ax_hist.axvline(threshold, color=colour, ls=style, lw=width,
                        label=f"{threshold} days -> n={n_surviving}")
    ax_hist.set_xlabel("Valid days per household")
    ax_hist.set_ylabel("Households")
    ax_hist.set_title("Coverage and candidate inclusion thresholds")
    ax_hist.legend()

    ax_span.scatter(coverage["span_days"], coverage["n_valid_days"],
                    s=4, alpha=0.25, color="#55A868", edgecolors="none")
    limit = max(coverage["span_days"].max(), coverage["n_valid_days"].max())
    ax_span.plot([0, limit], [0, limit], color="#8C8C8C", ls=":", lw=1.2,
                 label="every day in span is valid")
    ax_span.set_xlabel("Calendar span, first to last reading (days)")
    ax_span.set_ylabel("Valid days")
    ax_span.set_title("Coverage against enrolment span")
    ax_span.legend()

    return save_figure(fig, "F4_2_coverage_per_household.png", config, logger)


def f4_3_daily_total_dist(
    day_index: pd.DataFrame, percentiles: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F4.3 - daily kWh distribution on linear and log axes."""
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])
    totals = day_index["daily_total"].to_numpy(dtype=np.float64)
    ceiling = config.section("preprocessing")["max_daily_kwh"]
    p99_9 = float(percentiles.loc[percentiles["percentile"] == 99.9, "daily_kwh"].iloc[0])

    ax_lin.hist(totals[totals <= 60], bins=120, color="#4C72B0", edgecolor="white", lw=0.2)
    ax_lin.axvline(np.median(totals), color="#C44E52", ls="-", lw=1.4,
                   label=f"median {np.median(totals):.1f} kWh")
    ax_lin.set_xlabel("Daily consumption (kWh)")
    ax_lin.set_ylabel("Household-days")
    ax_lin.set_title("Daily totals, 0-60 kWh")
    ax_lin.legend()

    positive = totals[totals > 0]
    ax_log.hist(positive, bins=np.logspace(np.log10(max(positive.min(), 1e-3)),
                                           np.log10(positive.max()), 120),
                color="#55A868", edgecolor="white", lw=0.2)
    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    ax_log.axvline(p99_9, color="#DD8452", ls="--", lw=1.4, label=f"99.9th pct {p99_9:.0f} kWh")
    ax_log.axvline(ceiling, color="#C44E52", ls="--", lw=1.4,
                   label=f"implausibility ceiling {ceiling:.0f} kWh")
    ax_log.set_xlabel("Daily consumption (kWh, log scale)")
    ax_log.set_ylabel("Household-days (log scale)")
    n_zero = int((totals == 0).sum())
    ax_log.set_title(f"Log scale ({n_zero:,} zero-total days excluded)")
    ax_log.legend(loc="upper right")

    return save_figure(fig, "F4_3_daily_total_dist.png", config, logger)


def f4_4_f4_5_sample_profiles(
    raw_profiles: pd.DataFrame,
    normalised_profiles: pd.DataFrame,
    config: Config,
    logger: RunLogger,
) -> tuple[Any, Any]:
    """F4.4 and F4.5 - the same 12 households, raw then normalised."""
    paths = []
    for frame, filename, ylabel, title in (
        (raw_profiles, "F4_4_sample_profiles_raw.png", "Mean load (kWh per half-hour)",
         "Twelve households, raw mean daily profiles"),
        (normalised_profiles, "F4_5_sample_profiles_norm.png", "Normalised load (0-1)",
         "The same twelve households, min-max normalised per profile"),
    ):
        rows, cols = grid_dimensions(len(frame), max_cols=4)
        fig, axes = plt.subplots(rows, cols, figsize=config.section("viz")["figsize_grid"],
                                 sharex=True, sharey=(frame is normalised_profiles))
        colours = cluster_colours(config, len(frame))
        for ax, (lclid, profile), colour in zip(np.ravel(axes), frame.iterrows(), colours):
            ax.plot(profile.to_numpy(), color=colour, lw=1.5)
            ax.fill_between(range(48), profile.to_numpy(), color=colour, alpha=0.15)
            ax.set_title(str(lclid), fontsize=8)
            style_profile_axis(ax, ylabel="")
            ax.set_xlabel("")
            ax.tick_params(labelsize=7)
        for ax in np.ravel(axes)[len(frame):]:
            ax.set_visible(False)
        fig.supxlabel("Time of day", fontsize=9)
        fig.supylabel(ylabel, fontsize=9)
        fig.suptitle(title, y=1.0)
        fig.tight_layout()
        paths.append(save_figure(fig, filename, config, logger))
    return tuple(paths)


def f4_6_weekday_weekend_season(
    profiles: Mapping[str, pd.Series], config: Config, logger: RunLogger
) -> Any:
    """F4.6 - aggregate profiles by day type and by season."""
    fig, (ax_day, ax_season) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])
    palette = config.section("viz")["cluster_palette"]

    for key, colour in zip(("weekday", "weekend", "bank_holiday"), palette):
        if key in profiles:
            ax_day.plot(profiles[key].to_numpy(), color=colour, lw=1.8,
                        label=key.replace("_", " "))
    style_profile_axis(ax_day, ylabel="Mean load (kWh per half-hour)")
    ax_day.set_title("By day type")
    ax_day.legend()

    for key, colour in zip(("winter", "spring", "summer", "autumn"), palette):
        if key in profiles:
            ax_season.plot(profiles[key].to_numpy(), color=colour, lw=1.8, label=key)
    style_profile_axis(ax_season, ylabel="Mean load (kWh per half-hour)")
    ax_season.set_title("By season")
    ax_season.legend()

    fig.suptitle("Aggregate mean daily profile across households", y=1.01)
    return save_figure(fig, "F4_6_weekday_weekend_season.png", config, logger)


def f4_7_acorn_profiles(
    profiles: pd.DataFrame, summary: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F4.7 - mean profile per ACORN group, raw and shape-normalised, plus levels."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    palette = config.section("viz")["cluster_palette"]
    order = [c for c in ["Affluent", "Comfortable", "Adversity"] if c in profiles.columns]
    order += [c for c in profiles.columns if c not in order]

    for column, colour in zip(order, palette):
        axes[0].plot(profiles[column].to_numpy(), color=colour, lw=1.8, label=column)
    style_profile_axis(axes[0], ylabel="Mean load (kWh per half-hour)")
    axes[0].set_title("Raw scale")
    axes[0].legend()

    for column, colour in zip(order, palette):
        series = profiles[column]
        normalised = (series - series.min()) / (series.max() - series.min())
        axes[1].plot(normalised.to_numpy(), color=colour, lw=1.8, label=column)
    style_profile_axis(axes[1], ylabel="Normalised load (0-1)")
    axes[1].set_title("Min-max normalised (shape only)")

    present = [g for g in order if g in summary.index]
    positions = np.arange(len(present))
    means = summary.loc[present, "mean_daily_kwh"].to_numpy()
    lows = means - summary.loc[present, "ci95_low"].to_numpy()
    axes[2].bar(positions, means, yerr=lows, capsize=4,
                color=[palette[i] for i in range(len(present))])
    axes[2].set_xticks(positions)
    axes[2].set_xticklabels(present, rotation=20, ha="right")
    axes[2].set_ylabel("Mean daily consumption (kWh)")
    axes[2].set_title("Level, with 95% CI across households")

    fig.suptitle("Consumption by ACORN group: shape versus level", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "F4_7_acorn_profiles.png", config, logger)


def f4_8_temp_vs_consumption(
    merged: pd.DataFrame, regression: Mapping[str, Any], config: Config, logger: RunLogger
) -> Any:
    """F4.8 - aggregate daily consumption against daily mean temperature."""
    fig, ax = plt.subplots(figsize=config.section("viz")["figsize_single"])
    threshold = regression["breakpoint_c"]

    cold = merged[merged["temp_mean_c"] < threshold]
    warm = merged[merged["temp_mean_c"] >= threshold]
    ax.scatter(cold["temp_mean_c"], cold["mean_daily_kwh"], s=10, alpha=0.5,
               color="#4C72B0", edgecolors="none", label=f"below {threshold:g} C")
    ax.scatter(warm["temp_mean_c"], warm["mean_daily_kwh"], s=10, alpha=0.5,
               color="#DD8452", edgecolors="none", label=f"at or above {threshold:g} C")

    for subset, colour, key in ((cold, "#2F4F7F", "below"), (warm, "#A05A2C", "above")):
        if len(subset) > 2 and not np.isnan(regression.get(f"slope_{key}", np.nan)):
            xs = np.linspace(subset["temp_mean_c"].min(), subset["temp_mean_c"].max(), 50)
            ys = regression[f"slope_{key}"] * xs + regression[f"intercept_{key}"]
            ax.plot(xs, ys, color=colour, lw=2.0,
                    label=(f"{key} fit: {regression[f'slope_{key}']:.3f} kWh/C, "
                           f"R2={regression[f'r2_{key}']:.2f}"))

    ax.axvline(threshold, color="#8C8C8C", ls=":", lw=1.2)
    ax.set_xlabel("Daily mean temperature (C)")
    ax.set_ylabel("Mean daily consumption per household (kWh)")
    ax.set_title("Aggregate consumption against temperature")
    ax.legend(fontsize=8)
    return save_figure(fig, "F4_8_temp_vs_consumption.png", config, logger)


def f4_9_feature_correlation(
    correlation: pd.DataFrame, config: Config, logger: RunLogger,
    flagged: Sequence[tuple[str, str, float]] = (),
) -> Any:
    """F4.9 - scalar feature correlation heatmap, with |r| > threshold annotated."""
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    image = ax.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(correlation.index)))
    ax.set_yticklabels(correlation.index, fontsize=8)
    ax.grid(False)

    for i in range(len(correlation)):
        for j in range(len(correlation)):
            value = correlation.iat[i, j]
            if i != j and abs(value) > 0.5:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(value) > 0.75 else "black")

    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson r")
    title = "Scalar feature correlations"
    if flagged:
        title += f"  ({len(flagged)} pair(s) above the flag threshold)"
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, "F4_9_feature_correlation.png", config, logger)


def f4_11_feature_distributions(
    features: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """Feature distribution grid (Stage 4.5)."""
    columns = list(features.columns)
    rows, cols = grid_dimensions(len(columns), max_cols=5)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.2 * rows))
    for ax, column in zip(np.ravel(axes), columns):
        series = features[column].replace([np.inf, -np.inf], np.nan).dropna()
        ax.hist(series, bins=45, color="#4C72B0", edgecolor="white", lw=0.2)
        ax.set_title(f"{column}\nn={len(series)}, NaN={features[column].isna().sum()}",
                     fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in np.ravel(axes)[len(columns):]:
        ax.set_visible(False)
    fig.suptitle("Scalar feature distributions", y=1.0)
    fig.tight_layout()
    return save_figure(fig, "FA_1_feature_distributions.png", config, logger)


def f4_10_pca_scree_loadings(
    explained: np.ndarray, loadings: np.ndarray, config: Config, logger: RunLogger
) -> Any:
    """F4.10 - PCA scree plot plus PC1-PC4 loadings drawn as time-of-day curves."""
    fig, (ax_scree, ax_load) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])
    cumulative = np.cumsum(explained)
    n_show = min(20, len(explained))

    ax_scree.bar(range(1, n_show + 1), 100 * explained[:n_show], color="#4C72B0",
                 label="individual")
    ax_twin = ax_scree.twinx()
    ax_twin.plot(range(1, n_show + 1), 100 * cumulative[:n_show], color="#C44E52",
                 marker="o", ms=3, lw=1.5, label="cumulative")
    ax_twin.grid(False)
    ax_twin.set_ylabel("Cumulative variance explained (%)")
    for target in config.section("representations")["pca_variance_report"]:
        k = int(np.searchsorted(cumulative, target) + 1)
        ax_twin.axhline(100 * target, color="#8C8C8C", ls=":", lw=1.0)
        ax_twin.annotate(f"{target:.0%}: {k} PCs", xy=(n_show * 0.55, 100 * target),
                         fontsize=7, va="bottom")
    ax_scree.set_xlabel("Principal component")
    ax_scree.set_ylabel("Variance explained (%)")
    ax_scree.set_title("Scree")

    palette = config.section("viz")["cluster_palette"]
    for i in range(min(4, loadings.shape[0])):
        ax_load.plot(loadings[i], color=palette[i], lw=1.8,
                     label=f"PC{i + 1} ({100 * explained[i]:.1f}%)")
    ax_load.axhline(0, color="#8C8C8C", lw=0.8)
    style_profile_axis(ax_load, ylabel="Loading")
    ax_load.set_title("Component loadings as time-of-day curves")
    ax_load.legend(fontsize=8)

    fig.suptitle("PCA of the mean daily load profile (R1)", y=1.01)
    return save_figure(fig, "F4_10_pca_scree_loadings.png", config, logger)


# ===========================================================================
# Chapter 5 - Implementation and Results
# ===========================================================================

def f5_1_elbow_kmeans(
    sweep: pd.DataFrame, knee: int | None, config: Config, logger: RunLogger
) -> Any:
    """F5.1 - inertia against k with the programmatically detected knee."""
    fig, ax = plt.subplots(figsize=config.section("viz")["figsize_single"])
    grouped = sweep.groupby("k")["inertia"]
    ks = np.array(sorted(grouped.groups))
    means, stds = grouped.mean().to_numpy(), grouped.std().fillna(0).to_numpy()

    ax.plot(ks, means, marker="o", ms=4, color="#4C72B0", label="mean inertia across seeds")
    ax.fill_between(ks, means - stds, means + stds, color="#4C72B0", alpha=0.2,
                    label="+/- 1 SD across seeds")
    if knee is not None:
        ax.axvline(knee, color="#C44E52", ls="--", lw=1.6, label=f"knee at k={knee}")
    published = config.section("selection")["reference_published_k"]
    ax.axvline(published, color="#55A868", ls=":", lw=1.6,
               label=f"published k={published} (Michalakopoulos et al.)")
    ax.set_xlabel("Number of clusters, k")
    ax.set_ylabel("Within-cluster sum of squares (inertia)")
    ax.set_title("K-means elbow on R1")
    ax.set_xticks(ks)
    ax.legend(fontsize=8)
    return save_figure(fig, "F5_1_elbow_kmeans.png", config, logger)


def f5_2_metrics_vs_k(
    sweep: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F5.2 - silhouette, Davies-Bouldin and Calinski-Harabasz against k."""
    metrics = [
        ("silhouette", "Silhouette (higher better)", "max"),
        ("davies_bouldin", "Davies-Bouldin (lower better)", "min"),
        ("calinski_harabasz", "Calinski-Harabasz (higher better)", "max"),
    ]
    algorithms = sorted(sweep["algorithm"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    palette = config.section("viz")["cluster_palette"]
    bands = config.section("selection")["silhouette_bands"]

    for ax, (column, label, direction) in zip(axes, metrics):
        for algorithm, colour in zip(algorithms, palette):
            subset = sweep[sweep["algorithm"] == algorithm]
            grouped = subset.groupby("k")[column]
            ks = np.array(sorted(grouped.groups))
            means, stds = grouped.mean().to_numpy(), grouped.std().fillna(0).to_numpy()
            ax.plot(ks, means, marker="o", ms=3.5, lw=1.6, color=colour, label=algorithm)
            ax.fill_between(ks, means - stds, means + stds, color=colour, alpha=0.18)
            best = int(ks[np.argmax(means) if direction == "max" else np.argmin(means)])
            ax.scatter([best], [means[list(ks).index(best)]], s=70, facecolors="none",
                       edgecolors=colour, lw=1.8, zorder=5)
        if column == "silhouette":
            for name, value in bands.items():
                if value <= ax.get_ylim()[1]:
                    ax.axhline(value, color="#8C8C8C", ls=":", lw=1.0)
                    ax.annotate(f"{name} ({value})", xy=(ks[0], value), fontsize=6.5,
                                va="bottom")
        ax.set_xlabel("Number of clusters, k")
        ax.set_ylabel(label)
        ax.set_xticks(ks)
        ax.legend(fontsize=8)

    fig.suptitle("Internal validation metrics against k, evaluated in the common space R1",
                 y=1.02)
    fig.tight_layout()
    return save_figure(fig, "F5_2_metrics_vs_k.png", config, logger)


def f5_3_dendrogram(
    linkage_matrix: np.ndarray, merge_distances: np.ndarray, k_final: int,
    config: Config, logger: RunLogger
) -> Any:
    """F5.3 - truncated Ward dendrogram with the cut line, plus merge distances."""
    from scipy.cluster.hierarchy import dendrogram

    fig, (ax_dendro, ax_merge) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])
    p = config.section("clustering")["ward"]["dendrogram_truncate_p"]

    dendrogram(linkage_matrix, truncate_mode="lastp", p=p, ax=ax_dendro,
               color_threshold=linkage_matrix[-(k_final - 1), 2], no_labels=False,
               leaf_font_size=6)
    ax_dendro.axhline(linkage_matrix[-(k_final - 1), 2], color="#C44E52", ls="--", lw=1.6,
                      label=f"cut at k={k_final}")
    ax_dendro.set_xlabel(f"Cluster (truncated to the last {p} merges)")
    ax_dendro.set_ylabel("Ward merge distance")
    ax_dendro.set_title("Ward dendrogram")
    ax_dendro.legend()

    n_show = min(25, len(merge_distances))
    steps = np.arange(1, n_show + 1)
    ax_merge.plot(steps, merge_distances[-n_show:][::-1], marker="o", ms=4, color="#4C72B0")
    gaps = np.diff(merge_distances[-n_show:][::-1])
    largest_gap = int(np.argmin(gaps)) + 1
    ax_merge.axvline(largest_gap + 1, color="#C44E52", ls="--", lw=1.6,
                     label=f"largest gap -> k={largest_gap + 1}")
    ax_merge.set_xlabel("Number of clusters at this merge step")
    ax_merge.set_ylabel("Merge distance")
    ax_merge.set_title("Merge distance against merge step")
    ax_merge.legend()

    return save_figure(fig, "F5_3_dendrogram.png", config, logger)


def f5_4_kdistance_dbscan(
    distances: Mapping[int, np.ndarray], knees: Mapping[int, float],
    config: Config, logger: RunLogger, space: str = "R1_pca"
) -> Any:
    """F5.4 - sorted k-distance curves with the detected knees (reference [9])."""
    fig, ax = plt.subplots(figsize=config.section("viz")["figsize_single"])
    palette = config.section("viz")["cluster_palette"]
    for (min_samples, sorted_distances), colour in zip(sorted(distances.items()), palette):
        ax.plot(np.arange(len(sorted_distances)), sorted_distances, color=colour, lw=1.6,
                label=f"min_samples={min_samples}")
        knee = knees.get(min_samples)
        if knee is not None:
            ax.axhline(knee, color=colour, ls=":", lw=1.1)
    ax.set_xlabel("Households, sorted by distance to their m-th nearest neighbour")
    ax.set_ylabel("Distance to m-th nearest neighbour")
    ax.set_title(f"DBSCAN k-distance plot in {space}")
    ax.legend(fontsize=8)
    return save_figure(fig, "F5_4_kdistance_dbscan.png", config, logger)


def _centroid_grid(
    centroids: np.ndarray,
    members: np.ndarray | None,
    labels: np.ndarray | None,
    config: Config,
    logger: RunLogger,
    filename: str,
    title: str,
    ylabel: str,
) -> Any:
    """Shared renderer for the four centroid-grid figures."""
    n_clusters = len(centroids)
    rows, cols = grid_dimensions(n_clusters, max_cols=4)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.5 * rows),
                             sharex=True, sharey=True)
    colours = cluster_colours(config, n_clusters)

    for index, (ax, centroid, colour) in enumerate(zip(np.ravel(axes), centroids, colours)):
        if members is not None and labels is not None:
            selected = members[labels == index]
            if len(selected):
                q25, q75 = np.percentile(selected, [25, 75], axis=0)
                ax.fill_between(range(len(centroid)), q25, q75, color=colour, alpha=0.25,
                                label="IQR of members")
            size = int((labels == index).sum())
            share = 100 * size / len(labels)
            ax.set_title(f"Cluster {index}  (n={size}, {share:.1f}%)", fontsize=8.5)
        else:
            ax.set_title(f"Cluster {index}", fontsize=8.5)
        ax.plot(centroid, color=colour, lw=2.0)
        peak = int(np.argmax(centroid))
        ax.axvline(peak, color=colour, ls=":", lw=1.0)
        ax.annotate(f"peak {slot_to_clock(peak)}", xy=(peak, np.max(centroid)),
                    fontsize=6.5, ha="center", va="bottom")
        style_profile_axis(ax, ylabel="")
        ax.set_xlabel("")
        ax.tick_params(labelsize=7)

    for ax in np.ravel(axes)[n_clusters:]:
        ax.set_visible(False)
    fig.supxlabel("Time of day", fontsize=9)
    fig.supylabel(ylabel, fontsize=9)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return save_figure(fig, filename, config, logger)


def f5_5_kmeans_centroids(
    centroids: np.ndarray, members: np.ndarray, labels: np.ndarray,
    config: Config, logger: RunLogger
) -> Any:
    """F5.5 - K-means centroid grid with member IQR bands."""
    return _centroid_grid(
        centroids, members, labels, config, logger, "F5_5_kmeans_centroids.png",
        f"K-means cluster centroids on R1 (k={len(centroids)})",
        "Normalised load (0-1)",
    )


def f5_7_ward_centroids(
    centroids: np.ndarray, members: np.ndarray, labels: np.ndarray,
    config: Config, logger: RunLogger
) -> Any:
    """F5.7 - Ward cluster mean profiles with member IQR bands."""
    return _centroid_grid(
        centroids, members, labels, config, logger, "F5_7_ward_centroids.png",
        f"Ward cluster mean profiles on R1 (k={len(centroids)})",
        "Normalised load (0-1)",
    )


def f5_8_kshape_centroids(
    centroids: np.ndarray, members: np.ndarray, labels: np.ndarray,
    config: Config, logger: RunLogger
) -> Any:
    """F5.8 - K-Shape centroids."""
    return _centroid_grid(
        centroids, members, labels, config, logger, "F5_8_kshape_centroids.png",
        f"K-Shape centroids on R1z (k={len(centroids)})",
        "z-normalised amplitude (SD units, not kWh)",
    )


def f5_6_dbscan_result(
    summary: pd.DataFrame, best: Mapping[str, Any], profiles: np.ndarray,
    labels: np.ndarray, config: Config, logger: RunLogger
) -> Any:
    """F5.6 - DBSCAN outcome: the parameter grid and what the best fit produced."""
    fig, (ax_grid, ax_profiles) = plt.subplots(
        1, 2, figsize=config.section("viz")["figsize_wide"]
    )
    palette = config.section("viz")["cluster_palette"]
    max_noise = config.section("clustering")["dbscan"]["max_noise_fraction"]

    for (min_samples, subset), colour in zip(summary.groupby("min_samples"), palette):
        ordered = subset.sort_values("eps")
        ax_grid.plot(ordered["eps"], 100 * ordered["noise_fraction"], marker="o", ms=3,
                     color=colour, label=f"min_samples={min_samples}")
    ax_grid.axhline(100 * max_noise, color="#C44E52", ls="--", lw=1.4,
                    label=f"noise ceiling ({max_noise:.0%})")
    ax_grid.set_xlabel("eps")
    ax_grid.set_ylabel("Noise (% of households)")
    ax_grid.set_title("Noise fraction across the parameter grid")
    ax_grid.legend(fontsize=7)

    unique = [u for u in np.unique(labels) if u >= 0]
    colours = cluster_colours(config, max(len(unique), 1))
    for index, colour in zip(unique, colours):
        selected = profiles[labels == index]
        ax_profiles.plot(selected.mean(axis=0), color=colour, lw=1.8,
                         label=f"cluster {index} (n={len(selected)})")
    noise = profiles[labels == -1]
    if len(noise):
        ax_profiles.plot(noise.mean(axis=0), color=config.section("viz")["noise_colour"],
                         lw=1.6, ls="--", label=f"noise (n={len(noise)})")
    style_profile_axis(ax_profiles, ylabel="Normalised load (0-1)")
    ax_profiles.set_title(
        f"Best configuration: eps={best.get('eps', float('nan')):.3f}, "
        f"min_samples={best.get('min_samples')}\n"
        f"{best.get('n_clusters')} clusters, {100 * best.get('noise_fraction', 0):.1f}% noise"
    )
    ax_profiles.legend(fontsize=7)

    fig.suptitle(f"DBSCAN in {best.get('space', 'R1')}", y=1.01)
    return save_figure(fig, "F5_6_dbscan_result.png", config, logger)


def f5_9_silhouette_diagrams(
    per_sample: Mapping[str, tuple[np.ndarray, np.ndarray]],
    config: Config, logger: RunLogger
) -> Any:
    """F5.9 - per-sample silhouette diagrams, one panel per algorithm."""
    n_panels = len(per_sample)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.4 * n_panels, 4.4), sharey=False)
    axes = np.atleast_1d(axes)

    for ax, (algorithm, (values, labels)) in zip(axes, per_sample.items()):
        unique = sorted(u for u in np.unique(labels) if u >= 0)
        colours = cluster_colours(config, len(unique))
        y_lower = 10
        for index, colour in zip(unique, colours):
            cluster_values = np.sort(values[labels == index])
            size = len(cluster_values)
            ax.fill_betweenx(np.arange(y_lower, y_lower + size), 0, cluster_values,
                             facecolor=colour, edgecolor=colour, alpha=0.8)
            ax.text(-0.05, y_lower + 0.5 * size, str(index), fontsize=7, va="center")
            y_lower += size + 10
        mean_score = float(np.mean(values))
        ax.axvline(mean_score, color="#C44E52", ls="--", lw=1.4)
        n_negative = int((values < 0).sum())
        ax.set_title(f"{algorithm}\nmean={mean_score:.3f}, "
                     f"{100 * n_negative / len(values):.1f}% negative", fontsize=9)
        ax.set_xlabel("Silhouette coefficient")
        ax.set_yticks([])
        ax.set_ylabel("Households, grouped by cluster")

    fig.suptitle("Per-sample silhouette diagrams, common space R1", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "F5_9_silhouette_diagrams.png", config, logger)


def f5_10_pca_scatter_clusters(
    scores: np.ndarray, label_sets: Mapping[str, np.ndarray],
    config: Config, logger: RunLogger
) -> Any:
    """F5.10 - households in PC space, coloured by cluster and by metadata group."""
    n_panels = len(label_sets)
    rows, cols = grid_dimensions(n_panels, max_cols=3)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, labels) in zip(axes, label_sets.items()):
        labels = np.asarray(labels)
        unique = [u for u in pd.unique(labels) if not (isinstance(u, float) and np.isnan(u))]
        unique = sorted(unique, key=str)
        colours = cluster_colours(config, len(unique))
        for value, colour in zip(unique, colours):
            mask = labels == value
            is_noise = str(value) == "-1"
            ax.scatter(scores[mask, 0], scores[mask, 1], s=5, alpha=0.45,
                       color=config.section("viz")["noise_colour"] if is_noise else colour,
                       edgecolors="none", label=f"{value} (n={int(mask.sum())})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=6, markerscale=2, ncol=2)

    for ax in axes[n_panels:]:
        ax.set_visible(False)
    fig.suptitle("Households in principal component space", y=1.0)
    fig.tight_layout()
    return save_figure(fig, "F5_10_pca_scatter_clusters.png", config, logger)


def f5_11_acorn_contingency(
    contingency: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F5.11 - row-normalised cluster x ACORN heatmap with lift."""
    base_rate = contingency.sum(axis=0) / contingency.to_numpy().sum()
    row_normalised = contingency.div(contingency.sum(axis=1), axis=0)
    lift = row_normalised.div(base_rate, axis=1)

    fig, (ax_comp, ax_lift) = plt.subplots(1, 2, figsize=config.section("viz")["figsize_wide"])

    image = ax_comp.imshow(100 * row_normalised.to_numpy(), cmap="Blues", aspect="auto")
    for i in range(row_normalised.shape[0]):
        for j in range(row_normalised.shape[1]):
            value = 100 * row_normalised.iat[i, j]
            ax_comp.text(j, i, f"{value:.0f}%", ha="center", va="center", fontsize=7.5,
                         color="white" if value > 45 else "black")
    ax_comp.set_xticks(range(len(row_normalised.columns)))
    ax_comp.set_xticklabels(row_normalised.columns, rotation=20, ha="right")
    ax_comp.set_yticks(range(len(row_normalised.index)))
    ax_comp.set_yticklabels([f"C{i}" for i in row_normalised.index])
    ax_comp.set_title("ACORN composition within each cluster")
    ax_comp.grid(False)
    fig.colorbar(image, ax=ax_comp, shrink=0.8, label="% of cluster")

    largest = float(np.nanmax(np.abs(lift.to_numpy() - 1)))
    image2 = ax_lift.imshow(lift.to_numpy(), cmap="RdBu_r", aspect="auto",
                            vmin=1 - largest, vmax=1 + largest)
    for i in range(lift.shape[0]):
        for j in range(lift.shape[1]):
            ax_lift.text(j, i, f"{lift.iat[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    ax_lift.set_xticks(range(len(lift.columns)))
    ax_lift.set_xticklabels(lift.columns, rotation=20, ha="right")
    ax_lift.set_yticks(range(len(lift.index)))
    ax_lift.set_yticklabels([f"C{i}" for i in lift.index])
    ax_lift.set_title("Lift (observed / base rate; 1.0 = no enrichment)")
    ax_lift.grid(False)
    fig.colorbar(image2, ax=ax_lift, shrink=0.8, label="lift")

    fig.suptitle("Cluster membership against ACORN group", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "F5_11_acorn_contingency.png", config, logger)


def f5_12_permutation_null(
    null_distributions: Mapping[str, np.ndarray], observed: Mapping[str, float],
    config: Config, logger: RunLogger
) -> Any:
    """F5.12 - permutation null distributions with the observed statistic marked."""
    n_panels = len(null_distributions)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 3.8))
    axes = np.atleast_1d(axes)
    percentile = config.section("external_validation")["permutation_percentile"]

    for ax, (metric, null) in zip(axes, null_distributions.items()):
        ax.hist(null, bins=50, color="#8C8C8C", alpha=0.75, edgecolor="white", lw=0.2,
                label=f"null (n={len(null)} shuffles)")
        threshold = float(np.percentile(null, percentile))
        ax.axvline(threshold, color="#DD8452", ls="--", lw=1.5,
                   label=f"{percentile}th pct of null = {threshold:.4f}")
        value = observed[metric]
        ax.axvline(value, color="#C44E52", lw=2.2, label=f"observed = {value:.4f}")
        p_value = float((np.sum(null >= value) + 1) / (len(null) + 1))
        ax.set_title(f"{metric.upper()}   empirical p = {p_value:.4f}", fontsize=9.5)
        ax.set_xlabel(metric.upper())
        ax.set_ylabel("Permutations")
        ax.legend(fontsize=7)

    fig.suptitle("Permutation null distributions for cluster-ACORN correspondence", y=1.03)
    fig.tight_layout()
    return save_figure(fig, "F5_12_permutation_null.png", config, logger)


def f6_archetype_card(
    cluster: int,
    name: str,
    stats: pd.Series,
    bands: Mapping[str, np.ndarray],
    raw_bands: Mapping[str, np.ndarray],
    config: Config,
    logger: RunLogger,
    rules_matched: str = "",
) -> Any:
    """F6.i - one archetype card per cluster."""
    valid_groups = config.section("external_validation")["acorn_valid_groups"]
    colour = cluster_colours(config, cluster + 1)[cluster]

    fig = plt.figure(figsize=(11.5, 7.0))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.42, wspace=0.30)

    # -- normalised profile with IQR band --------------------------------
    ax_shape = fig.add_subplot(grid[0, 0])
    ax_shape.fill_between(range(48), bands["q25"], bands["q75"], color=colour, alpha=0.25,
                          label="IQR of members")
    ax_shape.plot(bands["mean"], color=colour, lw=2.2, label="cluster mean")
    peak = int(stats["peak_halfhour"])
    ax_shape.axvline(peak, color=colour, ls=":", lw=1.2)
    style_profile_axis(ax_shape, ylabel="Normalised load (0-1)")
    ax_shape.set_title(f"Shape (peak {stats['peak_clock']})", fontsize=9)
    ax_shape.legend(fontsize=7)

    # -- raw kWh profile --------------------------------------------------
    ax_raw = fig.add_subplot(grid[0, 1])
    ax_raw.fill_between(range(48), raw_bands["q25"], raw_bands["q75"], color=colour, alpha=0.25)
    ax_raw.plot(raw_bands["mean"], color=colour, lw=2.2)
    style_profile_axis(ax_raw, ylabel="Load (kWh per half-hour)")
    ax_raw.set_title(f"Magnitude ({stats['mean_daily_kwh']:.1f} kWh/day)", fontsize=9)

    # -- lift bars --------------------------------------------------------
    ax_lift = fig.add_subplot(grid[0, 2])
    lift_labels, lift_values = [], []
    for group in valid_groups:
        key = f"lift_{group}"
        if key in stats.index and pd.notna(stats[key]):
            lift_labels.append(group)
            lift_values.append(float(stats[key]))
    for tariff in ("Std", "ToU"):
        key = f"lift_{tariff}"
        if key in stats.index and pd.notna(stats[key]):
            lift_labels.append(tariff)
            lift_values.append(float(stats[key]))
    positions = np.arange(len(lift_values))
    colours = ["#C44E52" if v > 1.15 else "#4C72B0" if v < 0.85 else "#8C8C8C"
               for v in lift_values]
    ax_lift.barh(positions, lift_values, color=colours)
    ax_lift.axvline(1.0, color="#333333", lw=1.2, label="base rate")
    ax_lift.set_yticks(positions)
    ax_lift.set_yticklabels(lift_labels, fontsize=8)
    ax_lift.set_xlabel("Lift (observed / base rate)")
    ax_lift.set_title("ACORN and tariff enrichment", fontsize=9)
    for position, value in zip(positions, lift_values):
        ax_lift.text(value, position, f" {value:.2f}", va="center", fontsize=7)
    ax_lift.legend(fontsize=7)

    # -- statistics table --------------------------------------------------
    ax_table = fig.add_subplot(grid[1, :])
    ax_table.axis("off")
    fields = [
        ("Households", f"{int(stats['n_households'])} ({stats['pct_of_sample']:.1f}% of sample)"),
        ("Peak half-hour", f"{stats['peak_clock']} (slot {peak})"),
        ("Peak spread (circular SD)", f"{stats['peak_spread_circular_sd_slots']:.2f} slots"),
        ("Mean daily consumption",
         f"{stats['mean_daily_kwh']:.2f} kWh (IQR {stats['mean_daily_kwh_q25']:.1f}"
         f"-{stats['mean_daily_kwh_q75']:.1f})"),
        ("Night / morning / daytime / evening share",
         f"{stats.get('night_share', float('nan')):.3f} / "
         f"{stats.get('morning_share', float('nan')):.3f} / "
         f"{stats.get('daytime_share', float('nan')):.3f} / "
         f"{stats.get('evening_share', float('nan')):.3f}"),
        ("Load factor / base-load share / entropy",
         f"{stats.get('load_factor', float('nan')):.3f} / "
         f"{stats.get('base_load_share', float('nan')):.3f} / "
         f"{stats.get('profile_entropy', float('nan')):.3f}"),
        ("Daily CV", f"{stats.get('daily_cv', float('nan')):.3f}"),
        ("Weekday/weekend, winter/summer ratio",
         f"{stats.get('weekday_weekend_ratio', float('nan')):.3f} / "
         f"{stats.get('winter_summer_ratio', float('nan')):.3f}"),
        ("Thermal slope (R2)",
         f"{stats.get('thermal_slope', float('nan')):.3f} kWh/C "
         f"(R2 {stats.get('thermal_r2', float('nan')):.3f})"),
        ("Holiday ratio", f"{stats.get('holiday_ratio', float('nan')):.3f}"),
    ]
    if "mean_jaccard" in stats.index and pd.notna(stats.get("mean_jaccard")):
        fields.append(("Bootstrap stability (mean Jaccard)",
                       f"{stats['mean_jaccard']:.3f} - {stats.get('stability_verdict', '')}"))
    if rules_matched:
        fields.append(("Naming rules matched", rules_matched))

    table = ax_table.table(
        cellText=[[k, v] for k, v in fields],
        colLabels=["Statistic", "Value"], cellLoc="left", loc="upper center",
        colWidths=[0.34, 0.62],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, _), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        if row == 0:
            cell.set_facecolor("#EEEEEE")
            cell.set_text_props(weight="bold")

    fig.suptitle(f"Cluster {cluster}: {name}", fontsize=13, y=0.98)
    return save_figure(fig, f"F6_archetype_{cluster}.png", config, logger)


def f6_acorn_lift(profiles: pd.DataFrame, names: pd.Series, config: Config,
                  logger: RunLogger) -> Any:
    """F6.z - lift per cluster per ACORN group, all clusters on one axis."""
    valid_groups = config.section("external_validation")["acorn_valid_groups"]
    columns = [f"lift_{g}" for g in valid_groups if f"lift_{g}" in profiles.columns]

    fig, ax = plt.subplots(figsize=config.section("viz")["figsize_wide"])
    positions = np.arange(len(profiles))
    width = 0.8 / max(len(columns), 1)
    palette = config.section("viz")["cluster_palette"]

    for index, column in enumerate(columns):
        ax.bar(positions + index * width - 0.4 + width / 2, profiles[column],
               width=width, color=palette[index], label=column.replace("lift_", ""))
    ax.axhline(1.0, color="#333333", lw=1.3, label="base rate (no enrichment)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"C{c}\n{names.get(c, '')}" for c in profiles.index],
                       fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("Lift (observed proportion / base rate)")
    ax.set_title("ACORN enrichment by cluster")
    # Headroom above the bars so the legend never sits on them.
    ax.set_ylim(0, 1.42)
    ax.legend(fontsize=8, loc="upper center", ncol=4)
    fig.tight_layout()
    return save_figure(fig, "F6_acorn_lift.png", config, logger)


def f6_shape_vs_magnitude(comparison: pd.DataFrame, summary: Mapping[str, Any],
                          config: Config, logger: RunLogger) -> Any:
    """F6.x - the Stage 12.1 two-stage shape x magnitude result."""
    fig, (ax_bar, ax_scatter) = plt.subplots(
        1, 2, figsize=config.section("viz")["figsize_wide"]
    )
    palette = config.section("viz")["cluster_palette"]

    ax_bar.bar([0, 1], [summary["single_stage_mean_r"], summary["two_stage_mean_r"]],
               color=[palette[0], palette[2]], width=0.55)
    ax_bar.set_xticks([0, 1])
    ax_bar.set_xticklabels(["Single-stage\n(shape only)", "Two-stage\n(shape x magnitude)"])
    ax_bar.set_ylabel("Mean within-cluster pairwise Pearson r\n(unnormalised profiles)")
    ax_bar.set_title(f"Improvement: {summary['improvement_pct']:+.2f}%")
    for position, value in enumerate([summary["single_stage_mean_r"],
                                      summary["two_stage_mean_r"]]):
        ax_bar.text(position, value, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    # Reference [3] reports a separate gain for each of its three datasets; all
    # three are drawn so the comparison shows the full published spread rather
    # than only its most favourable end.
    gains = config.section("secondary")["reference3_published_gain"]
    baseline = summary["single_stage_mean_r"]
    for index, gain in enumerate(sorted(gains)):
        ax_bar.axhline(
            baseline * (1 + gain / 100), color="#8C8C8C", ls="--", lw=1.1,
            label=("Afzalan et al. published gains: "
                   + ", ".join(f"{g}%" for g in sorted(gains))) if index == 0 else None,
        )
    ax_bar.legend(fontsize=7)

    ax_scatter.scatter(comparison["single_stage_r"], comparison["two_stage_r"],
                       s=40, color=palette[1], edgecolors="white", lw=0.6)
    limits = [
        min(comparison["single_stage_r"].min(), comparison["two_stage_r"].min()) - 0.02,
        max(comparison["single_stage_r"].max(), comparison["two_stage_r"].max()) + 0.02,
    ]
    ax_scatter.plot(limits, limits, color="#8C8C8C", ls=":", lw=1.2, label="no change")
    for _, row in comparison.iterrows():
        ax_scatter.annotate(f"C{int(row['cluster'])}",
                            (row["single_stage_r"], row["two_stage_r"]),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax_scatter.set_xlabel("Single-stage within-cluster r")
    ax_scatter.set_ylabel("Two-stage within-cluster r")
    ax_scatter.set_title("Per cluster: above the line means the split helped")
    ax_scatter.legend(fontsize=8)

    fig.suptitle("Two-stage shape x magnitude clustering (Afzalan et al.)", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "F6_shape_vs_magnitude.png", config, logger)


def f6_phase_shift_pairs(
    pairs: pd.DataFrame, profiles: np.ndarray, agreement: Mapping[str, Any],
    config: Config, logger: RunLogger,
) -> Any:
    """F6.y - household pairs that are alike in shape but displaced in time."""
    settings = config.section("secondary")["phase_shift"]
    shifted = pairs[pairs["is_phase_shifted"]].nlargest(
        settings["n_pairs_to_plot"], "euclidean"
    )
    if shifted.empty:
        # The strict criterion found nothing, which is itself the result. Show the
        # most extreme cases by rank gap instead, so the figure still illustrates
        # what maximal SBD-versus-Euclidean disagreement looks like on this data.
        shifted = pairs.nlargest(settings["n_pairs_to_plot"], "rank_gap")
    n_panels = max(len(shifted), 1)
    rows, cols = grid_dimensions(n_panels, max_cols=2)
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    palette = config.section("viz")["cluster_palette"]

    for ax, (_, pair) in zip(axes, shifted.iterrows()):
        ax.plot(profiles[int(pair["i"])], color=palette[0], lw=1.8, label="household A")
        ax.plot(profiles[int(pair["j"])], color=palette[1], lw=1.8, label="household B")
        style_profile_axis(ax, ylabel="Normalised load")
        ax.set_title(
            f"SBD={pair['sbd']:.4f} (similar shape), "
            f"Euclidean={pair['euclidean']:.2f} (far apart)\n"
            f"best alignment lag = {int(pair['lag_slots'])} half-hours",
            fontsize=8,
        )
        ax.legend(fontsize=7)

    for ax in axes[len(shifted):]:
        ax.set_visible(False)

    fig.suptitle(
        f"Phase-shifted household pairs  |  K-Shape co-clusters "
        f"{agreement.get('kshape_co_clustered_pct', float('nan')):.1f}%, "
        f"K-means {agreement.get('kmeans_co_clustered_pct', float('nan')):.1f}% "
        f"(n={agreement.get('n_phase_shifted_pairs', 0)} pairs)",
        y=1.0, fontsize=10,
    )
    fig.tight_layout()
    return save_figure(fig, "F6_phase_shift_pairs.png", config, logger)


def f5_13_stability_jaccard(
    jaccard: pd.DataFrame, config: Config, logger: RunLogger
) -> Any:
    """F5.13 - bootstrap Jaccard per cluster against the clusterboot bands."""
    fig, ax = plt.subplots(figsize=config.section("viz")["figsize_single"])
    bands = config.section("stability")["jaccard_bands"]
    positions = np.arange(len(jaccard))
    values = jaccard["mean_jaccard"].to_numpy()

    colours = ["#55A868" if v >= bands["stable"]
               else "#DD8452" if v >= bands["reportable"]
               else "#C44E52" for v in values]
    ax.bar(positions, values, color=colours,
           yerr=jaccard.get("std_jaccard", pd.Series(np.zeros(len(jaccard)))).to_numpy(),
           capsize=3)
    ax.axhline(bands["stable"], color="#55A868", ls="--", lw=1.3,
               label=f"stable (>= {bands['stable']})")
    ax.axhline(bands["reportable"], color="#DD8452", ls="--", lw=1.3,
               label=f"reportable (>= {bands['reportable']})")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"C{i}" for i in jaccard.index])
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Mean maximum Jaccard similarity")
    ax.set_title(f"Bootstrap cluster stability "
                 f"({config.section('stability')['bootstrap_n']} resamples at "
                 f"{config.section('stability')['bootstrap_fraction']:.0%})")
    ax.legend(fontsize=8)
    # Labels sit inside the bar, clear of the error bars and the threshold lines.
    for position, value in zip(positions, values):
        ax.text(position, 0.06, f"{value:.2f}", ha="center", fontsize=10, color="white",
                fontweight="bold")
    return save_figure(fig, "F5_13_stability_jaccard.png", config, logger)
