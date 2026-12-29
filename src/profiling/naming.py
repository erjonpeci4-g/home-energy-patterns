"""Stage 11.2: rule-based archetype naming."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import Config


def evaluate_rules(profiles: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Apply every naming rule to every cluster, returning which fired.

    Parameters
    ----------
    profiles:
        The Stage 11.1 profiling table, indexed by cluster.

    Returns a boolean frame, cluster x rule, so the naming is fully auditable.
    """
    rules = config.section("profiling")["naming_rules"]
    fired = pd.DataFrame(index=profiles.index)

    peak_low, peak_high = rules["evening_peak_slots"]
    evening_cut = np.percentile(profiles["evening_share"], rules["evening_share_percentile"])
    fired["evening_peak"] = (
        profiles["peak_halfhour"].between(peak_low, peak_high - 1)
        & (profiles["evening_share"] >= evening_cut)
    )

    fired["night_dominant"] = profiles["night_share"] >= np.percentile(
        profiles["night_share"], rules["evening_share_percentile"]
    )
    fired["daytime_occupied"] = profiles["daytime_share"] >= np.percentile(
        profiles["daytime_share"], rules["evening_share_percentile"]
    )
    fired["morning_peaked"] = profiles["peak_halfhour"].between(12, 19)

    fired["flat"] = profiles["load_factor"] >= np.percentile(
        profiles["load_factor"], rules["load_factor_percentile"]
    )

    terciles = np.percentile(profiles["mean_daily_kwh"], [100 / 3, 200 / 3])
    fired["high_consumption"] = profiles["mean_daily_kwh"] > terciles[1]
    fired["low_consumption"] = profiles["mean_daily_kwh"] < terciles[0]

    # thermal_slope is negative for a heating response, so magnitude is what
    # matters: the steepest responders are the most negative values.
    slope_cut = np.percentile(
        profiles["thermal_slope"].abs(), rules["thermal_slope_percentile"]
    )
    fired["weather_sensitive"] = profiles["thermal_slope"].abs() >= slope_cut

    fired["weekend_dominant"] = (
        profiles["weekday_weekend_ratio"] < rules["weekend_dominant_ratio"]
    )
    fired["irregular"] = profiles["daily_cv"] >= np.percentile(
        profiles["daily_cv"], rules["irregular_cv_percentile"]
    )
    return fired


def compose_name(cluster: int, fired: pd.Series, profiles: pd.Series) -> tuple[str, str]:
    """Build a short readable name and a long descriptive one from matched rules."""
    # Shape term: the primary descriptor, chosen by which timing rule fired.
    if fired.get("evening_peak"):
        shape = "Evening Peakers"
    elif fired.get("morning_peaked"):
        shape = "Morning Peakers"
    elif fired.get("flat"):
        shape = "Steady Users"
    elif fired.get("night_dominant"):
        shape = "Night Users"
    elif fired.get("daytime_occupied"):
        shape = "Daytime Users"
    else:
        clock = profiles["peak_clock"]
        shape = f"{clock} Peakers"

    qualifiers: list[str] = []
    if fired.get("high_consumption"):
        qualifiers.append("High-Consumption")
    elif fired.get("low_consumption"):
        qualifiers.append("Low-Consumption")
    if fired.get("weather_sensitive"):
        qualifiers.append("Weather-Sensitive")
    if fired.get("weekend_dominant"):
        qualifiers.append("Weekend-Dominant")
    if fired.get("irregular"):
        qualifiers.append("Irregular")

    long_name = " ".join(qualifiers + [shape]) if qualifiers else shape
    short_name = " ".join(qualifiers[:2] + [shape]) if qualifiers else shape
    return short_name, long_name


def name_clusters(profiles: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Name every cluster, returning names alongside the rules that produced them."""
    fired = evaluate_rules(profiles, config)
    rows: list[dict[str, Any]] = []
    for cluster in profiles.index:
        short, long = compose_name(int(cluster), fired.loc[cluster], profiles.loc[cluster])
        matched = [rule for rule in fired.columns if bool(fired.loc[cluster, rule])]
        rows.append({
            "cluster": int(cluster),
            "name": short,
            "name_full": long,
            "rules_matched": ", ".join(matched) if matched else "(none)",
            "n_rules_matched": len(matched),
        })
    named = pd.DataFrame(rows).set_index("cluster")

    # Disambiguate collisions: two clusters matching the same rules would
    # otherwise receive identical names, which would be unusable in Chapter 6.
    duplicated = named["name"].duplicated(keep=False)
    if duplicated.any():
        for name, group in named[duplicated].groupby("name"):
            for suffix, cluster in enumerate(group.index):
                clock = profiles.loc[cluster, "peak_clock"]
                named.loc[cluster, "name"] = f"{name} ({clock})"
    return named.join(fired)


def recommendations(
    profiles: pd.DataFrame, named: pd.DataFrame, config: Config,
) -> pd.DataFrame:
    """Stage 11.4 - efficiency and policy recommendations, each tied to a statistic."""
    valid_groups = config.section("external_validation")["acorn_valid_groups"]
    rows: list[dict[str, Any]] = []

    for cluster in profiles.index:
        stats = profiles.loc[cluster]
        fired = named.loc[cluster]
        name = named.loc[cluster, "name"]
        entries: list[tuple[str, str]] = []

        if bool(fired.get("evening_peak", False)):
            entries.append((
                "Time-of-use tariff targeting or storage incentives",
                f"{stats['evening_share']:.1%} of daily consumption falls in the 17:00-22:00 "
                f"window and the cluster peaks at {stats['peak_clock']}. Shifting even a "
                f"fraction of that load is where network-capacity value is concentrated. "
                f"Associational: the data shows when these households consume, not whether "
                f"they would respond to a price signal."
            ))

        adversity_lift = stats.get("lift_Adversity", np.nan)
        if pd.notna(adversity_lift) and adversity_lift > 1.2 and bool(
            fired.get("weather_sensitive", False)
        ):
            entries.append((
                "Insulation and heating-efficiency intervention",
                f"Thermal slope of {stats['thermal_slope']:.3f} kWh per degree C places this "
                f"cluster among the steepest responders to cold, and it is {adversity_lift:.2f}x "
                f"enriched in Adversity households relative to the sample base rate. Steep "
                f"cold-weather response combined with over-representation of the group most "
                f"exposed to fuel poverty is the clearest targeting case available in this "
                f"analysis."
            ))

        if (pd.notna(adversity_lift) and adversity_lift > 1.1
                and bool(fired.get("low_consumption", False))):
            entries.append((
                "Flag for investigation, do NOT treat as an efficiency success",
                f"Mean daily consumption of {stats['mean_daily_kwh']:.2f} kWh is in the lowest "
                f"tercile and the cluster is {adversity_lift:.2f}x enriched in Adversity "
                f"households. Low consumption can indicate genuine efficiency or it can "
                f"indicate underheating and self-disconnection. **This dataset cannot "
                f"distinguish between them.** Doing so would require dwelling characteristics, "
                f"household size, heating fuel and reported thermal comfort, none of which are "
                f"present here. Presenting this cluster as an efficiency success without that "
                f"evidence would risk directing support away from households that need it."
            ))

        if bool(fired.get("flat", False)) and not bool(fired.get("low_consumption", False)):
            entries.append((
                "Appliance-level audit for always-on load",
                f"Load factor of {stats['load_factor']:.3f} and base-load share of "
                f"{stats['base_load_share']:.3f} indicate consumption that is largely "
                f"independent of time of day. Standing load is typically the most tractable "
                f"efficiency target, since it requires no behavioural change."
            ))

        if bool(fired.get("high_consumption", False)):
            entries.append((
                "Priority segment by absolute savings potential",
                f"Mean daily consumption of {stats['mean_daily_kwh']:.2f} kWh is in the top "
                f"tercile, so a given percentage saving yields more absolute kWh here than in "
                f"any other cluster. Efficiency programmes with fixed per-household costs "
                f"recover them fastest in this segment."
            ))

        if bool(fired.get("irregular", False)):
            entries.append((
                "Poor fit for schedule-based automation",
                f"Daily coefficient of variation of {stats['daily_cv']:.3f} is among the "
                f"highest in the solution, so day-to-day consumption is weakly routine-driven. "
                f"Interventions assuming a predictable daily pattern, such as fixed-schedule "
                f"timers, are less likely to suit these households than responsive controls."
            ))

        stability_note = ""
        if "mean_jaccard" in stats.index and pd.notna(stats.get("mean_jaccard")):
            if stats["mean_jaccard"] < config.section("stability")["jaccard_bands"]["reportable"]:
                stability_note = (
                    f" **Caveat: bootstrap stability {stats['mean_jaccard']:.2f} is below the "
                    f"0.60 band, so this cluster is not presented as a distinct archetype and "
                    f"these recommendations are correspondingly provisional.**"
                )

        if not entries:
            entries.append((
                "No targeted recommendation",
                "No naming rule fired strongly enough for this cluster to support a specific "
                "intervention. Reported as an observed pattern without a policy claim, rather "
                "than fitting a recommendation to it after the fact."
            ))

        for recommendation, grounding in entries:
            rows.append({
                "cluster": int(cluster),
                "archetype": name,
                "n_households": int(stats["n_households"]),
                "recommendation": recommendation,
                "grounded_in": grounding + stability_note,
            })

    return pd.DataFrame(rows)
