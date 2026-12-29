"""Streamlit app for exploring the saved clustering results."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.config import load_config
from src.viz.style import slot_to_clock

st.set_page_config(page_title="Smart Meter Cluster Explorer", layout="wide",
                   initial_sidebar_state="expanded")

SLOT_TICKS = [0, 12, 24, 36, 47]


# ---------------------------------------------------------------------------
# Loading. Everything cached, everything from disk.
# ---------------------------------------------------------------------------

@st.cache_resource
def get_config():
    return load_config()


@st.cache_data
def read_table(name: str) -> pd.DataFrame | None:
    path = get_config().path_for("tables") / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def read_matrix(name: str) -> pd.DataFrame | None:
    path = get_config().path_for("processed") / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def read_labels(name: str) -> pd.DataFrame | None:
    path = get_config().path_for("models") / f"{name}_labels.parquet"
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def read_json(name: str) -> dict | None:
    path = get_config().path_for("models") / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def read_centroids(name: str) -> np.ndarray | None:
    path = get_config().path_for("models") / f"{name}_centroids.npy"
    return np.load(path) if path.exists() else None


FIXED_FIGURES = REPO_ROOT / "outputs" / "figures" / "final"


def figure_path(name: str) -> Path:
    # The dissertation uses a few corrected versions of the pipeline figures;
    # show those when they exist so the app matches the text.
    fixed = FIXED_FIGURES / name
    return fixed if fixed.exists() else get_config().path_for("figures") / name


def display_name(name: str) -> str:
    """Archetype name as used in the dissertation, without the peak time in it."""
    return re.sub(r"\s\d{1,2}:\d{2}(?=\s)", "", str(name))


def show_figure(name: str, caption: str = "") -> None:
    path = figure_path(name)
    if path.exists():
        st.image(str(path), caption=caption or name, use_container_width=True)
    else:
        st.info(f"`{name}` has not been generated yet. Run `python scripts/run_pipeline.py`.")


def profile_chart(series: dict[str, np.ndarray], y_label: str) -> None:
    """Line chart over the 48 half-hour slots, with clock-time labels."""
    frame = pd.DataFrame(series)
    frame.index = [slot_to_clock(i) for i in range(len(frame))]
    st.line_chart(frame, height=320)
    st.caption(f"{y_label} - x axis is time of day, `hh_0` = 00:00–00:30 "
               f"(verified against the half-hourly data in Stage 1.4).")


# ---------------------------------------------------------------------------

config = get_config()
st.sidebar.title("Smart Meter Clustering")
st.sidebar.caption(config["project"]["dissertation"])
st.sidebar.caption(config["project"]["student"])

primary = config.section("internal_validation")["primary_algorithm"]
k_final = config.section("selection")["k_final"]
final_n = config.section("preprocessing")["final_n"]

st.sidebar.markdown("---")
st.sidebar.metric("Households (final n)", f"{final_n:,}" if final_n else " - ")
st.sidebar.metric("Clusters (k_final)", k_final or " - ")
st.sidebar.metric("Primary algorithm", primary or " - ")
st.sidebar.markdown("---")
st.sidebar.caption("This app reads only saved artifacts. No computation is "
                   "performed and no network is used.")

TAB_NAMES = [
    "Overview", "Cluster explorer", "Algorithm comparison",
    "Household lookup", "Validation",
]
# ?tab=Validation in the URL opens that tab directly, so a presentation can link
# straight to the view it is about to discuss.
requested_tab = st.query_params.get("tab")
tabs = st.tabs(TAB_NAMES, default=requested_tab if requested_tab in TAB_NAMES else None)

# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("Dataset and preprocessing")
    st.markdown(
        "Clustering London households by the **shape** of their average daily "
        "electricity profile, comparing four algorithms: K-means, DBSCAN, "
        "Hierarchical (Ward) and K-Shape."
    )

    summary = read_table("T4_1_data_summary.csv")
    waterfall = read_table("T4_2_preprocessing_waterfall.csv")

    if summary is not None:
        headline = summary.set_index("quantity")["value"]
        columns = st.columns(4)
        for column, key in zip(columns, [
            "Households with readings", "Household-days (raw)",
            "First reading date", "Last reading date",
        ]):
            if key in headline.index:
                column.metric(key, headline[key])

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Preprocessing waterfall")
        if waterfall is not None:
            st.dataframe(waterfall, use_container_width=True, hide_index=True)
            st.caption(
                "The completeness filter removes zero rows because the published "
                "`hhblock` data is already completeness-filtered upstream - so it is "
                "not counted as our own filtering."
            )
    with right:
        st.subheader("Full data summary")
        if summary is not None:
            st.dataframe(summary, use_container_width=True, hide_index=True, height=380)

    st.subheader("Why normalise? (Chapter 4)")
    columns = st.columns(2)
    with columns[0]:
        show_figure("F4_4_sample_profiles_raw.png", "Twelve households, raw scale")
    with columns[1]:
        show_figure("F4_5_sample_profiles_norm.png", "The same twelve, normalised")

# ---------------------------------------------------------------------------
# 2. Cluster explorer
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("Archetype explorer")
    profiles = read_table("T6_1_cluster_profiles.csv")

    if profiles is None:
        st.info("Run Stage 11 (`python scripts/stage11_profiling.py`) to populate this tab.")
    else:
        profiles = profiles.set_index("cluster")
        options = {
            f"Cluster {int(c)} - {display_name(profiles.loc[c, 'name'])}": int(c) for c in profiles.index
        }
        choice = st.radio("Archetype", list(options), horizontal=True)
        cluster = options[choice]
        row = profiles.loc[cluster]

        columns = st.columns(4)
        columns[0].metric("Households", f"{int(row['n_households']):,}",
                          f"{row['pct_of_sample']:.1f}% of sample")
        columns[1].metric("Peak half-hour", row["peak_clock"])
        columns[2].metric("Mean daily use", f"{row['mean_daily_kwh']:.2f} kWh")
        if "mean_jaccard" in row.index and pd.notna(row.get("mean_jaccard")):
            columns[3].metric("Bootstrap stability", f"{row['mean_jaccard']:.2f}",
                              row.get("stability_verdict", ""))

        st.markdown(f"**Naming rules matched:** `{row.get('rules_matched', '')}`")
        show_figure(f"F6_archetype_{cluster}.png", f"Archetype card, cluster {cluster}")

        with st.expander("All statistics for this cluster"):
            st.dataframe(row.to_frame("value"), use_container_width=True)

        st.subheader("Recommendations")
        recommendations = read_table("T6_2_recommendations.csv")
        if recommendations is not None:
            for _, entry in recommendations[recommendations["cluster"] == cluster].iterrows():
                st.markdown(f"**{entry['recommendation']}**")
                st.caption(entry["grounded_in"])

# ---------------------------------------------------------------------------
# 3. Algorithm comparison
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("Algorithm comparison")
    st.caption(
        "All four solutions are scored in one common space (R1, Euclidean), so the "
        "comparison is like-for-like. Each algorithm still *fits* in its own native "
        "representation. Native-space scores are shown separately and are not comparable."
    )

    comparison = read_table("T5_2_algorithm_comparison.csv")
    if comparison is not None:
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.warning(
            "**DBSCAN is reported with three numbers.** A silhouette computed after "
            "excluding noise is inflated, because the points the algorithm found hardest "
            "have been removed from the evaluation. Read `silhouette_common_space` "
            "(noise treated as its own cluster) together with `coverage_pct`."
        )

    native = read_table("T_A17_native_space_metrics.csv")
    if native is not None:
        with st.expander("Native-space metrics (NOT comparable with the table above)"):
            st.dataframe(native, use_container_width=True, hide_index=True)

    agreement = read_table("T5_3_algorithm_agreement.csv")
    if agreement is not None:
        st.subheader("Pairwise agreement (ARI)")
        st.dataframe(agreement, use_container_width=True, hide_index=True)

    st.subheader("Centroids")
    choice = st.radio("Solution", ["kmeans", "ward", "kshape", "dbscan"], horizontal=True)
    show_figure({
        "kmeans": "F5_5_kmeans_centroids.png",
        "ward": "F5_7_ward_centroids.png",
        "kshape": "F5_8_kshape_centroids.png",
        "dbscan": "F5_6_dbscan_result.png",
    }[choice])

    columns = st.columns(2)
    with columns[0]:
        show_figure("F5_1_elbow_kmeans.png", "Elbow with detected knee")
    with columns[1]:
        show_figure("F5_2_metrics_vs_k.png", "Metrics against k, with seed variance")

# ---------------------------------------------------------------------------
# 4. Household lookup
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("Household lookup")
    r1 = read_matrix("R1")
    labels = read_labels(primary) if primary else None
    centroids = read_centroids("kmeans")

    if r1 is None or labels is None:
        st.info("Run the pipeline to populate this tab.")
    else:
        household = st.selectbox("LCLid", list(r1.index[:2000]),
                                 help="First 2,000 households, for a responsive demo.")
        profile = r1.loc[household].to_numpy()
        assigned = int(labels.loc[household, "label"])

        profiles = read_table("T6_1_cluster_profiles.csv")
        name = ""
        if profiles is not None:
            named = profiles.set_index("cluster")
            if assigned in named.index:
                name = display_name(named.loc[assigned, "name"])

        columns = st.columns(3)
        columns[0].metric("Assigned cluster", f"{assigned}")
        columns[1].metric("Archetype", name or " - ")
        columns[2].metric("Peak half-hour", slot_to_clock(int(np.argmax(profile))))

        members = labels["label"].to_numpy() == assigned
        profile_chart(
            {"this household": profile,
             "cluster mean": r1.to_numpy()[members].mean(axis=0)},
            "Normalised load (0–1)",
        )

        if centroids is not None:
            st.subheader("Distance to each centroid")
            distances = np.linalg.norm(centroids - profile, axis=1)
            frame = pd.DataFrame({
                "cluster": range(len(distances)),
                "euclidean_distance": np.round(distances, 4),
            }).sort_values("euclidean_distance")
            frame["nearest"] = frame["euclidean_distance"] == frame["euclidean_distance"].min()
            st.dataframe(frame, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 5. Validation
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Validation")

    st.subheader("External validation against ACORN")
    st.info(
        "**Note.** Correspondence between load-shape clusters "
        "and socio-economic classification is expected to be low (ARI 0.01–0.10). Two "
        "findings predicted it before any clustering was run: the ACORN group profiles "
        "correlate at r ≥ 0.987 once normalised - they differ in *level*, not *shape* - "
        "and the ACORN labelling has a silhouette of about −0.01 in PC space. Since the "
        "primary clustering normalises level away by design, it removes precisely the "
        "dimension on which the groups differ."
    )

    external = read_table("T5_4_external_validation.csv")
    if external is not None:
        st.dataframe(external, use_container_width=True, hide_index=True)

    columns = st.columns(2)
    with columns[0]:
        show_figure("F5_11_acorn_contingency.png", "Composition and lift")
    with columns[1]:
        show_figure("F5_12_permutation_null.png", "Permutation null with observed value")

    null = read_table("T5_4c_permutation_null.csv")
    if null is not None:
        st.markdown("**Permutation null** - is the observed value above chance?")
        st.dataframe(null, use_container_width=True, hide_index=True)

    st.subheader("Supervised probe: the information ceiling")
    st.caption(
        "A classifier with full label access, optimising directly for ACORN, gives an "
        "upper bound on the ACORN information recoverable from load shape. If it barely "
        "beats a stratified baseline, no clustering could have recovered a correspondence "
        "that is not in the data."
    )
    probe = read_table("T5_5_supervised_probe.csv")
    if probe is not None:
        st.dataframe(probe, use_container_width=True, hide_index=True)
    interpretation = read_json("external_validation.json")
    if interpretation:
        st.success(interpretation.get("interpretation", ""))

    st.subheader("Stability")
    columns = st.columns([1, 1])
    with columns[0]:
        show_figure("F5_13_stability_jaccard.png", "Bootstrap Jaccard per cluster")
    with columns[1]:
        robustness = read_table("T5_6_stability.csv")
        if robustness is not None:
            st.dataframe(robustness, use_container_width=True, hide_index=True)
            st.caption("ARI against the primary solution under each perturbation. "
                       "1.0 would mean the choice made no difference at all.")
