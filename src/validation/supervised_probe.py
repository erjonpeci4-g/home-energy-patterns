"""Stage 9.4: the supervised probe, or ceiling test."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import Config


def build_model(name: str, seed: int):
    """Construct one probe model."""
    if name == "logistic":
        # No `multi_class` argument: it was deprecated in scikit-learn 1.5 and
        # removed in 1.7. With the default lbfgs solver a multi-class target now
        # always uses the multinomial formulation, which is what was wanted here.
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed),
        )
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed)
    raise ValueError(f"unknown probe model: {name}")


def run_probe(
    features: pd.DataFrame, target: pd.Series, config: Config, representation: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cross-validated ceiling test for one representation."""
    settings = config.section("external_validation")["supervised_probe"]
    seed = config["seeds"]["global_seed"]
    splitter = StratifiedKFold(n_splits=settings["cv_folds"], shuffle=True, random_state=seed)

    X = features.to_numpy(dtype=np.float64)
    y = target.to_numpy()

    rows: list[dict[str, Any]] = []
    detail: dict[str, Any] = {}

    # Baseline first, so every model is read against it rather than in isolation.
    baseline = DummyClassifier(strategy="stratified", random_state=seed)
    baseline_pred = cross_val_predict(baseline, X, y, cv=splitter)
    rows.append({
        "representation": representation, "model": "stratified_baseline",
        "macro_f1": round(float(f1_score(y, baseline_pred, average="macro")), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, baseline_pred)), 4),
    })

    for model_name in settings["models"]:
        model = build_model(model_name, seed)
        predictions = cross_val_predict(model, X, y, cv=splitter)
        rows.append({
            "representation": representation, "model": model_name,
            "macro_f1": round(float(f1_score(y, predictions, average="macro")), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, predictions)), 4),
        })
        detail[f"{representation}_{model_name}_predictions"] = predictions

    frame = pd.DataFrame(rows)
    base_f1 = float(frame.loc[frame["model"] == "stratified_baseline", "macro_f1"].iloc[0])
    frame["macro_f1_over_baseline"] = (frame["macro_f1"] - base_f1).round(4)
    frame["relative_gain_pct"] = (100 * (frame["macro_f1"] - base_f1) / base_f1).round(2)
    return frame, detail


def feature_importance(
    features: pd.DataFrame, target: pd.Series, config: Config, n_repeats: int = 5,
) -> pd.DataFrame:
    """Permutation importance, to see *what* the probe leans on."""
    from sklearn.inspection import permutation_importance

    seed = config["seeds"]["global_seed"]
    X = features.to_numpy(dtype=np.float64)
    y = target.to_numpy()

    model = HistGradientBoostingClassifier(random_state=seed).fit(X, y)
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=seed,
        scoring="balanced_accuracy",
    )
    frame = pd.DataFrame({
        "feature": features.columns,
        "importance_mean": np.round(result.importances_mean, 5),
        "importance_sd": np.round(result.importances_std, 5),
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    magnitude_like = {"mean_daily_kwh", "base_load_share", "load_factor", "daily_cv"}
    frame["family"] = np.where(
        frame["feature"].isin(magnitude_like), "magnitude-adjacent",
        np.where(frame["feature"].str.contains("share|peak|entropy"), "timing", "other"),
    )
    return frame


def interpret(probe_results: pd.DataFrame, config: Config) -> str:
    """Turn the probe numbers into the sentence Chapter 5.7 should contain."""
    baseline = float(
        probe_results.loc[probe_results["model"] == "stratified_baseline", "macro_f1"].max()
    )
    best_row = probe_results[probe_results["model"] != "stratified_baseline"].nlargest(
        1, "macro_f1"
    ).iloc[0]
    best = float(best_row["macro_f1"])
    gain = best - baseline

    if gain < 0.05:
        verdict = (
            "The ceiling is low. A model with full label access, optimising directly for this "
            "target, barely outperforms a stratified random classifier. Load shape therefore "
            "carries very little ACORN information, and the weak unsupervised correspondence "
            "reflects a genuine limit in the signal rather than a weak clustering: no method "
            "could have recovered a correspondence that is not present in the data."
        )
    elif gain < 0.15:
        verdict = (
            "The ceiling is modest. A supervised model with full label access recovers some "
            "ACORN signal from load shape, but far from a reliable prediction. The unsupervised "
            "clustering, which never sees the labels, should be expected to recover only a "
            "fraction of that, so a low ARI is consistent with the available signal."
        )
    else:
        verdict = (
            "The ceiling is substantial. A supervised model recovers appreciable ACORN signal "
            "from load shape, so a very low unsupervised ARI would indicate that the clustering "
            "is not capturing structure the data contains. This warrants investigation of the "
            "representation rather than acceptance of the null result."
        )

    return (
        f"Best probe: {best_row['model']} on {best_row['representation']}, macro-F1 {best:.4f} "
        f"against a stratified baseline of {baseline:.4f} (absolute gain {gain:+.4f}, "
        f"balanced accuracy {best_row['balanced_accuracy']:.4f}). {verdict}"
    )
