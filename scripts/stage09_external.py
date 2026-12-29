"""Stage 9 runner: external validation."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load as dl
from src.utils.io import load_labels, load_matrix, save_json, save_table
from src.utils.logging import RunLogger, init_methodology_log, print_environment_banner
from src.utils.seeds import set_global_seeds
from src.validation import external as ex
from src.validation import supervised_probe as sp
from src.viz import figures as fg
from src.viz.style import apply_style


def main() -> None:
    config = load_config()
    set_global_seeds(config["seeds"]["global_seed"])
    init_methodology_log(config)
    apply_style(config)
    print_environment_banner()
    logger = RunLogger(config, "Stage 9")

    primary = config.section("internal_validation")["primary_algorithm"]
    if primary is None:
        raise SystemExit("primary_algorithm not set. Run scripts/stage08_internal.py first.")
    print(f"Primary algorithm: {primary}")

    r1 = load_matrix("R1", config)
    r3 = load_matrix("R3_weighted", config)
    labels = load_labels(primary, config)["label"].reindex(r1.index).to_numpy()
    metadata = dl.load_households(config).reindex(r1.index)
    valid_groups = config.section("external_validation")["acorn_valid_groups"]

    # If the primary solution is DBSCAN, noise points carry label -1. They are not
    # a cluster: Stage 11 profiling excludes them, so Stage 9 must exclude them
    # too, or the two stages would describe different populations and the ARI
    # would be computed against a "cluster" that is by definition the points the
    # algorithm could not assign. The excluded count is reported, as with ACORN.
    n_noise = int((labels == -1).sum())
    if n_noise:
        assigned = labels != -1
        print(f"    excluding {n_noise} noise points (label -1) from external validation, "
              f"consistent with Stage 11 profiling")
        r1 = r1[assigned]
        r3 = r3[assigned]
        metadata = metadata[assigned]
        labels = labels[assigned]

    # -- 9.1 correspondence --------------------------------------------------
    with logger.timed("9.1 ACORN and tariff correspondence"):
        table, detail = ex.build_external_table(labels, metadata, config)
        save_table(table, "T5_4_external_validation.csv", config, logger, also_markdown=True)
        print("\n" + table.to_string(index=False))
        print(f"\nExcluded from ACORN comparison: {detail['n_excluded_acorn']} households "
              f"{detail['excluded_values']}")

        acorn_key = "Acorn_grouped (3 groups)"
        contingency = detail[acorn_key]["contingency"]
        lift = detail[acorn_key]["lift"]
        save_table(contingency.reset_index(), "T_A18_acorn_contingency.csv", config, logger)
        save_table(lift.reset_index(), "T5_4b_acorn_lift.csv", config, logger,
                   also_markdown=True)
        fg.f5_11_acorn_contingency(contingency, config, logger)
        print("\nLift:\n" + lift.to_string())

    # -- 9.2 permutation null ------------------------------------------------
    with logger.timed(f"9.2 permutation null "
                      f"({config.section('external_validation')['permutation_n']} shuffles)"):
        mask = metadata["Acorn_grouped"].isin(valid_groups).to_numpy()
        nulls, null_summary = ex.permutation_null(
            labels[mask], metadata.loc[mask, "Acorn_grouped"].to_numpy(), config
        )
        observed = {m: null_summary[m]["observed"] for m in nulls}
        fg.f5_12_permutation_null(nulls, observed, config, logger)
        null_frame = pd.DataFrame(null_summary).T.round(6)
        save_table(null_frame.reset_index(names="metric"), "T5_4c_permutation_null.csv",
                   config, logger, also_markdown=True)
        print("\n" + null_frame.to_string())

    # -- 9.3 tariff, with the confounding check ------------------------------
    with logger.timed("9.3 tariff correspondence within ACORN strata"):
        stratified = ex.tariff_within_acorn(
            labels[mask], metadata.loc[mask, "stdorToU"].to_numpy(),
            metadata.loc[mask, "Acorn_grouped"].to_numpy(),
        )
        save_table(stratified, "T5_4d_tariff_stratified.csv", config, logger,
                   also_markdown=True)
        print("\n" + stratified.to_string(index=False))

    # -- 9.4 supervised probe -------------------------------------------------
    probe_frames = []
    with logger.timed("9.4 supervised probe (ceiling test)"):
        target = metadata.loc[mask, "Acorn_grouped"]
        for name, matrix in (("R1", r1), ("R3", r3)):
            frame, _ = sp.run_probe(matrix[mask], target, config, name)
            probe_frames.append(frame)
            print(f"\n{name}:\n{frame.to_string(index=False)}")
        probe = pd.concat(probe_frames, ignore_index=True)
        save_table(probe, "T5_5_supervised_probe.csv", config, logger, also_markdown=True)

        scalars = load_matrix("scalars", config)
        importance = sp.feature_importance(scalars[mask], target, config)
        save_table(importance, "T5_5c_probe_feature_importance.csv", config, logger,
                   also_markdown=True)
        print("\nFeature importance:\n" + importance.head(10).to_string(index=False))

        by_family = importance.groupby("family")["importance_mean"].sum().round(5)
        print("\nImportance by family:\n" + by_family.to_string())

    interpretation = sp.interpret(probe, config)
    print(f"\n{interpretation}")
    save_json({"interpretation": interpretation,
               "null_summary": null_summary,
               "n_excluded_acorn": detail["n_excluded_acorn"]},
              "external_validation.json", config)

    ari = null_summary["ari"]["observed"]
    p95 = null_summary["ari"][
        f"null_p{config.section('external_validation')['permutation_percentile']}"
    ]
    p_value = null_summary["ari"]["empirical_p"]


    print(f"\nStage 9 complete in {logger.elapsed:.1f}s")


if __name__ == "__main__":
    main()
