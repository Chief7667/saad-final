"""SciPy drift tests, validation-only model selection/export, and final held-out test evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from bank_marketing_drift.ablation_and_explainability import (
    compute_attribution_rank_correlation,
    compute_integrated_gradients_summary,
    load_selected_validation_hyperparameters,
    run_validation_ablation_study,
)
from bank_marketing_drift.data_pipeline import (
    ENGINEERED_PRE_CALL_NUMERIC_COLUMNS,
    ChronologicalSplit,
    load_experiment_config,
    resolve_project_path,
    split_chronologically,
)
from bank_marketing_drift.eda import reconstruct_chronological_dates
from bank_marketing_drift.inference import (
    OnnxInferenceEngine,
    export_pytorch_model_to_onnx,
    verify_onnx_conformance,
)
from bank_marketing_drift.metrics import (
    compute_selection_overlap,
    evaluate_top_budget_ranking,
    evaluate_within_time_blocks,
    score_previous_success_rule,
    score_random_baseline,
    select_top_fraction_mask,
    summarize_seeded_baseline,
    validate_probability_outputs,
)
from bank_marketing_drift.models import predict_pytorch_probabilities
from bank_marketing_drift.preprocessing import (
    LEAKAGE_DEMO_FEATURE_SET,
    PRIMARY_PRE_CALL_FEATURE_SETS,
    STRICT_PRE_CALL_FEATURE_SETS,
    PreCallPreprocessor,
    PreparedSplitArrays,
    prepare_feature_set_splits,
)
from bank_marketing_drift.train import (
    LogisticTrainingResult,
    PyTorchTrainingResult,
    save_pytorch_checkpoint,
    train_logistic_regression_classifier,
)

TrainedRun = LogisticTrainingResult | PyTorchTrainingResult
COMPLEXITY_RANK: dict[str, int] = {"Logistic Regression": 0, "PyTorch 1-Hidden MLP": 1, "PyTorch 2-Hidden MLP": 2}
PYTORCH_KEY_MAP: dict[str, str] = {"PyTorch 1-Hidden MLP": "mlp_one_hidden", "PyTorch 2-Hidden MLP": "mlp_two_hidden"}
UNSCALED_CONTINUOUS: frozenset[str] = frozenset({"log1p_days_since_previous_contact", "log1p_previous_contacts"})
BINARY_INDICATORS: frozenset[str] = frozenset({"was_previously_contacted", "pdays_not_contacted_code_indicator"})


def _predict_scores(training_run: TrainedRun, feature_matrix: np.ndarray) -> np.ndarray:
    """Generate guardrail-validated probabilities from a frozen Logistic or PyTorch run."""
    if isinstance(training_run, PyTorchTrainingResult):
        raw_probs = predict_pytorch_probabilities(training_run.model, feature_matrix)
    else:
        raw_probs = training_run.model.predict_proba(feature_matrix)[:, 1].astype(np.float64)
    return validate_probability_outputs(raw_probs)


def _get_runs(
    feature_set: str,
    model_family: str,
    logistic_by_set: dict[str, list[LogisticTrainingResult]],
    pytorch_by_key: dict[tuple[str, str], list[PyTorchTrainingResult]],
) -> Sequence[TrainedRun]:
    """Look up frozen seeded training runs for a feature set and model family."""
    if model_family == "Logistic Regression":
        return logistic_by_set[feature_set]
    return pytorch_by_key[(feature_set, PYTORCH_KEY_MAP[model_family])]


def analyze_dates_and_drift(
    cleaned_frame: pd.DataFrame,
    split_data: ChronologicalSplit,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify exact chronological split date ranges and run SciPy KS and chi-square drift tests."""
    dates = reconstruct_chronological_dates(cleaned_frame)
    train_end = len(split_data.train_frame)
    val_end = train_end + len(split_data.validation_frame)
    date_slices = [
        ("train", dates.iloc[:train_end]),
        ("validation", dates.iloc[train_end:val_end]),
        ("test", dates.iloc[val_end:]),
    ]

    date_rows: list[dict[str, Any]] = []
    for split_name, date_series in date_slices:
        year_counts = {
            str(int(year)): int(cnt) for year, cnt in date_series.dt.year.value_counts().sort_index().items()
        }
        date_rows.append(
            {
                "split": split_name,
                "row_count": int(len(date_series)),
                "min_month": date_series.min().strftime("%Y-%m"),
                "max_month": date_series.max().strftime("%Y-%m"),
                "year_row_counts": json.dumps(year_counts),
            }
        )
    date_frame = pd.DataFrame(date_rows)

    drift_rows: list[dict[str, Any]] = []
    for period_label, comp_frame in (("validation", split_data.validation_frame), ("test", split_data.test_frame)):
        for column_name in numeric_columns:
            ks_res = ks_2samp(
                split_data.train_frame[column_name].to_numpy(dtype=float),
                comp_frame[column_name].to_numpy(dtype=float),
            )
            drift_rows.append(
                {
                    "period": period_label,
                    "feature": column_name,
                    "test_name": "KS two-sample",
                    "statistic": round(float(ks_res.statistic), 4),
                    "p_value": float(ks_res.pvalue),
                    "retrain_flag": bool(ks_res.statistic >= 0.20 and ks_res.pvalue < 0.01),
                }
            )
        for column_name in categorical_columns:
            train_counts = split_data.train_frame[column_name].astype(str).value_counts()
            comp_counts = comp_frame[column_name].astype(str).value_counts()
            levels = sorted(set(train_counts.index.tolist()) | set(comp_counts.index.tolist()))
            table = np.array(
                [[int(train_counts.get(lvl, 0)) for lvl in levels], [int(comp_counts.get(lvl, 0)) for lvl in levels]],
                dtype=int,
            )
            chi2_stat, p_val, _, _ = chi2_contingency(table)
            cramers_v = float(np.sqrt(chi2_stat / float(np.sum(table)))) if np.sum(table) > 0 else 0.0
            drift_rows.append(
                {
                    "period": period_label,
                    "feature": column_name,
                    "test_name": "Chi-square (Cramer V)",
                    "statistic": round(cramers_v, 4),
                    "p_value": float(p_val),
                    "retrain_flag": bool(cramers_v >= 0.15 and p_val < 0.01),
                }
            )

    drift_frame = (
        pd.DataFrame(drift_rows).sort_values(["period", "statistic"], ascending=[True, False]).reset_index(drop=True)
    )
    return date_frame, drift_frame


def select_and_export_winners(
    ablation_frame: pd.DataFrame,
    preprocessors_by_set: dict[str, PreCallPreprocessor],
    prepared_by_set: dict[str, PreparedSplitArrays],
    logistic_by_set: dict[str, list[LogisticTrainingResult]],
    pytorch_by_key: dict[tuple[str, str], list[PyTorchTrainingResult]],
    config: dict[str, Any],
    tie_tolerance: float = 0.01,
) -> dict[str, Any]:
    """Select overall and PyTorch winners strictly from validation metrics and export artifacts."""

    def pick_best(allowed_families: tuple[str, ...] | None) -> dict[str, Any]:
        subset = (
            ablation_frame
            if allowed_families is None
            else ablation_frame[ablation_frame["model_family"].isin(allowed_families)]
        )
        max_lift = float(subset["val_within_block_lift_mean"].max())
        near_top = subset[subset["val_within_block_lift_mean"] >= (max_lift - tie_tolerance)].copy()
        near_top["complexity_rank"] = near_top["model_family"].map(COMPLEXITY_RANK)
        winner = near_top.sort_values(
            ["complexity_rank", "val_within_block_lift_std", "val_min_block_lift_mean", "feature_count"],
            ascending=[True, True, False, True],
        ).iloc[0]
        return {
            "feature_set": str(winner["feature_set"]),
            "model_family": str(winner["model_family"]),
            "feature_count": int(winner["feature_count"]),
            "val_within_block_lift_mean": float(winner["val_within_block_lift_mean"]),
            "val_within_block_lift_std": float(winner["val_within_block_lift_std"]),
            "val_min_block_lift_mean": float(winner["val_min_block_lift_mean"]),
            "rationale": (
                f"Maximized validation mean within-block lift (within {tie_tolerance:.2f} Occam tie band favoring "
                "lower complexity, lower seed SD, higher min-block lift, and fewer features)."
            ),
        }

    overall_winner = pick_best(None)
    pytorch_winner = pick_best(("PyTorch 1-Hidden MLP", "PyTorch 2-Hidden MLP"))

    models_dir = resolve_project_path(str(config["artifacts"]["models_dir"]))
    preprocessors_dir = resolve_project_path(str(config["artifacts"]["preprocessors_dir"]))
    models_dir.mkdir(parents=True, exist_ok=True)
    preprocessors_dir.mkdir(parents=True, exist_ok=True)

    overall_run = _get_runs(
        overall_winner["feature_set"], overall_winner["model_family"], logistic_by_set, pytorch_by_key
    )[0]
    overall_prep_path = preprocessors_by_set[overall_winner["feature_set"]].save(
        preprocessors_dir / "final_selected_preprocessor.joblib"
    )
    if isinstance(overall_run, PyTorchTrainingResult):
        overall_model_path = save_pytorch_checkpoint(
            overall_run,
            overall_winner["feature_set"],
            prepared_by_set[overall_winner["feature_set"]].feature_names,
            models_dir / "final_selected_model.pt",
        )
    else:
        overall_model_path = models_dir / "final_selected_model.joblib"
        joblib.dump(overall_run.model, overall_model_path)

    pt_set = pytorch_winner["feature_set"]
    pt_run = pytorch_by_key[(pt_set, PYTORCH_KEY_MAP[pytorch_winner["model_family"]])][0]
    pt_prep = preprocessors_by_set[pt_set]
    pt_prep_path = pt_prep.save(preprocessors_dir / "final_selected_pytorch_preprocessor.joblib")
    pt_ckpt_path = save_pytorch_checkpoint(
        pt_run, pt_set, prepared_by_set[pt_set].feature_names, models_dir / "final_selected_pytorch.pt"
    )
    pt_onnx_path = export_pytorch_model_to_onnx(
        model=pt_run.model,
        input_dimension=pt_run.architecture_config.input_dimension,
        onnx_output_path=models_dir / "final_selected_pytorch.onnx",
        opset_version=int(config["training"]["onnx_opset_version"]),
    )
    onnx_engine = OnnxInferenceEngine(preprocessor=pt_prep, onnx_model_path=pt_onnx_path)
    conformance = verify_onnx_conformance(
        pytorch_model=pt_run.model,
        onnx_engine=onnx_engine,
        feature_matrix=prepared_by_set[pt_set].validation_features,
        tolerance=float(config["training"]["onnx_conformance_tolerance"]),
    )
    if not conformance.passed_conformance:
        raise RuntimeError(f"Final PyTorch ONNX conformance failed: max_diff={conformance.max_absolute_difference:.8f}")

    return {
        "overall_selected_model": overall_winner,
        "pytorch_selected_model": pytorch_winner,
        "exported_files": {
            "overall_model": overall_model_path.name,
            "overall_preprocessor": overall_prep_path.name,
            "pytorch_checkpoint": pt_ckpt_path.name,
            "pytorch_preprocessor": pt_prep_path.name,
            "pytorch_onnx": pt_onnx_path.name,
        },
        "pytorch_onnx_val_conformance": {
            "passed": conformance.passed_conformance,
            "max_abs_diff": conformance.max_absolute_difference,
        },
    }


def evaluate_continuous_robustness(
    training_run: TrainedRun,
    prepared_splits: PreparedSplitArrays,
    raw_test_frame: pd.DataFrame,
    preprocessor: PreCallPreprocessor,
    target_column: str,
    top_fraction: float,
    block_count: int,
    random_seed: int,
    output_plot_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Perturb only continuous numeric features with Gaussian noise and numeric columns with missingness."""
    test_targets = raw_test_frame[target_column].to_numpy(dtype=int)
    rng = np.random.default_rng(random_seed)
    train_stds = np.std(prepared_splits.train_features, axis=0, dtype=np.float64)

    std_continuous = set(preprocessor.feature_spec.continuous_numeric_columns)
    unscaled_continuous = set(preprocessor.feature_spec.unscaled_numeric_columns) & UNSCALED_CONTINUOUS
    std_indices = [idx for idx, name in enumerate(prepared_splits.feature_names) if name in std_continuous]
    unscaled_indices = [idx for idx, name in enumerate(prepared_splits.feature_names) if name in unscaled_continuous]

    records: list[dict[str, Any]] = []
    for noise_level in (0.0, 0.1, 0.25, 0.5, 1.0):
        perturbed = prepared_splits.test_features.copy()
        if noise_level > 0.0:
            for col_idx in std_indices:
                perturbed[:, col_idx] += rng.normal(
                    0.0, noise_level * float(train_stds[col_idx]), size=len(perturbed)
                ).astype(np.float32)
            for col_idx in unscaled_indices:
                noise = rng.normal(0.0, noise_level * float(train_stds[col_idx]), size=len(perturbed)).astype(
                    np.float32
                )
                perturbed[:, col_idx] = np.maximum(0.0, perturbed[:, col_idx] + noise)
        probs = _predict_scores(training_run, perturbed)
        whole = evaluate_top_budget_ranking(test_targets, probs, top_fraction, tie_break_seed=random_seed)
        blocks = evaluate_within_time_blocks(test_targets, probs, block_count, top_fraction, tie_break_seed=random_seed)
        records.append(
            {
                "perturbation": "continuous_gaussian_noise_std",
                "level": noise_level,
                "whole_lift": round(whole.lift_at_budget, 4),
                "within_block_lift": round(blocks.mean_within_block_lift, 4),
            }
        )

    raw_numeric = list(preprocessor.feature_spec.raw_numeric_columns)
    for missing_rate in (0.0, 0.05, 0.10, 0.20, 0.30):
        corrupted = raw_test_frame.copy()
        if missing_rate > 0.0:
            for col_name in raw_numeric:
                corrupted.loc[rng.random(len(corrupted)) < missing_rate, col_name] = np.nan
        imputed_matrix, _ = preprocessor.transform(
            corrupted, allow_missing_imputation=True, raise_on_configured_bounds=True
        )
        probs = _predict_scores(training_run, imputed_matrix)
        whole = evaluate_top_budget_ranking(test_targets, probs, top_fraction, tie_break_seed=random_seed)
        blocks = evaluate_within_time_blocks(test_targets, probs, block_count, top_fraction, tie_break_seed=random_seed)
        records.append(
            {
                "perturbation": "missing_value_fraction",
                "level": missing_rate,
                "whole_lift": round(whole.lift_at_budget, 4),
                "within_block_lift": round(blocks.mean_within_block_lift, 4),
            }
        )

    robustness_frame = pd.DataFrame(records)
    noise_df = robustness_frame[robustness_frame["perturbation"] == "continuous_gaussian_noise_std"]
    miss_df = robustness_frame[robustness_frame["perturbation"] == "missing_value_fraction"]

    figure, (ax_noise, ax_miss) = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)
    ax_noise.plot(noise_df["level"], noise_df["within_block_lift"], marker="o", color="#1f5a99", linewidth=2.0)
    ax_noise.axhline(1.0, color="#888888", linestyle="--", linewidth=1.1, label="Random (1.0x)")
    ax_noise.set_title("Continuous-Feature Gaussian Noise (Test)")
    ax_noise.set_xlabel("Noise Standard Deviation (Training SD Units)")
    ax_noise.set_ylabel("Mean Within-Block Top-10% Lift (Ratio)")
    ax_noise.spines["top"].set_visible(False)
    ax_noise.spines["right"].set_visible(False)
    ax_noise.legend(loc="best", frameon=False)

    ax_miss.plot(miss_df["level"] * 100.0, miss_df["within_block_lift"], marker="s", color="#c85200", linewidth=2.0)
    ax_miss.axhline(1.0, color="#888888", linestyle="--", linewidth=1.1, label="Random (1.0x)")
    ax_miss.set_title("Random Missing Numeric Values Imputed (Test)")
    ax_miss.set_xlabel("Missing Numeric Values Imputed (%)")
    ax_miss.set_ylabel("Mean Within-Block Top-10% Lift (Ratio)")
    ax_miss.spines["top"].set_visible(False)
    ax_miss.spines["right"].set_visible(False)
    ax_miss.legend(loc="best", frameon=False)

    output_plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_plot_path, dpi=200, bbox_inches="tight")
    plt.close(figure)

    audit = {
        "perturbed_standardized_continuous": [prepared_splits.feature_names[idx] for idx in std_indices],
        "perturbed_unscaled_continuous": [prepared_splits.feature_names[idx] for idx in unscaled_indices],
        "excluded_binary_indicators": [name for name in prepared_splits.feature_names if name in BINARY_INDICATORS],
        "excluded_onehot_count": len(prepared_splits.feature_names)
        - len(std_indices)
        - len(unscaled_indices)
        - len([name for name in prepared_splits.feature_names if name in BINARY_INDICATORS]),
    }
    return robustness_frame, audit


def run_fairness_audit(
    test_frame: pd.DataFrame,
    predicted_probabilities: np.ndarray,
    target_column: str,
    top_fraction: float,
    random_seed: int,
) -> pd.DataFrame:
    """Compute top-10% selection rate and subscriber miss rate by age group, job, and marital status."""
    selected = select_top_fraction_mask(predicted_probabilities, top_fraction, tie_break_seed=random_seed)
    audit_df = test_frame[["age", "job", "marital"]].copy()
    audit_df["target"] = test_frame[target_column].to_numpy(dtype=int)
    audit_df["selected"] = selected.astype(int)
    audit_df["age_group"] = pd.cut(
        audit_df["age"], bins=[0, 29, 44, 59, 120], labels=["17-29", "30-44", "45-59", "60+"]
    ).astype(str)

    rows: list[dict[str, Any]] = []
    for attribute in ("age_group", "job", "marital"):
        for group_name, group_df in audit_df.groupby(attribute, sort=True):
            if len(group_df) < 30:
                continue
            positives = int(group_df["target"].sum())
            captured = int(((group_df["target"] == 1) & (group_df["selected"] == 1)).sum())
            miss_rate = round((1.0 - captured / positives) * 100.0, 2) if positives > 0 else None
            rows.append(
                {
                    "attribute": attribute,
                    "group": str(group_name),
                    "count": int(len(group_df)),
                    "base_rate_percent": round(float(group_df["target"].mean() * 100.0), 2),
                    "selection_rate_percent": round(float(group_df["selected"].mean() * 100.0), 2),
                    "subscriber_miss_rate_percent": miss_rate,
                }
            )
    return pd.DataFrame(rows)


def run_drift_and_final_evaluation(config_path: Path | None = None) -> None:
    """Run drift checks, validation-only selection/export, single primary test pass, and diagnostics."""
    config = load_experiment_config(config_path)
    dataset_cfg, split_cfg, eval_cfg = config["dataset"], config["splits"], config["evaluation"]
    reports_dir = resolve_project_path(str(config["artifacts"]["reports_dir"]))
    figures_dir = resolve_project_path(str(config["artifacts"]["figures_dir"]))
    reports_dir.mkdir(parents=True, exist_ok=True)

    selected_hparams = load_selected_validation_hyperparameters(reports_dir)
    cleaned_frame = pd.read_csv(resolve_project_path(str(dataset_cfg["cleaned_csv_path"])))
    split_data = split_chronologically(
        cleaned_frame, float(split_cfg["train_fraction"]), float(split_cfg["validation_fraction"])
    )

    target_col = str(dataset_cfg["target_indicator_column"])
    top_fraction, block_count = float(eval_cfg["top_selection_fraction"]), int(eval_cfg["time_block_count"])
    seeds = [int(seed_val) for seed_val in split_cfg["random_seeds"]]
    primary_seed = seeds[0]

    # Phase 1: Verified date ranges and feature-only SciPy drift tests
    numeric_cols = list(ENGINEERED_PRE_CALL_NUMERIC_COLUMNS) + list(config["features"]["economic_numeric"])
    cat_cols = list(config["features"]["customer_and_campaign_categorical"])
    date_frame, drift_frame = analyze_dates_and_drift(cleaned_frame, split_data, numeric_cols, cat_cols)
    date_frame.to_csv(reports_dir / "split_date_ranges.csv", index=False)
    drift_frame.to_csv(reports_dir / "scipy_drift_tests.csv", index=False)

    print("=== Phase 1: Verified Split Date Ranges and SciPy Drift Tests ===")
    print(date_frame.to_string(index=False))
    test_drift = drift_frame[drift_frame["period"] == "test"]
    print("\nTop 8 Drifted Features (Test vs. Train):")
    print(test_drift.head(8).to_string(index=False))
    print(f"Retrain flags fired: {int(test_drift['retrain_flag'].sum())} / {len(test_drift)} features.")

    # Phase 2: Validation-only training, selection, and frozen artifact export
    ablation_frame, _, preprocessors_by_set, prepared_by_set, pytorch_by_key, logistic_by_set = (
        run_validation_ablation_study(
            split_data.train_frame, split_data.validation_frame, split_data.test_frame, selected_hparams, config
        )
    )
    selection_summary = select_and_export_winners(
        ablation_frame, preprocessors_by_set, prepared_by_set, logistic_by_set, pytorch_by_key, config
    )
    (reports_dir / "final_model_selection.json").write_text(json.dumps(selection_summary, indent=2), encoding="utf-8")
    winner_set = str(selection_summary["overall_selected_model"]["feature_set"])
    winner_family = str(selection_summary["overall_selected_model"]["model_family"])
    print("\n=== Phase 2: Validation-Only Model Selection and Export ===")
    print(json.dumps(selection_summary, indent=2))

    # Phase 3: Single preplanned final test evaluation
    test_targets = split_data.test_frame[target_col].to_numpy(dtype=int)
    rule_vec = score_previous_success_rule(split_data.test_frame, int(dataset_cfg["not_contacted_days_code"]))
    baseline_df = pd.DataFrame(
        [
            summarize_seeded_baseline(
                test_targets,
                "Random Selection",
                {seed_val: score_random_baseline(len(test_targets), seed_val) for seed_val in seeds},
                top_fraction,
                block_count,
            ),
            summarize_seeded_baseline(
                test_targets,
                "Non-ML Previous-Success Rule",
                {seed_val: rule_vec for seed_val in seeds},
                top_fraction,
                block_count,
            ),
        ]
    )
    test_rows: list[dict[str, Any]] = []
    for feature_set in PRIMARY_PRE_CALL_FEATURE_SETS + STRICT_PRE_CALL_FEATURE_SETS:
        splits = prepared_by_set[feature_set]
        for model_family in ("Logistic Regression", "PyTorch 1-Hidden MLP", "PyTorch 2-Hidden MLP"):
            runs = _get_runs(feature_set, model_family, logistic_by_set, pytorch_by_key)
            whole_lifts, within_lifts, whole_precs, roc_aucs = [], [], [], []
            for seed_val, run in zip(seeds, runs, strict=True):
                probs = _predict_scores(run, splits.test_features)
                whole = evaluate_top_budget_ranking(test_targets, probs, top_fraction, tie_break_seed=seed_val)
                blk = evaluate_within_time_blocks(
                    test_targets, probs, block_count, top_fraction, tie_break_seed=seed_val
                )
                whole_lifts.append(whole.lift_at_budget)
                within_lifts.append(blk.mean_within_block_lift)
                whole_precs.append(whole.precision_at_budget * 100.0)
                roc_aucs.append(whole.roc_auc)
            test_rows.append(
                {
                    "feature_set": feature_set,
                    "model_family": model_family,
                    "test_precision_pct": round(float(np.mean(whole_precs)), 2),
                    "test_whole_lift": round(float(np.mean(whole_lifts)), 3),
                    "test_within_lift": round(float(np.mean(within_lifts)), 3),
                    "test_within_std": round(float(np.std(within_lifts, ddof=1)), 3),
                    "test_roc_auc": round(float(np.mean(roc_aucs)), 4),
                }
            )
    test_df = pd.DataFrame(test_rows)
    baseline_df.to_csv(reports_dir / "final_test_baselines.csv", index=False)
    test_df.to_csv(reports_dir / "final_test_ablation_summary.csv", index=False)

    print("\n=== Phase 3: Primary Final Test Evaluation (Single Held-Out Pass) ===")
    print(baseline_df.to_string(index=False))
    print("\n" + test_df.to_string(index=False))

    winning_run = _get_runs(winner_set, winner_family, logistic_by_set, pytorch_by_key)[0]
    winning_probs = _predict_scores(winning_run, prepared_by_set[winner_set].test_features)
    winning_whole = evaluate_top_budget_ranking(test_targets, winning_probs, top_fraction, tie_break_seed=primary_seed)
    winning_blocks = evaluate_within_time_blocks(
        test_targets, winning_probs, block_count, top_fraction, tie_break_seed=primary_seed
    )
    print(
        f"\nWinner ({winner_family} Set {winner_set}) Top-10% Test Confusion: "
        f"TP={winning_whole.subscribers_captured}, FP={winning_whole.false_positives_at_budget}, "
        f"FN={winning_whole.missed_subscribers_at_budget}, TN={winning_whole.true_negatives_at_budget} | "
        f"Subscribers/1k calls={winning_whole.subscribers_per_1000_calls:.1f}"
    )
    print(winning_blocks.block_metrics_frame.to_string(index=False))

    # Phase 4: Secondary post-hoc diagnostics (never used for selection)
    overlap_ab = compute_selection_overlap(
        _predict_scores(logistic_by_set["A"][0], prepared_by_set["A"].test_features),
        _predict_scores(logistic_by_set["B"][0], prepared_by_set["B"].test_features),
        top_fraction,
        tie_break_seed=primary_seed,
    )
    ig_val = compute_integrated_gradients_summary(
        pytorch_by_key[("B", "mlp_one_hidden")][0].model,
        prepared_by_set["B"].validation_features,
        prepared_by_set["B"].feature_names,
        preprocessors_by_set["B"].feature_spec.categorical_columns,
    )
    ig_test = compute_integrated_gradients_summary(
        pytorch_by_key[("B", "mlp_one_hidden")][0].model,
        prepared_by_set["B"].test_features,
        prepared_by_set["B"].feature_names,
        preprocessors_by_set["B"].feature_spec.categorical_columns,
    )
    ig_corr = compute_attribution_rank_correlation(
        ig_val.group_attribution_frame, "mean_abs_attribution", ig_test.group_attribution_frame, "mean_abs_attribution"
    )
    robustness_df, robust_audit = evaluate_continuous_robustness(
        winning_run,
        prepared_by_set[winner_set],
        split_data.test_frame,
        preprocessors_by_set[winner_set],
        target_col,
        top_fraction,
        block_count,
        primary_seed,
        figures_dir / "final_test_robustness.png",
    )
    fairness_df = run_fairness_audit(split_data.test_frame, winning_probs, target_col, top_fraction, primary_seed)
    robustness_df.to_csv(reports_dir / "final_test_robustness.csv", index=False)
    fairness_df.to_csv(reports_dir / "final_test_fairness_audit.csv", index=False)

    _, leak_splits = prepare_feature_set_splits(
        split_data.train_frame,
        split_data.validation_frame,
        split_data.test_frame,
        LEAKAGE_DEMO_FEATURE_SET,
        config,
        allow_leakage_features=True,
    )
    leak_run = train_logistic_regression_classifier(
        leak_splits,
        float(selected_hparams["best_logistic_inverse_regularization"]),
        int(config["training"]["logistic_max_iterations"]),
        primary_seed,
        top_fraction,
        block_count,
    )
    leak_probs = _predict_scores(leak_run, leak_splits.test_features)
    set_b_probs = _predict_scores(logistic_by_set["B"][0], prepared_by_set["B"].test_features)
    leak_summary = {
        "set_b_pre_call_within_lift": round(
            evaluate_within_time_blocks(
                test_targets, set_b_probs, block_count, top_fraction, primary_seed
            ).mean_within_block_lift,
            4,
        ),
        "set_b_pre_call_roc_auc": round(
            evaluate_top_budget_ranking(test_targets, set_b_probs, top_fraction, primary_seed).roc_auc, 4
        ),
        "set_b_with_duration_within_lift": round(
            evaluate_within_time_blocks(
                test_targets, leak_probs, block_count, top_fraction, primary_seed
            ).mean_within_block_lift,
            4,
        ),
        "set_b_with_duration_roc_auc": round(
            evaluate_top_budget_ranking(test_targets, leak_probs, top_fraction, primary_seed).roc_auc, 4
        ),
    }
    (reports_dir / "leakage_demo_comparison.json").write_text(json.dumps(leak_summary, indent=2), encoding="utf-8")

    print("\n=== Phase 4: Secondary Test Diagnostics ===")
    print(
        f"A vs B Test Selection Difference (Logistic): "
        f"{overlap_ab.different_customer_fraction * 100.0:.2f}% different "
        f"(Jaccard {overlap_ab.jaccard_similarity:.3f})"
    )
    print(f"Captum IG Val vs Test Rank Correlation (Set B 1-Hidden MLP): {ig_corr:.4f}")
    print(f"Robustness Perturbation Audit: {json.dumps(robust_audit)}")
    print(robustness_df.to_string(index=False))
    print("\nFairness Audit (n >= 30):")
    print(fairness_df.to_string(index=False))
    print("\nLeakage Demo (Post-Call duration vs Pre-Call Set B):")
    print(json.dumps(leak_summary, indent=2))


if __name__ == "__main__":
    run_drift_and_final_evaluation()
