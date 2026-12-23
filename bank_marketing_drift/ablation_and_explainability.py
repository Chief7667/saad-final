"""Validation-stage feature-set ablation, selection overlap, and early Captum explainability."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from matplotlib.figure import Figure
from scipy.stats import spearmanr
from torch import nn

from bank_marketing_drift.data_pipeline import (
    load_experiment_config,
    resolve_project_path,
    split_chronologically,
)
from bank_marketing_drift.eda import HUMAN_READABLE_LABELS
from bank_marketing_drift.metrics import (
    compute_selection_overlap,
    score_previous_success_rule,
    summarize_seeded_baseline,
)
from bank_marketing_drift.models import (
    NeuralArchitectureConfig,
    deserialize_architecture_config,
    select_compute_device,
)
from bank_marketing_drift.preprocessing import (
    PRIMARY_PRE_CALL_FEATURE_SETS,
    STRICT_PRE_CALL_FEATURE_SETS,
    PreCallPreprocessor,
    PreparedSplitArrays,
    prepare_feature_set_splits,
)
from bank_marketing_drift.train import (
    LogisticTrainingResult,
    PyTorchTrainingResult,
    TrainingHyperparameters,
    train_logistic_regression_classifier,
    train_pytorch_classifier,
)

GROUP_DISPLAY_LABELS: dict[str, str] = {
    **HUMAN_READABLE_LABELS,
    "log1p_days_since_previous_contact": "Log(1 + Clean Recency Days)",
}


@dataclass(frozen=True)
class IntegratedGradientsSummary:
    """Feature-group Integrated Gradients summary and convergence diagnostics."""

    group_attribution_frame: pd.DataFrame
    max_convergence_delta: float
    mean_convergence_delta: float
    sample_count: int


def load_selected_validation_hyperparameters(reports_dir: Path) -> dict[str, Any]:
    """Load the validation-tuned logistic and PyTorch hyperparameters saved by train.py."""
    summary_path = reports_dir / "selected_validation_hyperparameters.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing {summary_path}. Run 'python -m bank_marketing_drift.train' before Module 8."
        )
    parsed_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(parsed_payload, dict):
        raise ValueError(f"Expected JSON mapping in {summary_path}.")
    return parsed_payload


def _build_hyperparameters_from_dict(hparam_mapping: dict[str, Any]) -> TrainingHyperparameters:
    """Reconstruct TrainingHyperparameters from saved JSON values."""
    return TrainingHyperparameters(
        learning_rate=float(hparam_mapping["learning_rate"]),
        weight_decay=float(hparam_mapping["weight_decay"]),
        batch_size=int(hparam_mapping["batch_size"]),
        max_epochs=int(hparam_mapping["max_epochs"]),
        early_stopping_patience=int(hparam_mapping["early_stopping_patience"]),
    )


def map_encoded_feature_to_group(
    encoded_feature_name: str,
    categorical_columns: tuple[str, ...],
) -> str:
    """Map an encoded column name back to its source numeric feature or categorical column group."""
    for categorical_column in categorical_columns:
        column_prefix = f"{categorical_column}_"
        if encoded_feature_name.startswith(column_prefix):
            return categorical_column
    return encoded_feature_name


def compute_integrated_gradients_summary(
    model: nn.Module,
    feature_matrix: np.ndarray,
    feature_names: list[str],
    categorical_columns: tuple[str, ...],
    max_sample_count: int = 1000,
    integration_steps: int = 50,
) -> IntegratedGradientsSummary:
    """Compute Captum Integrated Gradients on evenly spaced rows and aggregate by source feature group."""
    compute_device = select_compute_device()
    model.eval()

    row_count = int(feature_matrix.shape[0])
    if row_count > max_sample_count:
        selected_indices = np.linspace(0, row_count - 1, num=max_sample_count, dtype=int)
        sampled_matrix = feature_matrix[selected_indices]
    else:
        sampled_matrix = feature_matrix

    input_tensor = torch.from_numpy(np.ascontiguousarray(sampled_matrix, dtype=np.float32)).to(compute_device)
    baseline_tensor = torch.zeros_like(input_tensor)

    integrated_gradients = IntegratedGradients(model)
    attributions_tensor, convergence_delta_tensor = integrated_gradients.attribute(
        input_tensor,
        baselines=baseline_tensor,
        target=0,
        n_steps=integration_steps,
        return_convergence_delta=True,
    )

    attributions_array = attributions_tensor.detach().cpu().numpy().astype(np.float64)
    delta_array = np.abs(convergence_delta_tensor.detach().cpu().numpy().astype(np.float64))

    group_to_indices: dict[str, list[int]] = {}
    for feature_index, feature_name in enumerate(feature_names):
        group_name = map_encoded_feature_to_group(feature_name, categorical_columns)
        group_to_indices.setdefault(group_name, []).append(feature_index)

    group_records: list[dict[str, Any]] = []
    for group_name, column_indices in group_to_indices.items():
        # Summing signed attributions across one-hot levels preserves the completeness axiom per row.
        grouped_sample_attributions = np.sum(attributions_array[:, column_indices], axis=1)
        group_records.append(
            {
                "feature_group": group_name,
                "display_label": GROUP_DISPLAY_LABELS.get(group_name, group_name),
                "mean_abs_attribution": float(np.mean(np.abs(grouped_sample_attributions))),
                "mean_signed_attribution": float(np.mean(grouped_sample_attributions)),
                "std_abs_attribution": float(np.std(np.abs(grouped_sample_attributions), ddof=1)),
            }
        )

    group_frame = (
        pd.DataFrame(group_records)
        .sort_values("mean_abs_attribution", ascending=False)
        .reset_index(drop=True)
    )
    return IntegratedGradientsSummary(
        group_attribution_frame=group_frame,
        max_convergence_delta=float(np.max(delta_array)),
        mean_convergence_delta=float(np.mean(delta_array)),
        sample_count=int(sampled_matrix.shape[0]),
    )


def compute_logistic_surrogate_group_importance(
    logistic_result: LogisticTrainingResult,
    feature_matrix: np.ndarray,
    feature_names: list[str],
    categorical_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Compute mean absolute linear logit contributions per source feature group as a surrogate baseline."""
    coefficients = logistic_result.model.coef_.reshape(-1).astype(np.float64)
    linear_contributions = feature_matrix.astype(np.float64) * coefficients[np.newaxis, :]

    group_to_indices: dict[str, list[int]] = {}
    for feature_index, feature_name in enumerate(feature_names):
        group_name = map_encoded_feature_to_group(feature_name, categorical_columns)
        group_to_indices.setdefault(group_name, []).append(feature_index)

    records: list[dict[str, Any]] = []
    for group_name, column_indices in group_to_indices.items():
        grouped_contributions = np.sum(linear_contributions[:, column_indices], axis=1)
        records.append(
            {
                "feature_group": group_name,
                "display_label": GROUP_DISPLAY_LABELS.get(group_name, group_name),
                "mean_abs_linear_contribution": float(np.mean(np.abs(grouped_contributions))),
            }
        )
    return (
        pd.DataFrame(records)
        .sort_values("mean_abs_linear_contribution", ascending=False)
        .reset_index(drop=True)
    )


def compute_attribution_rank_correlation(
    first_frame: pd.DataFrame,
    first_value_column: str,
    second_frame: pd.DataFrame,
    second_value_column: str,
) -> float:
    """Compute Spearman rank correlation between two feature-group importance tables."""
    left_frame = first_frame[["feature_group", first_value_column]].rename(
        columns={first_value_column: "first_importance_value"}
    )
    right_frame = second_frame[["feature_group", second_value_column]].rename(
        columns={second_value_column: "second_importance_value"}
    )
    merged_frame = left_frame.merge(right_frame, on="feature_group", how="inner")
    correlation_result = spearmanr(
        merged_frame["first_importance_value"].to_numpy(dtype=float),
        merged_frame["second_importance_value"].to_numpy(dtype=float),
    )
    return float(correlation_result.statistic)


def run_validation_ablation_study(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    selected_hparams: dict[str, Any],
    config: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, PreCallPreprocessor],
    dict[str, PreparedSplitArrays],
    dict[tuple[str, str], list[PyTorchTrainingResult]],
    dict[str, list[LogisticTrainingResult]],
]:
    """Train and evaluate Logistic, 1-Hidden MLP, and 2-Hidden MLP across A, B, C, A_strict, and B_strict."""
    seeds = [int(seed_value) for seed_value in config["splits"]["random_seeds"]]
    top_fraction = float(config["evaluation"]["top_selection_fraction"])
    block_count = int(config["evaluation"]["time_block_count"])
    logistic_max_iter = int(config["training"]["logistic_max_iterations"])
    best_logistic_strength = float(selected_hparams["best_logistic_inverse_regularization"])

    single_arch_template = deserialize_architecture_config(selected_hparams["single_layer_architecture"])
    single_hparams = _build_hyperparameters_from_dict(selected_hparams["single_layer_hyperparameters"])
    two_arch_template = deserialize_architecture_config(selected_hparams["two_layer_architecture"])
    two_hparams = _build_hyperparameters_from_dict(selected_hparams["two_layer_hyperparameters"])

    ablation_feature_sets = PRIMARY_PRE_CALL_FEATURE_SETS + STRICT_PRE_CALL_FEATURE_SETS
    preprocessors_by_set: dict[str, PreCallPreprocessor] = {}
    prepared_by_set: dict[str, PreparedSplitArrays] = {}
    pytorch_runs_by_key: dict[tuple[str, str], list[PyTorchTrainingResult]] = {}
    logistic_runs_by_set: dict[str, list[LogisticTrainingResult]] = {}

    summary_rows: list[dict[str, Any]] = []

    for feature_set_name in ablation_feature_sets:
        preprocessor, prepared_splits = prepare_feature_set_splits(
            train_frame=train_frame,
            validation_frame=validation_frame,
            test_frame=test_frame,
            feature_set_name=feature_set_name,
            config=config,
        )
        preprocessors_by_set[feature_set_name] = preprocessor
        prepared_by_set[feature_set_name] = prepared_splits
        input_dimension = int(prepared_splits.train_features.shape[1])

        single_arch = NeuralArchitectureConfig(
            architecture_name=single_arch_template.architecture_name,
            input_dimension=input_dimension,
            hidden_dimensions=single_arch_template.hidden_dimensions,
            dropout_rate=single_arch_template.dropout_rate,
        )
        two_arch = NeuralArchitectureConfig(
            architecture_name=two_arch_template.architecture_name,
            input_dimension=input_dimension,
            hidden_dimensions=two_arch_template.hidden_dimensions,
            dropout_rate=two_arch_template.dropout_rate,
        )

        logistic_runs: list[LogisticTrainingResult] = []
        single_runs: list[PyTorchTrainingResult] = []
        two_runs: list[PyTorchTrainingResult] = []

        for seed_value in seeds:
            logistic_runs.append(
                train_logistic_regression_classifier(
                    prepared_splits=prepared_splits,
                    inverse_regularization_strength=best_logistic_strength,
                    max_iterations=logistic_max_iter,
                    random_seed=seed_value,
                    top_selection_fraction=top_fraction,
                    time_block_count=block_count,
                )
            )
            single_runs.append(
                train_pytorch_classifier(
                    prepared_splits=prepared_splits,
                    architecture_config=single_arch,
                    hyperparameters=single_hparams,
                    random_seed=seed_value,
                    top_selection_fraction=top_fraction,
                    time_block_count=block_count,
                )
            )
            two_runs.append(
                train_pytorch_classifier(
                    prepared_splits=prepared_splits,
                    architecture_config=two_arch,
                    hyperparameters=two_hparams,
                    random_seed=seed_value,
                    top_selection_fraction=top_fraction,
                    time_block_count=block_count,
                )
            )

        logistic_runs_by_set[feature_set_name] = logistic_runs
        pytorch_runs_by_key[(feature_set_name, "mlp_one_hidden")] = single_runs
        pytorch_runs_by_key[(feature_set_name, "mlp_two_hidden")] = two_runs

        model_run_groups: list[tuple[str, list[LogisticTrainingResult] | list[PyTorchTrainingResult]]] = [
            ("Logistic Regression", logistic_runs),
            ("PyTorch 1-Hidden MLP", single_runs),
            ("PyTorch 2-Hidden MLP", two_runs),
        ]
        for model_label, model_runs in model_run_groups:
            whole_precisions = [run.validation_whole_metrics.precision_at_budget * 100.0 for run in model_runs]
            whole_captures = [run.validation_whole_metrics.subscribers_captured for run in model_runs]
            whole_lifts = [run.validation_whole_metrics.lift_at_budget for run in model_runs]
            within_lifts = [run.validation_block_summary.mean_within_block_lift for run in model_runs]
            min_block_lifts = [run.validation_block_summary.min_within_block_lift for run in model_runs]
            roc_aucs = [run.validation_whole_metrics.roc_auc for run in model_runs]
            pr_aucs = [run.validation_whole_metrics.pr_auc for run in model_runs]

            summary_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model_family": model_label,
                    "feature_count": input_dimension,
                    "val_whole_precision_mean_percent": round(float(np.mean(whole_precisions)), 2),
                    "val_whole_captured_mean": round(float(np.mean(whole_captures)), 1),
                    "val_whole_lift_mean": round(float(np.mean(whole_lifts)), 3),
                    "val_whole_lift_std": round(float(np.std(whole_lifts, ddof=1)), 3),
                    "val_within_block_lift_mean": round(float(np.mean(within_lifts)), 3),
                    "val_within_block_lift_std": round(float(np.std(within_lifts, ddof=1)), 3),
                    "val_min_block_lift_mean": round(float(np.mean(min_block_lifts)), 3),
                    "val_roc_auc_mean": round(float(np.mean(roc_aucs)), 4),
                    "val_pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
                }
            )

    overlap_rows: list[dict[str, Any]] = []
    for model_label, set_a_runs, set_b_runs in (
        ("Logistic Regression", logistic_runs_by_set["A"], logistic_runs_by_set["B"]),
        (
            "PyTorch 1-Hidden MLP",
            pytorch_runs_by_key[("A", "mlp_one_hidden")],
            pytorch_runs_by_key[("B", "mlp_one_hidden")],
        ),
        (
            "PyTorch 2-Hidden MLP",
            pytorch_runs_by_key[("A", "mlp_two_hidden")],
            pytorch_runs_by_key[("B", "mlp_two_hidden")],
        ),
    ):
        overlap_percents: list[float] = []
        different_percents: list[float] = []
        jaccards: list[float] = []
        for seed_index, seed_value in enumerate(seeds):
            overlap_report = compute_selection_overlap(
                first_model_scores=set_a_runs[seed_index].validation_probabilities,
                second_model_scores=set_b_runs[seed_index].validation_probabilities,
                top_selection_fraction=top_fraction,
                tie_break_seed=seed_value,
            )
            overlap_percents.append(overlap_report.overlap_fraction * 100.0)
            different_percents.append(overlap_report.different_customer_fraction * 100.0)
            jaccards.append(overlap_report.jaccard_similarity)

        overlap_rows.append(
            {
                "model_family": model_label,
                "shared_top10_percent_mean": round(float(np.mean(overlap_percents)), 2),
                "different_top10_percent_mean": round(float(np.mean(different_percents)), 2),
                "different_top10_percent_std": round(float(np.std(different_percents, ddof=1)), 2),
                "jaccard_similarity_mean": round(float(np.mean(jaccards)), 3),
            }
        )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(overlap_rows),
        preprocessors_by_set,
        prepared_by_set,
        pytorch_runs_by_key,
        logistic_runs_by_set,
    )


def plot_validation_ablation_comparison(
    ablation_frame: pd.DataFrame,
    non_ml_within_block_lift: float,
    lift_goal: float,
    output_path: Path,
) -> Figure:
    """Plot validation mean within-block top-10% lift across feature sets and model families."""
    feature_set_order = ["A", "B", "C", "A_strict", "B_strict"]
    feature_set_labels = [
        "Set A\n(Customer + Campaign)",
        "Set B\n(A + Economic)",
        "Set C\n(Economic Only)",
        "Set A Strict\n(No Ambiguous)",
        "Set B Strict\n(No Ambiguous + Econ)",
    ]
    model_styles = [
        ("Logistic Regression", "#6c8ebf"),
        ("PyTorch 1-Hidden MLP", "#1f5a99"),
        ("PyTorch 2-Hidden MLP", "#c85200"),
    ]

    bar_positions = np.arange(len(feature_set_order), dtype=float)
    bar_width = 0.25

    figure, chart_axis = plt.subplots(figsize=(11.4, 5.4))
    for offset_index, (model_label, bar_color) in enumerate(model_styles):
        model_subset = ablation_frame[ablation_frame["model_family"] == model_label].set_index("feature_set")
        means = [float(model_subset.loc[name, "val_within_block_lift_mean"]) for name in feature_set_order]
        stds = [float(model_subset.loc[name, "val_within_block_lift_std"]) for name in feature_set_order]
        shifted_positions = bar_positions + (offset_index - 1) * bar_width

        chart_axis.bar(
            shifted_positions,
            means,
            width=bar_width,
            yerr=stds,
            capsize=3.5,
            color=bar_color,
            label=model_label,
            error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
        )

    chart_axis.axhline(
        lift_goal,
        color="#2a8a56",
        linestyle="--",
        linewidth=1.5,
        label=f"Target Lift ({lift_goal:.2f}x)",
    )
    chart_axis.axhline(
        non_ml_within_block_lift,
        color="#555555",
        linestyle=":",
        linewidth=1.5,
        label=f"Non-ML Rule ({non_ml_within_block_lift:.2f}x)",
    )
    chart_axis.axhline(1.0, color="#999999", linestyle="-.", linewidth=1.0, label="Random Selection (1.00x)")

    chart_axis.set_xticks(bar_positions)
    chart_axis.set_xticklabels(feature_set_labels, fontsize=9)
    chart_axis.set_ylabel("Validation Mean Within-Block Top-10% Lift (Ratio)")
    chart_axis.set_xlabel("Pre-Call Feature Set")
    chart_axis.set_title(
        "Validation Within-Block Ranking Lift Across Feature Sets (Mean +/- 1 SD Over 3 Seeds)",
        pad=32,
    )
    chart_axis.spines["top"].set_visible(False)
    chart_axis.spines["right"].set_visible(False)
    chart_axis.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure


def plot_early_explainability_comparison(
    seed_aggregated_ig_frame: pd.DataFrame,
    economic_columns: set[str],
    output_path: Path,
    top_group_count: int = 10,
) -> Figure:
    """Plot top validation Integrated Gradients feature groups with across-seed uncertainty bars."""
    top_frame = seed_aggregated_ig_frame.head(top_group_count).iloc[::-1]
    bar_colors = [
        "#c85200" if group_name in economic_columns else "#1f5a99"
        for group_name in top_frame["feature_group"].to_list()
    ]

    figure, bar_axis = plt.subplots(figsize=(10.2, 5.6), constrained_layout=True)
    bar_axis.barh(
        top_frame["display_label"],
        top_frame["mean_abs_ig_across_seeds"],
        xerr=top_frame["std_abs_ig_across_seeds"],
        capsize=3.5,
        color=bar_colors,
        error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
    )
    bar_axis.set_xlabel("Mean Absolute Integrated Gradients Attribution (Logit Units)")
    bar_axis.set_ylabel("Pre-Call Feature Group")
    bar_axis.set_title(
        "Early Validation Explainability: Feature Set B 1-Hidden MLP (Mean +/- 1 SD Across 3 Seeds)"
    )
    bar_axis.spines["top"].set_visible(False)
    bar_axis.spines["right"].set_visible(False)

    customer_patch = plt.Rectangle((0, 0), 1, 1, color="#1f5a99")
    economic_patch = plt.Rectangle((0, 0), 1, 1, color="#c85200")
    bar_axis.legend(
        [customer_patch, economic_patch],
        ["Customer and Campaign Features", "Economic Indicators"],
        loc="lower right",
        frameon=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure


def run_ablation_and_early_explainability(config_path: Path | None = None) -> None:
    """Run validation ablation, selection overlap, and early Captum explainability on candidate models."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]
    evaluation_config = config["evaluation"]
    artifact_config = config["artifacts"]
    feature_config = config["features"]

    reports_dir = resolve_project_path(str(artifact_config["reports_dir"]))
    figures_dir = resolve_project_path(str(artifact_config["figures_dir"]))
    selected_hparams = load_selected_validation_hyperparameters(reports_dir)

    cleaned_frame = pd.read_csv(resolve_project_path(str(dataset_config["cleaned_csv_path"])))
    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )

    (
        ablation_frame,
        overlap_frame,
        preprocessors_by_set,
        prepared_by_set,
        pytorch_runs_by_key,
        logistic_runs_by_set,
    ) = run_validation_ablation_study(
        train_frame=split_data.train_frame,
        validation_frame=split_data.validation_frame,
        test_frame=split_data.test_frame,
        selected_hparams=selected_hparams,
        config=config,
    )

    validation_targets = split_data.validation_frame[str(dataset_config["target_indicator_column"])].to_numpy(dtype=int)
    rule_scores = score_previous_success_rule(
        split_data.validation_frame,
        not_contacted_days_code=int(dataset_config["not_contacted_days_code"]),
    )
    seeds = [int(seed_value) for seed_value in split_config["random_seeds"]]
    rule_summary = summarize_seeded_baseline(
        binary_targets=validation_targets,
        baseline_name="Non-ML Rule",
        scores_by_seed={seed_value: rule_scores for seed_value in seeds},
        top_selection_fraction=float(evaluation_config["top_selection_fraction"]),
        time_block_count=int(evaluation_config["time_block_count"]),
    )
    non_ml_within_block_lift = float(rule_summary["within_block_lift_mean"])

    set_b_prepared = prepared_by_set["B"]
    set_b_categorical_columns = preprocessors_by_set["B"].feature_spec.categorical_columns
    set_b_single_runs = pytorch_runs_by_key[("B", "mlp_one_hidden")]
    set_b_two_runs = pytorch_runs_by_key[("B", "mlp_two_hidden")]
    set_b_logistic_run = logistic_runs_by_set["B"][0]

    single_seed_ig_summaries = [
        compute_integrated_gradients_summary(
            model=run.model,
            feature_matrix=set_b_prepared.validation_features,
            feature_names=set_b_prepared.feature_names,
            categorical_columns=set_b_categorical_columns,
        )
        for run in set_b_single_runs
    ]
    two_layer_ig_summary = compute_integrated_gradients_summary(
        model=set_b_two_runs[0].model,
        feature_matrix=set_b_prepared.validation_features,
        feature_names=set_b_prepared.feature_names,
        categorical_columns=set_b_categorical_columns,
    )
    logistic_surrogate_frame = compute_logistic_surrogate_group_importance(
        logistic_result=set_b_logistic_run,
        feature_matrix=set_b_prepared.validation_features,
        feature_names=set_b_prepared.feature_names,
        categorical_columns=set_b_categorical_columns,
    )

    combined_seed_frames: list[pd.DataFrame] = []
    for seed_value, ig_summary in zip(seeds, single_seed_ig_summaries, strict=True):
        seed_frame = ig_summary.group_attribution_frame[["feature_group", "display_label", "mean_abs_attribution"]]
        combined_seed_frames.append(seed_frame.assign(random_seed=seed_value))

    stacked_seed_ig = pd.concat(combined_seed_frames, ignore_index=True)
    seed_aggregated_ig_frame = (
        stacked_seed_ig.groupby(["feature_group", "display_label"], as_index=False)
        .agg(
            mean_abs_ig_across_seeds=("mean_abs_attribution", "mean"),
            std_abs_ig_across_seeds=("mean_abs_attribution", "std"),
        )
        .sort_values("mean_abs_ig_across_seeds", ascending=False)
        .reset_index(drop=True)
    )

    seed_pair_correlations = [
        compute_attribution_rank_correlation(
            single_seed_ig_summaries[first_index].group_attribution_frame,
            "mean_abs_attribution",
            single_seed_ig_summaries[second_index].group_attribution_frame,
            "mean_abs_attribution",
        )
        for first_index, second_index in ((0, 1), (0, 2), (1, 2))
    ]
    arch_rank_correlation = compute_attribution_rank_correlation(
        single_seed_ig_summaries[0].group_attribution_frame,
        "mean_abs_attribution",
        two_layer_ig_summary.group_attribution_frame,
        "mean_abs_attribution",
    )
    surrogate_rank_correlation = compute_attribution_rank_correlation(
        single_seed_ig_summaries[0].group_attribution_frame,
        "mean_abs_attribution",
        logistic_surrogate_frame,
        "mean_abs_linear_contribution",
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    ablation_csv_path = reports_dir / "validation_ablation_summary.csv"
    overlap_csv_path = reports_dir / "validation_selection_overlap.csv"
    early_ig_csv_path = reports_dir / "validation_early_ig_summary.csv"

    ablation_frame.to_csv(ablation_csv_path, index=False)
    overlap_frame.to_csv(overlap_csv_path, index=False)
    seed_aggregated_ig_frame.to_csv(early_ig_csv_path, index=False)

    ablation_plot_path = figures_dir / "validation_ablation_lift.png"
    ablation_figure = plot_validation_ablation_comparison(
        ablation_frame=ablation_frame,
        non_ml_within_block_lift=non_ml_within_block_lift,
        lift_goal=float(evaluation_config["proposed_within_block_lift_goal"]),
        output_path=ablation_plot_path,
    )
    plt.close(ablation_figure)

    ig_plot_path = figures_dir / "validation_early_explainability_ig.png"
    ig_figure = plot_early_explainability_comparison(
        seed_aggregated_ig_frame=seed_aggregated_ig_frame,
        economic_columns=set(str(name) for name in feature_config["economic_numeric"]),
        output_path=ig_plot_path,
    )
    plt.close(ig_figure)

    print("=== Validation Feature-Set Ablation Summary (Test Set Untouched) ===")
    print(ablation_frame.to_string(index=False))

    print("\n=== Top-10% Customer Selection Overlap Between Feature Sets A and B (Validation) ===")
    print(overlap_frame.to_string(index=False))

    print("\n=== Early Captum Integrated Gradients Diagnostics (Validation, Feature Set B) ===")
    print(
        f"1-Hidden MLP (seed 42) convergence delta: "
        f"mean={single_seed_ig_summaries[0].mean_convergence_delta:.6f}, "
        f"max={single_seed_ig_summaries[0].max_convergence_delta:.6f} "
        f"(n={single_seed_ig_summaries[0].sample_count})"
    )
    print(
        f"2-Hidden MLP (seed 42) convergence delta: "
        f"mean={two_layer_ig_summary.mean_convergence_delta:.6f}, "
        f"max={two_layer_ig_summary.max_convergence_delta:.6f}"
    )
    print(
        f"Spearman rank stability across seeds (1-Hidden MLP): "
        f"mean={float(np.mean(seed_pair_correlations)):.4f}, "
        f"pairs={[round(value, 4) for value in seed_pair_correlations]}"
    )
    print(f"Spearman rank agreement (1-Hidden MLP vs. 2-Hidden MLP, seed 42): {arch_rank_correlation:.4f}")
    print(f"Spearman rank agreement (1-Hidden MLP vs. Logistic surrogate, seed 42): {surrogate_rank_correlation:.4f}")

    print("\n=== Top 10 Validation Feature Groups by Integrated Gradients (1-Hidden MLP, 3 Seeds) ===")
    print(seed_aggregated_ig_frame.head(10).to_string(index=False))

    print("\n=== Saved Validation Ablation and Explainability Artifacts ===")
    print(f"  Ablation table: {ablation_csv_path}")
    print(f"  Selection overlap table: {overlap_csv_path}")
    print(f"  Early IG table: {early_ig_csv_path}")
    print(f"  Ablation figure: {ablation_plot_path}")
    print(f"  Early IG figure: {ig_plot_path}")


if __name__ == "__main__":
    run_ablation_and_early_explainability()
