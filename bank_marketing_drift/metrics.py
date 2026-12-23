"""Domain ranking metrics, output probability guardrails, overlap analysis, and non-ML baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bank_marketing_drift.data_pipeline import (
    load_experiment_config,
    resolve_project_path,
    split_chronologically,
)


@dataclass(frozen=True)
class TopBudgetMetrics:
    """Operational and classification metrics for a top-k call-budget selection."""

    total_customer_count: int
    selected_call_count: int
    total_subscriber_count: int
    base_subscription_rate: float
    precision_at_budget: float
    recall_at_budget: float
    lift_at_budget: float
    subscribers_captured: int
    false_positives_at_budget: int
    missed_subscribers_at_budget: int
    true_negatives_at_budget: int
    subscribers_per_1000_calls: float
    roc_auc: float
    pr_auc: float


@dataclass(frozen=True)
class WithinBlockSummary:
    """Per-block metrics table and aggregate within-block summary across consecutive time blocks."""

    block_metrics_frame: pd.DataFrame
    mean_within_block_lift: float
    std_within_block_lift: float
    min_within_block_lift: float
    mean_within_block_precision: float
    total_subscribers_captured_in_blocks: int


@dataclass(frozen=True)
class SelectionOverlapReport:
    """Comparison of how differently two models select customers under the same call budget."""

    selected_count_per_model: int
    shared_customer_count: int
    overlap_fraction: float
    different_customer_fraction: float
    jaccard_similarity: float


def validate_probability_outputs(predicted_probabilities: np.ndarray) -> np.ndarray:
    """Enforce output guardrails: 1D shape, finite values, and probabilities within [0.0, 1.0]."""
    probability_array = np.asarray(predicted_probabilities, dtype=float)
    if probability_array.ndim != 1:
        raise ValueError(f"Expected 1D probability vector, found shape {probability_array.shape}.")
    if probability_array.size == 0:
        raise ValueError("Predicted probability vector is empty.")
    if not bool(np.all(np.isfinite(probability_array))):
        raise ValueError("Predicted probabilities contain NaN or infinite values.")
    if bool(np.any((probability_array < 0.0) | (probability_array > 1.0))):
        min_probability = float(np.min(probability_array))
        max_probability = float(np.max(probability_array))
        raise ValueError(
            f"Predicted probabilities outside [0.0, 1.0]: min={min_probability:.6f}, max={max_probability:.6f}."
        )
    return probability_array


def select_top_fraction_mask(
    predicted_scores: np.ndarray,
    top_selection_fraction: float,
    tie_break_seed: int | None = 42,
) -> np.ndarray:
    """Select the highest-scoring fraction of rows with deterministic random tie-breaking."""
    score_array = np.asarray(predicted_scores, dtype=float)
    if score_array.ndim != 1 or score_array.size == 0:
        raise ValueError("predicted_scores must be a non-empty 1D array.")
    if top_selection_fraction <= 0.0 or top_selection_fraction > 1.0:
        raise ValueError("top_selection_fraction must be in (0.0, 1.0].")

    total_count = int(score_array.size)
    selected_count = max(1, int(round(total_count * top_selection_fraction)))

    if tie_break_seed is not None:
        random_generator = np.random.default_rng(tie_break_seed)
        tie_breakers = random_generator.random(total_count)
    else:
        tie_breakers = np.arange(total_count, dtype=float)

    ranked_indices = np.lexsort((tie_breakers, -score_array))
    selected_mask = np.zeros(total_count, dtype=bool)
    selected_mask[ranked_indices[:selected_count]] = True
    return selected_mask


def evaluate_top_budget_ranking(
    binary_targets: np.ndarray,
    predicted_probabilities: np.ndarray,
    top_selection_fraction: float = 0.10,
    tie_break_seed: int | None = 42,
) -> TopBudgetMetrics:
    """Compute top-fraction precision, capture, lift, confusion counts, ROC-AUC, and PR-AUC."""
    validated_probabilities = validate_probability_outputs(predicted_probabilities)
    target_array = np.asarray(binary_targets, dtype=int)
    if target_array.shape != validated_probabilities.shape:
        raise ValueError("binary_targets and predicted_probabilities must have identical shapes.")

    selected_mask = select_top_fraction_mask(
        predicted_scores=validated_probabilities,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=tie_break_seed,
    )

    total_customer_count = int(target_array.size)
    selected_call_count = int(np.sum(selected_mask))
    total_subscriber_count = int(np.sum(target_array == 1))
    base_subscription_rate = float(total_subscriber_count / total_customer_count)

    subscribers_captured = int(np.sum((target_array == 1) & selected_mask))
    false_positives = int(np.sum((target_array == 0) & selected_mask))
    missed_subscribers = int(np.sum((target_array == 1) & (~selected_mask)))
    true_negatives = int(np.sum((target_array == 0) & (~selected_mask)))

    precision_at_budget = float(subscribers_captured / selected_call_count)
    recall_at_budget = (
        float(subscribers_captured / total_subscriber_count) if total_subscriber_count > 0 else 0.0
    )
    lift_at_budget = (
        float(precision_at_budget / base_subscription_rate) if base_subscription_rate > 0.0 else 0.0
    )
    subscribers_per_1000_calls = precision_at_budget * 1000.0

    has_both_classes = total_subscriber_count > 0 and total_subscriber_count < total_customer_count
    roc_auc_value = float(roc_auc_score(target_array, validated_probabilities)) if has_both_classes else float("nan")
    pr_auc_value = (
        float(average_precision_score(target_array, validated_probabilities)) if has_both_classes else float("nan")
    )

    return TopBudgetMetrics(
        total_customer_count=total_customer_count,
        selected_call_count=selected_call_count,
        total_subscriber_count=total_subscriber_count,
        base_subscription_rate=base_subscription_rate,
        precision_at_budget=precision_at_budget,
        recall_at_budget=recall_at_budget,
        lift_at_budget=lift_at_budget,
        subscribers_captured=subscribers_captured,
        false_positives_at_budget=false_positives,
        missed_subscribers_at_budget=missed_subscribers,
        true_negatives_at_budget=true_negatives,
        subscribers_per_1000_calls=subscribers_per_1000_calls,
        roc_auc=roc_auc_value,
        pr_auc=pr_auc_value,
    )


def evaluate_within_time_blocks(
    binary_targets: np.ndarray,
    predicted_probabilities: np.ndarray,
    time_block_count: int = 4,
    top_selection_fraction: float = 0.10,
    tie_break_seed: int | None = 42,
) -> WithinBlockSummary:
    """Evaluate top-fraction precision, capture, and lift inside consecutive chronological blocks."""
    validated_probabilities = validate_probability_outputs(predicted_probabilities)
    target_array = np.asarray(binary_targets, dtype=int)
    if time_block_count < 1:
        raise ValueError("time_block_count must be at least 1.")

    row_indices = np.arange(target_array.size)
    block_index_arrays = np.array_split(row_indices, time_block_count)

    block_records: list[dict[str, float | int]] = []
    for block_position, block_indices in enumerate(block_index_arrays, start=1):
        block_seed = None if tie_break_seed is None else tie_break_seed + block_position
        block_metrics = evaluate_top_budget_ranking(
            binary_targets=target_array[block_indices],
            predicted_probabilities=validated_probabilities[block_indices],
            top_selection_fraction=top_selection_fraction,
            tie_break_seed=block_seed,
        )
        block_records.append(
            {
                "time_block": block_position,
                "block_row_count": block_metrics.total_customer_count,
                "selected_calls": block_metrics.selected_call_count,
                "base_rate_percent": round(block_metrics.base_subscription_rate * 100.0, 2),
                "top_precision_percent": round(block_metrics.precision_at_budget * 100.0, 2),
                "subscribers_captured": block_metrics.subscribers_captured,
                "lift": round(block_metrics.lift_at_budget, 4),
            }
        )

    block_frame = pd.DataFrame(block_records)
    block_lifts = block_frame["lift"].to_numpy(dtype=float)
    block_precisions = block_frame["top_precision_percent"].to_numpy(dtype=float) / 100.0

    return WithinBlockSummary(
        block_metrics_frame=block_frame,
        mean_within_block_lift=float(np.mean(block_lifts)),
        std_within_block_lift=float(np.std(block_lifts, ddof=1)) if len(block_lifts) > 1 else 0.0,
        min_within_block_lift=float(np.min(block_lifts)),
        mean_within_block_precision=float(np.mean(block_precisions)),
        total_subscribers_captured_in_blocks=int(block_frame["subscribers_captured"].sum()),
    )


def compute_selection_overlap(
    first_model_scores: np.ndarray,
    second_model_scores: np.ndarray,
    top_selection_fraction: float = 0.10,
    tie_break_seed: int | None = 42,
) -> SelectionOverlapReport:
    """Measure how much two models select the same versus different customers in the top budget."""
    first_mask = select_top_fraction_mask(first_model_scores, top_selection_fraction, tie_break_seed=tie_break_seed)
    second_mask = select_top_fraction_mask(second_model_scores, top_selection_fraction, tie_break_seed=tie_break_seed)

    selected_count = int(np.sum(first_mask))
    shared_count = int(np.sum(first_mask & second_mask))
    union_count = int(np.sum(first_mask | second_mask))

    overlap_fraction = float(shared_count / selected_count)
    different_fraction = 1.0 - overlap_fraction
    jaccard_similarity = float(shared_count / union_count) if union_count > 0 else 0.0

    return SelectionOverlapReport(
        selected_count_per_model=selected_count,
        shared_customer_count=shared_count,
        overlap_fraction=overlap_fraction,
        different_customer_fraction=different_fraction,
        jaccard_similarity=jaccard_similarity,
    )


def score_random_baseline(row_count: int, random_seed: int) -> np.ndarray:
    """Generate uniform random scores in [0.0, 1.0] for the random-calling baseline."""
    random_generator = np.random.default_rng(random_seed)
    return random_generator.uniform(0.0, 1.0, size=row_count)


def score_previous_success_rule(
    input_frame: pd.DataFrame,
    not_contacted_days_code: int = 999,
) -> np.ndarray:
    """Assign tiered non-ML priority scores favoring prior campaign successes and recent contacts."""
    row_count = len(input_frame)
    priority_scores = np.full(row_count, 0.10, dtype=float)

    previous_contacts = input_frame["previous"].to_numpy(dtype=float)
    pdays_values = input_frame["pdays"].to_numpy(dtype=float)
    poutcome_values = input_frame["poutcome"].astype(str).to_numpy()

    prior_contact_mask = previous_contacts > 0.0
    valid_recency_mask = pdays_values != float(not_contacted_days_code)
    prior_success_mask = poutcome_values == "success"

    priority_scores = np.where(prior_contact_mask, 0.40, priority_scores)
    priority_scores = np.where(valid_recency_mask, 0.70, priority_scores)
    priority_scores = np.where(prior_success_mask, 0.95, priority_scores)
    return priority_scores


def summarize_seeded_baseline(
    binary_targets: np.ndarray,
    baseline_name: str,
    scores_by_seed: dict[int, np.ndarray],
    top_selection_fraction: float,
    time_block_count: int,
) -> dict[str, float | str]:
    """Average whole-split and within-block metrics across random seeds to quantify uncertainty."""
    whole_precisions: list[float] = []
    whole_lifts: list[float] = []
    whole_captures: list[int] = []
    within_block_lifts: list[float] = []

    for seed_value, score_vector in scores_by_seed.items():
        whole_metrics = evaluate_top_budget_ranking(
            binary_targets=binary_targets,
            predicted_probabilities=score_vector,
            top_selection_fraction=top_selection_fraction,
            tie_break_seed=seed_value,
        )
        block_summary = evaluate_within_time_blocks(
            binary_targets=binary_targets,
            predicted_probabilities=score_vector,
            time_block_count=time_block_count,
            top_selection_fraction=top_selection_fraction,
            tie_break_seed=seed_value,
        )
        whole_precisions.append(whole_metrics.precision_at_budget)
        whole_lifts.append(whole_metrics.lift_at_budget)
        whole_captures.append(whole_metrics.subscribers_captured)
        within_block_lifts.append(block_summary.mean_within_block_lift)

    return {
        "baseline": baseline_name,
        "whole_precision_mean_percent": round(float(np.mean(whole_precisions) * 100.0), 2),
        "whole_lift_mean": round(float(np.mean(whole_lifts)), 3),
        "whole_lift_std": round(float(np.std(whole_lifts, ddof=1)), 3) if len(whole_lifts) > 1 else 0.0,
        "whole_subscribers_captured_mean": round(float(np.mean(whole_captures)), 1),
        "within_block_lift_mean": round(float(np.mean(within_block_lifts)), 3),
        "within_block_lift_std": (
            round(float(np.std(within_block_lifts, ddof=1)), 3) if len(within_block_lifts) > 1 else 0.0
        ),
    }


def run_baseline_verification(config_path: Path | None = None) -> None:
    """Verify output guardrails and evaluate non-ML baselines on the validation split only."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]
    eval_config = config["evaluation"]

    cleaned_frame = pd.read_csv(resolve_project_path(str(dataset_config["cleaned_csv_path"])))
    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )

    target_column = str(dataset_config["target_indicator_column"])
    validation_frame = split_data.validation_frame
    validation_targets = validation_frame[target_column].to_numpy(dtype=int)

    top_fraction = float(eval_config["top_selection_fraction"])
    block_count = int(eval_config["time_block_count"])
    seeds = [int(seed_value) for seed_value in split_config["random_seeds"]]
    not_contacted_code = int(dataset_config["not_contacted_days_code"])

    print("=== Output Probability Guardrail Check ===")
    try:
        validate_probability_outputs(np.array([0.2, 1.15, 0.4]))
    except ValueError as probability_error:
        print(f"Blocked invalid probability vector: {probability_error}")
    else:
        raise RuntimeError("Expected out-of-range probabilities to raise ValueError.")

    random_scores_by_seed = {
        seed_value: score_random_baseline(len(validation_frame), seed_value) for seed_value in seeds
    }
    rule_score_vector = score_previous_success_rule(validation_frame, not_contacted_days_code=not_contacted_code)
    rule_scores_by_seed = {seed_value: rule_score_vector for seed_value in seeds}

    summary_rows = [
        summarize_seeded_baseline(
            binary_targets=validation_targets,
            baseline_name="Random Selection",
            scores_by_seed=random_scores_by_seed,
            top_selection_fraction=top_fraction,
            time_block_count=block_count,
        ),
        summarize_seeded_baseline(
            binary_targets=validation_targets,
            baseline_name="Non-ML Previous-Success Rule",
            scores_by_seed=rule_scores_by_seed,
            top_selection_fraction=top_fraction,
            time_block_count=block_count,
        ),
    ]
    print("\n=== Validation-Split Non-ML Baselines (Test Set Untouched) ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    rule_blocks = evaluate_within_time_blocks(
        binary_targets=validation_targets,
        predicted_probabilities=rule_score_vector,
        time_block_count=block_count,
        top_selection_fraction=top_fraction,
        tie_break_seed=seeds[0],
    )
    print("\n=== Non-ML Rule Within-Block Validation Breakdown (Seed 42) ===")
    print(rule_blocks.block_metrics_frame.to_string(index=False))
    print(
        f"Mean within-block lift: {rule_blocks.mean_within_block_lift:.3f} "
        f"(std: {rule_blocks.std_within_block_lift:.3f}, goal: >= {eval_config['proposed_within_block_lift_goal']})"
    )


if __name__ == "__main__":
    run_baseline_verification()
