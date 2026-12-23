"""Train, tune, compare, and persist candidate bank marketing classifiers on validation data."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader

from bank_marketing_drift.data_pipeline import (
    load_experiment_config,
    resolve_project_path,
    split_chronologically,
)
from bank_marketing_drift.metrics import (
    TopBudgetMetrics,
    WithinBlockSummary,
    evaluate_top_budget_ranking,
    evaluate_within_time_blocks,
)
from bank_marketing_drift.models import (
    NeuralArchitectureConfig,
    build_logistic_regression_model,
    build_pytorch_model,
    count_trainable_parameters,
    predict_pytorch_probabilities,
    select_compute_device,
    serialize_architecture_config,
    set_deterministic_seeds,
)
from bank_marketing_drift.preprocessing import (
    PreparedSplitArrays,
    build_dataloaders,
    compute_positive_class_weight,
    prepare_feature_set_splits,
)


@dataclass(frozen=True)
class TrainingHyperparameters:
    """Hyperparameters controlling PyTorch optimization and early stopping."""

    learning_rate: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    early_stopping_patience: int


@dataclass(frozen=True)
class EpochHistoryRecord:
    """Per-epoch training and validation metrics recorded during PyTorch optimization."""

    epoch_number: int
    train_weighted_bce_loss: float
    validation_weighted_bce_loss: float
    validation_whole_lift: float
    validation_within_block_lift: float


@dataclass(frozen=True)
class PyTorchTrainingResult:
    """Trained PyTorch model, epoch history, and validation ranking metrics."""

    model: nn.Module
    architecture_config: NeuralArchitectureConfig
    hyperparameters: TrainingHyperparameters
    random_seed: int
    positive_class_weight: float
    best_epoch_number: int
    best_validation_loss: float
    epoch_history_frame: pd.DataFrame
    validation_probabilities: np.ndarray
    validation_whole_metrics: TopBudgetMetrics
    validation_block_summary: WithinBlockSummary


@dataclass(frozen=True)
class LogisticTrainingResult:
    """Trained LogisticRegression model and validation ranking metrics."""

    model: LogisticRegression
    inverse_regularization_strength: float
    random_seed: int
    validation_probabilities: np.ndarray
    validation_whole_metrics: TopBudgetMetrics
    validation_block_summary: WithinBlockSummary


def compute_loader_weighted_bce_loss(
    model: nn.Module,
    data_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    loss_function: nn.Module,
    compute_device: torch.device,
) -> float:
    """Compute exact sample-averaged weighted binary cross-entropy loss across a DataLoader."""
    model.eval()
    total_weighted_loss = 0.0
    total_example_count = 0
    with torch.no_grad():
        for batch_features, batch_targets in data_loader:
            batch_features = batch_features.to(compute_device)
            batch_targets = batch_targets.to(compute_device)
            batch_logits = model(batch_features).squeeze(1)
            batch_loss = loss_function(batch_logits, batch_targets)
            batch_size = int(batch_targets.shape[0])
            total_weighted_loss += float(batch_loss.item()) * batch_size
            total_example_count += batch_size
    if total_example_count == 0:
        raise ValueError("DataLoader contains zero examples.")
    return total_weighted_loss / float(total_example_count)


def train_pytorch_classifier(
    prepared_splits: PreparedSplitArrays,
    architecture_config: NeuralArchitectureConfig,
    hyperparameters: TrainingHyperparameters,
    random_seed: int,
    top_selection_fraction: float,
    time_block_count: int,
) -> PyTorchTrainingResult:
    """Train a PyTorch binary classifier with weighted BCE loss and validation early stopping."""
    set_deterministic_seeds(random_seed)
    compute_device = select_compute_device()

    dataloaders = build_dataloaders(
        prepared_splits=prepared_splits,
        batch_size=hyperparameters.batch_size,
        random_seed=random_seed,
    )
    model = build_pytorch_model(architecture_config).to(compute_device)

    positive_class_weight = compute_positive_class_weight(prepared_splits.train_targets)
    positive_weight_tensor = torch.tensor([positive_class_weight], dtype=torch.float32, device=compute_device)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hyperparameters.learning_rate,
        weight_decay=hyperparameters.weight_decay,
    )

    best_validation_loss = float("inf")
    best_epoch_number = 1
    epochs_without_improvement = 0
    best_state_dict = copy.deepcopy(model.state_dict())

    epoch_records: list[EpochHistoryRecord] = []
    validation_targets_int = prepared_splits.validation_targets.astype(int)

    for epoch_number in range(1, hyperparameters.max_epochs + 1):
        model.train()
        running_train_loss = 0.0
        train_example_count = 0

        for batch_features, batch_targets in dataloaders["train"]:
            batch_features = batch_features.to(compute_device)
            batch_targets = batch_targets.to(compute_device)

            optimizer.zero_grad()
            batch_logits = model(batch_features).squeeze(1)
            batch_loss = loss_function(batch_logits, batch_targets)
            batch_loss.backward()
            optimizer.step()

            batch_size = int(batch_targets.shape[0])
            running_train_loss += float(batch_loss.item()) * batch_size
            train_example_count += batch_size

        epoch_train_loss = running_train_loss / float(train_example_count)
        epoch_validation_loss = compute_loader_weighted_bce_loss(
            model=model,
            data_loader=dataloaders["validation"],
            loss_function=loss_function,
            compute_device=compute_device,
        )

        epoch_validation_probabilities = predict_pytorch_probabilities(
            model=model,
            feature_matrix=prepared_splits.validation_features,
            device=compute_device,
        )
        epoch_whole_metrics = evaluate_top_budget_ranking(
            binary_targets=validation_targets_int,
            predicted_probabilities=epoch_validation_probabilities,
            top_selection_fraction=top_selection_fraction,
            tie_break_seed=random_seed,
        )
        epoch_block_summary = evaluate_within_time_blocks(
            binary_targets=validation_targets_int,
            predicted_probabilities=epoch_validation_probabilities,
            time_block_count=time_block_count,
            top_selection_fraction=top_selection_fraction,
            tie_break_seed=random_seed,
        )

        epoch_records.append(
            EpochHistoryRecord(
                epoch_number=epoch_number,
                train_weighted_bce_loss=epoch_train_loss,
                validation_weighted_bce_loss=epoch_validation_loss,
                validation_whole_lift=epoch_whole_metrics.lift_at_budget,
                validation_within_block_lift=epoch_block_summary.mean_within_block_lift,
            )
        )

        if epoch_validation_loss < (best_validation_loss - 1e-5):
            best_validation_loss = epoch_validation_loss
            best_epoch_number = epoch_number
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= hyperparameters.early_stopping_patience:
                break

    model.load_state_dict(best_state_dict)
    restored_probabilities = predict_pytorch_probabilities(
        model=model,
        feature_matrix=prepared_splits.validation_features,
        device=compute_device,
    )
    restored_whole_metrics = evaluate_top_budget_ranking(
        binary_targets=validation_targets_int,
        predicted_probabilities=restored_probabilities,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=random_seed,
    )
    restored_block_summary = evaluate_within_time_blocks(
        binary_targets=validation_targets_int,
        predicted_probabilities=restored_probabilities,
        time_block_count=time_block_count,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=random_seed,
    )

    history_frame = pd.DataFrame([asdict(record) for record in epoch_records])
    return PyTorchTrainingResult(
        model=model,
        architecture_config=architecture_config,
        hyperparameters=hyperparameters,
        random_seed=random_seed,
        positive_class_weight=positive_class_weight,
        best_epoch_number=best_epoch_number,
        best_validation_loss=best_validation_loss,
        epoch_history_frame=history_frame,
        validation_probabilities=restored_probabilities,
        validation_whole_metrics=restored_whole_metrics,
        validation_block_summary=restored_block_summary,
    )


def train_logistic_regression_classifier(
    prepared_splits: PreparedSplitArrays,
    inverse_regularization_strength: float,
    max_iterations: int,
    random_seed: int,
    top_selection_fraction: float,
    time_block_count: int,
) -> LogisticTrainingResult:
    """Fit a class-balanced LogisticRegression baseline on training data and evaluate on validation."""
    logistic_model = build_logistic_regression_model(
        inverse_regularization_strength=inverse_regularization_strength,
        max_iterations=max_iterations,
        random_seed=random_seed,
    )
    logistic_model.fit(prepared_splits.train_features, prepared_splits.train_targets.astype(int))
    validation_probabilities = logistic_model.predict_proba(prepared_splits.validation_features)[:, 1]
    validation_targets_int = prepared_splits.validation_targets.astype(int)

    whole_metrics = evaluate_top_budget_ranking(
        binary_targets=validation_targets_int,
        predicted_probabilities=validation_probabilities,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=random_seed,
    )
    block_summary = evaluate_within_time_blocks(
        binary_targets=validation_targets_int,
        predicted_probabilities=validation_probabilities,
        time_block_count=time_block_count,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=random_seed,
    )

    return LogisticTrainingResult(
        model=logistic_model,
        inverse_regularization_strength=inverse_regularization_strength,
        random_seed=random_seed,
        validation_probabilities=validation_probabilities,
        validation_whole_metrics=whole_metrics,
        validation_block_summary=block_summary,
    )


def save_pytorch_checkpoint(
    training_result: PyTorchTrainingResult,
    feature_set_name: str,
    feature_names: list[str],
    checkpoint_path: Path,
) -> Path:
    """Persist PyTorch model weights and architecture metadata for standalone inference and ONNX export."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_payload = {
        "state_dict": training_result.model.state_dict(),
        "architecture_config": serialize_architecture_config(training_result.architecture_config),
        "hyperparameters": asdict(training_result.hyperparameters),
        "feature_set_name": feature_set_name,
        "feature_names": list(feature_names),
        "random_seed": training_result.random_seed,
        "best_epoch_number": training_result.best_epoch_number,
        "best_validation_loss": training_result.best_validation_loss,
        "positive_class_weight": training_result.positive_class_weight,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    return checkpoint_path


def plot_training_loss_curves(
    epoch_history_frame: pd.DataFrame,
    best_epoch_number: int,
    lift_goal: float,
    model_title_label: str,
    output_path: Path,
) -> Figure:
    """Plot training vs. validation weighted BCE loss and validation top-10% lift across epochs."""
    epoch_numbers = epoch_history_frame["epoch_number"].to_numpy(dtype=int)
    train_losses = epoch_history_frame["train_weighted_bce_loss"].to_numpy(dtype=float)
    validation_losses = epoch_history_frame["validation_weighted_bce_loss"].to_numpy(dtype=float)
    within_block_lifts = epoch_history_frame["validation_within_block_lift"].to_numpy(dtype=float)
    whole_lifts = epoch_history_frame["validation_whole_lift"].to_numpy(dtype=float)

    figure, (loss_axis, lift_axis) = plt.subplots(1, 2, figsize=(12.4, 4.9), constrained_layout=True)

    loss_axis.plot(
        epoch_numbers,
        train_losses,
        color="#1f5a99",
        marker="o",
        linewidth=2.0,
        markersize=4.5,
        label="Training Weighted BCE Loss",
    )
    loss_axis.plot(
        epoch_numbers,
        validation_losses,
        color="#c85200",
        marker="s",
        linewidth=2.0,
        markersize=4.5,
        label="Validation Weighted BCE Loss",
    )
    loss_axis.axvline(
    best_epoch_number,
    color="#444444",
    linestyle=":",
    linewidth=1.4,
    label=f"Best Epoch ({best_epoch_number})",
    )
    loss_axis.set_title("Weighted Binary Cross-Entropy Loss by Epoch")
    loss_axis.set_xlabel("Training Epoch (Count)")
    loss_axis.set_ylabel("Weighted BCE Loss (Nats)")
    loss_axis.spines["top"].set_visible(False)
    loss_axis.spines["right"].set_visible(False)
    loss_axis.legend(loc="best", frameon=False)

    lift_axis.plot(
        epoch_numbers,
        within_block_lifts,
        color="#1f5a99",
        marker="o",
        linewidth=2.0,
        markersize=4.5,
        label="Validation Mean Within-Block Lift",
    )
    lift_axis.plot(
        epoch_numbers,
        whole_lifts,
        color="#2a8a56",
        marker="^",
        linewidth=1.8,
        markersize=4.5,
        linestyle="--",
        label="Validation Whole-Split Lift",
    )
    lift_axis.axhline(lift_goal, color="#c85200", linestyle="--", linewidth=1.3, label=f"Goal Lift ({lift_goal:.2f}x)")
    lift_axis.axvline(best_epoch_number, color="#444444", linestyle=":", linewidth=1.4)
    lift_axis.set_title("Validation Top-10% Ranking Lift by Epoch")
    lift_axis.set_xlabel("Training Epoch (Count)")
    lift_axis.set_ylabel("Lift Over Random Selection (Ratio)")
    lift_axis.spines["top"].set_visible(False)
    lift_axis.spines["right"].set_visible(False)
    lift_axis.legend(loc="best", frameon=False)

    figure.suptitle(f"Learning Curves on Feature Set B: {model_title_label}", fontsize=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure


def _format_tuning_log_entry(
    stage_name: str,
    model_family: str,
    hidden_dimensions_label: str,
    learning_rate: float | None,
    dropout_rate: float | None,
    weight_decay: float | None,
    inverse_regularization_strength: float | None,
    best_epoch_number: int | None,
    best_validation_loss: float | None,
    whole_metrics: TopBudgetMetrics,
    block_summary: WithinBlockSummary,
    parameter_count: int,
) -> dict[str, Any]:
    """Create a standardized dictionary row recording a single validation tuning run."""
    return {
        "tuning_stage": stage_name,
        "model_family": model_family,
        "hidden_dimensions": hidden_dimensions_label,
        "learning_rate": learning_rate,
        "dropout_rate": dropout_rate,
        "weight_decay": weight_decay,
        "logistic_inverse_regularization": inverse_regularization_strength,
        "trainable_parameters": parameter_count,
        "best_epoch": best_epoch_number,
        "validation_weighted_bce_loss": round(best_validation_loss, 4) if best_validation_loss is not None else None,
        "val_whole_precision_percent": round(whole_metrics.precision_at_budget * 100.0, 2),
        "val_whole_lift": round(whole_metrics.lift_at_budget, 4),
        "val_within_block_lift": round(block_summary.mean_within_block_lift, 4),
        "val_min_block_lift": round(block_summary.min_within_block_lift, 4),
        "val_roc_auc": round(whole_metrics.roc_auc, 4),
        "val_pr_auc": round(whole_metrics.pr_auc, 4),
    }


def run_sequential_validation_tuning(
    prepared_splits: PreparedSplitArrays,
    config: dict[str, Any],
    tuning_seed: int,
)   -> tuple[
    pd.DataFrame,
    float,
    NeuralArchitectureConfig,
    TrainingHyperparameters,
    NeuralArchitectureConfig,
    TrainingHyperparameters,
]:
    """Tune logistic C, then tune PyTorch learning rate first and one hyperparameter at a time."""
    training_config = config["training"]
    evaluation_config = config["evaluation"]

    top_fraction = float(evaluation_config["top_selection_fraction"])
    block_count = int(evaluation_config["time_block_count"])
    batch_size = int(training_config["batch_size"])
    max_epochs = int(training_config["max_epochs"])
    patience = int(training_config["early_stopping_patience"])
    logistic_max_iter = int(training_config["logistic_max_iterations"])
    input_dimension = int(prepared_splits.train_features.shape[1])

    tuning_records: list[dict[str, Any]] = []

    best_logistic_strength = float(training_config["logistic_inverse_regularization_grid"][0])
    best_logistic_score = -1.0
    for inverse_regularization_strength in training_config["logistic_inverse_regularization_grid"]:
        strength_value = float(inverse_regularization_strength)
        logistic_result = train_logistic_regression_classifier(
            prepared_splits=prepared_splits,
            inverse_regularization_strength=strength_value,
            max_iterations=logistic_max_iter,
            random_seed=tuning_seed,
            top_selection_fraction=top_fraction,
            time_block_count=block_count,
        )
        tuning_records.append(
            _format_tuning_log_entry(
                stage_name="1_logistic_regularization",
                model_family="logistic_regression",
                hidden_dimensions_label="linear",
                learning_rate=None,
                dropout_rate=None,
                weight_decay=None,
                inverse_regularization_strength=strength_value,
                best_epoch_number=None,
                best_validation_loss=None,
                whole_metrics=logistic_result.validation_whole_metrics,
                block_summary=logistic_result.validation_block_summary,
                parameter_count=input_dimension + 1,
            )
        )
        candidate_lift = logistic_result.validation_block_summary.mean_within_block_lift
        if candidate_lift > best_logistic_score:
            best_logistic_score = candidate_lift
            best_logistic_strength = strength_value

    def evaluate_pytorch_candidate(
        stage_name: str,
        architecture_name: str,
        hidden_dimensions: tuple[int, ...],
        learning_rate: float,
        dropout_rate: float,
        weight_decay: float,
    ) -> PyTorchTrainingResult:
        architecture_config = NeuralArchitectureConfig(
            architecture_name=architecture_name,
            input_dimension=input_dimension,
            hidden_dimensions=hidden_dimensions,
            dropout_rate=dropout_rate,
        )
        hyperparameters = TrainingHyperparameters(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            batch_size=batch_size,
            max_epochs=max_epochs,
            early_stopping_patience=patience,
        )
        result = train_pytorch_classifier(
            prepared_splits=prepared_splits,
            architecture_config=architecture_config,
            hyperparameters=hyperparameters,
            random_seed=tuning_seed,
            top_selection_fraction=top_fraction,
            time_block_count=block_count,
        )
        tuning_records.append(
            _format_tuning_log_entry(
                stage_name=stage_name,
                model_family=architecture_name,
                hidden_dimensions_label="x".join(str(unit_count) for unit_count in hidden_dimensions),
                learning_rate=learning_rate,
                dropout_rate=dropout_rate,
                weight_decay=weight_decay,
                inverse_regularization_strength=None,
                best_epoch_number=result.best_epoch_number,
                best_validation_loss=result.best_validation_loss,
                whole_metrics=result.validation_whole_metrics,
                block_summary=result.validation_block_summary,
                parameter_count=count_trainable_parameters(result.model),
            )
        )
        return result

    def rank_key(result: PyTorchTrainingResult) -> tuple[float, float]:
        return (
            round(result.validation_block_summary.mean_within_block_lift, 4),
            -result.best_validation_loss,
        )

    baseline_width = int(training_config["single_layer_hidden_units_grid"][1])
    baseline_dropout = 0.2
    baseline_weight_decay = 0.0001

    lr_results = [
        evaluate_pytorch_candidate(
            stage_name="2_mlp1_learning_rate",
            architecture_name="mlp_one_hidden",
            hidden_dimensions=(baseline_width,),
            learning_rate=float(learning_rate_value),
            dropout_rate=baseline_dropout,
            weight_decay=baseline_weight_decay,
        )
        for learning_rate_value in training_config["learning_rate_grid"]
    ]
    best_lr_result = max(lr_results, key=rank_key)
    selected_learning_rate = best_lr_result.hyperparameters.learning_rate

    width_results = [
        evaluate_pytorch_candidate(
            stage_name="3_mlp1_hidden_width",
            architecture_name="mlp_one_hidden",
            hidden_dimensions=(int(width_value),),
            learning_rate=selected_learning_rate,
            dropout_rate=baseline_dropout,
            weight_decay=baseline_weight_decay,
        )
        for width_value in training_config["single_layer_hidden_units_grid"]
    ]
    best_width_result = max(width_results, key=rank_key)
    selected_single_width = best_width_result.architecture_config.hidden_dimensions[0]

    dropout_results = [
        evaluate_pytorch_candidate(
            stage_name="4_mlp1_dropout",
            architecture_name="mlp_one_hidden",
            hidden_dimensions=(selected_single_width,),
            learning_rate=selected_learning_rate,
            dropout_rate=float(dropout_value),
            weight_decay=baseline_weight_decay,
        )
        for dropout_value in training_config["dropout_rate_grid"]
    ]
    best_dropout_result = max(dropout_results, key=rank_key)
    selected_dropout = best_dropout_result.architecture_config.dropout_rate

    weight_decay_results = [
        evaluate_pytorch_candidate(
            stage_name="5_mlp1_weight_decay",
            architecture_name="mlp_one_hidden",
            hidden_dimensions=(selected_single_width,),
            learning_rate=selected_learning_rate,
            dropout_rate=selected_dropout,
            weight_decay=float(weight_decay_value),
        )
        for weight_decay_value in training_config["weight_decay_grid"]
    ]
    best_single_layer_result = max(weight_decay_results, key=rank_key)
    selected_weight_decay = best_single_layer_result.hyperparameters.weight_decay

    two_layer_results = [
        evaluate_pytorch_candidate(
            stage_name="6_mlp2_capacity",
            architecture_name="mlp_two_hidden",
            hidden_dimensions=tuple(int(unit_count) for unit_count in unit_pair),
            learning_rate=selected_learning_rate,
            dropout_rate=selected_dropout,
            weight_decay=selected_weight_decay,
        )
        for unit_pair in training_config["two_layer_hidden_units_grid"]
    ]
    best_two_layer_result = max(two_layer_results, key=rank_key)

    tuning_log_frame = pd.DataFrame(tuning_records)
    return (
        tuning_log_frame,
        best_logistic_strength,
        best_single_layer_result.architecture_config,
        best_single_layer_result.hyperparameters,
        best_two_layer_result.architecture_config,
        best_two_layer_result.hyperparameters,
    )


def evaluate_candidates_across_seeds(
    prepared_splits: PreparedSplitArrays,
    best_logistic_strength: float,
    best_single_layer_arch: NeuralArchitectureConfig,
    best_single_layer_hparams: TrainingHyperparameters,
    best_two_layer_arch: NeuralArchitectureConfig,
    best_two_layer_hparams: TrainingHyperparameters,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, LogisticTrainingResult, PyTorchTrainingResult, PyTorchTrainingResult]:
    """Repeat validation training across all configured random seeds to quantify model uncertainty."""
    seeds = [int(seed_value) for seed_value in config["splits"]["random_seeds"]]
    top_fraction = float(config["evaluation"]["top_selection_fraction"])
    block_count = int(config["evaluation"]["time_block_count"])
    logistic_max_iter = int(config["training"]["logistic_max_iterations"])

    logistic_runs: list[LogisticTrainingResult] = []
    single_layer_runs: list[PyTorchTrainingResult] = []
    two_layer_runs: list[PyTorchTrainingResult] = []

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
        single_layer_runs.append(
            train_pytorch_classifier(
                prepared_splits=prepared_splits,
                architecture_config=best_single_layer_arch,
                hyperparameters=best_single_layer_hparams,
                random_seed=seed_value,
                top_selection_fraction=top_fraction,
                time_block_count=block_count,
            )
        )
        two_layer_runs.append(
            train_pytorch_classifier(
                prepared_splits=prepared_splits,
                architecture_config=best_two_layer_arch,
                hyperparameters=best_two_layer_hparams,
                random_seed=seed_value,
                top_selection_fraction=top_fraction,
                time_block_count=block_count,
            )
        )

    def summarize_runs(
        candidate_label: str,
        runs: list[LogisticTrainingResult] | list[PyTorchTrainingResult],
    ) -> dict[str, Any]:
        whole_precisions = [run.validation_whole_metrics.precision_at_budget * 100.0 for run in runs]
        whole_lifts = [run.validation_whole_metrics.lift_at_budget for run in runs]
        within_block_lifts = [run.validation_block_summary.mean_within_block_lift for run in runs]
        roc_aucs = [run.validation_whole_metrics.roc_auc for run in runs]
        pr_aucs = [run.validation_whole_metrics.pr_auc for run in runs]
        return {
            "candidate_model": candidate_label,
            "seed_count": len(runs),
            "val_whole_precision_mean_percent": round(float(np.mean(whole_precisions)), 2),
            "val_whole_lift_mean": round(float(np.mean(whole_lifts)), 3),
            "val_whole_lift_std": round(float(np.std(whole_lifts, ddof=1)), 3) if len(runs) > 1 else 0.0,
            "val_within_block_lift_mean": round(float(np.mean(within_block_lifts)), 3),
            "val_within_block_lift_std": (
                round(float(np.std(within_block_lifts, ddof=1)), 3) if len(runs) > 1 else 0.0
            ),
            "val_roc_auc_mean": round(float(np.mean(roc_aucs)), 4),
            "val_pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
        }

    comparison_frame = pd.DataFrame(
        [
            summarize_runs(f"Logistic Regression (C={best_logistic_strength})", logistic_runs),
            summarize_runs(f"PyTorch 1-Hidden {best_single_layer_arch.hidden_dimensions}", single_layer_runs),
            summarize_runs(f"PyTorch 2-Hidden {best_two_layer_arch.hidden_dimensions}", two_layer_runs),
        ]
    )
    return comparison_frame, logistic_runs[0], single_layer_runs[0], two_layer_runs[0]


def run_training_pipeline(config_path: Path | None = None) -> None:
    """Run validation-only tuning, multi-seed comparison, curve plotting, and checkpoint saving."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]
    evaluation_config = config["evaluation"]
    artifact_config = config["artifacts"]

    cleaned_frame = pd.read_csv(resolve_project_path(str(dataset_config["cleaned_csv_path"])))
    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )

    preprocessor, prepared_splits = prepare_feature_set_splits(
        train_frame=split_data.train_frame,
        validation_frame=split_data.validation_frame,
        test_frame=split_data.test_frame,
        feature_set_name="B",
        config=config,
    )

    primary_seed = int(split_config["random_seeds"][0])
    (
        tuning_log_frame,
        best_logistic_strength,
        best_single_arch,
        best_single_hparams,
        best_two_arch,
        best_two_hparams,
    ) = run_sequential_validation_tuning(
        prepared_splits=prepared_splits,
        config=config,
        tuning_seed=primary_seed,
    )

    comparison_frame, best_logistic_run, best_single_run, best_two_run = evaluate_candidates_across_seeds(
        prepared_splits=prepared_splits,
        best_logistic_strength=best_logistic_strength,
        best_single_layer_arch=best_single_arch,
        best_single_layer_hparams=best_single_hparams,
        best_two_layer_arch=best_two_arch,
        best_two_layer_hparams=best_two_hparams,
        config=config,
    )

    single_mean_lift = float(comparison_frame.iloc[1]["val_within_block_lift_mean"])
    two_mean_lift = float(comparison_frame.iloc[2]["val_within_block_lift_mean"])
    if two_mean_lift > (single_mean_lift + 0.01):
        selected_pytorch_run = best_two_run
        selected_label = f"2-Hidden MLP {best_two_arch.hidden_dimensions}"
    else:
        selected_pytorch_run = best_single_run
        selected_label = f"1-Hidden MLP {best_single_arch.hidden_dimensions}"

    reports_dir = resolve_project_path(str(artifact_config["reports_dir"]))
    models_dir = resolve_project_path(str(artifact_config["models_dir"]))
    preprocessors_dir = resolve_project_path(str(artifact_config["preprocessors_dir"]))
    figures_dir = resolve_project_path(str(artifact_config["figures_dir"]))

    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    tuning_log_path = reports_dir / "validation_tuning_log.csv"
    comparison_path = reports_dir / "validation_candidate_comparison.csv"
    tuning_log_frame.to_csv(tuning_log_path, index=False)
    comparison_frame.to_csv(comparison_path, index=False)

    preprocessor_path = preprocessor.save(preprocessors_dir / "set_b_preprocessor.joblib")
    logistic_model_path = models_dir / "best_set_b_logistic.joblib"
    joblib.dump(best_logistic_run.model, logistic_model_path)

    checkpoint_path = save_pytorch_checkpoint(
        training_result=selected_pytorch_run,
        feature_set_name="B",
        feature_names=prepared_splits.feature_names,
        checkpoint_path=models_dir / "best_set_b_pytorch.pt",
    )

    selected_summary_path = reports_dir / "selected_validation_hyperparameters.json"
    selected_summary_payload = {
        "best_logistic_inverse_regularization": best_logistic_strength,
        "selected_pytorch_architecture": serialize_architecture_config(selected_pytorch_run.architecture_config),
        "selected_pytorch_hyperparameters": asdict(selected_pytorch_run.hyperparameters),
        "single_layer_architecture": serialize_architecture_config(best_single_arch),
        "single_layer_hyperparameters": asdict(best_single_hparams),
        "two_layer_architecture": serialize_architecture_config(best_two_arch),
        "two_layer_hyperparameters": asdict(best_two_hparams),
    }
    selected_summary_path.write_text(json.dumps(selected_summary_payload, indent=2), encoding="utf-8")

    loss_figure_path = figures_dir / "train_validation_loss_curves.png"
    loss_figure = plot_training_loss_curves(
        epoch_history_frame=selected_pytorch_run.epoch_history_frame,
        best_epoch_number=selected_pytorch_run.best_epoch_number,
        lift_goal=float(evaluation_config["proposed_within_block_lift_goal"]),
        model_title_label=selected_label,
        output_path=loss_figure_path,
    )
    plt.close(loss_figure)

    print("=== Sequential Validation Tuning Log (Feature Set B, Test Set Untouched) ===")
    display_columns = [
        "tuning_stage",
        "model_family",
        "hidden_dimensions",
        "learning_rate",
        "dropout_rate",
        "weight_decay",
        "logistic_inverse_regularization",
        "best_epoch",
        "validation_weighted_bce_loss",
        "val_whole_lift",
        "val_within_block_lift",
    ]
    print(tuning_log_frame[display_columns].to_string(index=False))

    print("\n=== Multi-Seed Validation Candidate Comparison (Feature Set B) ===")
    print(comparison_frame.to_string(index=False))

    print(f"\nSelected PyTorch candidate (Occam's razor tie tolerance 0.01): {selected_label}")
    print(
        f"Best epoch (seed {primary_seed}): {selected_pytorch_run.best_epoch_number} | "
        f"Best val weighted BCE loss: {selected_pytorch_run.best_validation_loss:.4f}"
    )
    print("\n=== Selected PyTorch Within-Block Validation Breakdown (Seed 42) ===")
    print(selected_pytorch_run.validation_block_summary.block_metrics_frame.to_string(index=False))

    print("\n=== Saved Artifacts ===")
    print(f"  Tuning log: {tuning_log_path}")
    print(f"  Multi-seed comparison: {comparison_path}")
    print(f"  Selected hyperparameters JSON: {selected_summary_path}")
    print(f"  Preprocessor: {preprocessor_path}")
    print(f"  Logistic model: {logistic_model_path}")
    print(f"  PyTorch checkpoint: {checkpoint_path}")
    print(f"  Loss curves figure: {loss_figure_path}")


if __name__ == "__main__":
    run_training_pipeline()
