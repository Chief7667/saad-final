"""Standalone model loading, ONNX serialization, guarded inference, and PyTorch/ONNX conformance checks."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from torch import nn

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
    validate_probability_outputs,
)
from bank_marketing_drift.models import (
    NeuralArchitectureConfig,
    build_pytorch_model,
    deserialize_architecture_config,
    predict_pytorch_probabilities,
    select_compute_device,
)
from bank_marketing_drift.preprocessing import (
    InputGuardrailReport,
    PreCallPreprocessor,
)


@dataclass(frozen=True)
class LoadedPyTorchArtifact:
    """Reconstructed PyTorch classifier and metadata loaded from a saved checkpoint."""

    model: nn.Module
    architecture_config: NeuralArchitectureConfig
    feature_set_name: str
    feature_names: list[str]
    random_seed: int
    best_epoch_number: int


@dataclass(frozen=True)
class InferencePredictionBundle:
    """Validated predicted probabilities paired with input guardrail diagnostics."""

    predicted_probabilities: np.ndarray
    guardrail_report: InputGuardrailReport


@dataclass(frozen=True)
class OnnxConformanceReport:
    """Numerical agreement summary comparing PyTorch and ONNX Runtime probability outputs."""

    sample_count: int
    tolerance: float
    max_absolute_difference: float
    mean_absolute_difference: float
    single_row_max_difference: float
    passed_conformance: bool


def compute_sigmoid_probabilities(raw_logits: np.ndarray) -> np.ndarray:
    """Convert raw binary logits to probabilities using clipped exponentials to prevent overflow."""
    logits_array = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
    clipped_logits = np.clip(logits_array, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped_logits))


def load_pytorch_checkpoint(checkpoint_path: Path) -> LoadedPyTorchArtifact:
    """Load a saved PyTorch checkpoint into an eval-mode model without importing training code."""
    compute_device = select_compute_device()
    load_kwargs: dict[str, Any] = {"map_location": compute_device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = True

    checkpoint_payload = torch.load(checkpoint_path, **load_kwargs)
    if not isinstance(checkpoint_payload, dict):
        raise ValueError(
    f"Expected checkpoint mapping at {checkpoint_path}, "
    f"found {type(checkpoint_payload).__name__}."
    )

    architecture_config = deserialize_architecture_config(checkpoint_payload["architecture_config"])
    model = build_pytorch_model(architecture_config).to(compute_device)
    model.load_state_dict(checkpoint_payload["state_dict"])
    model.eval()

    return LoadedPyTorchArtifact(
        model=model,
        architecture_config=architecture_config,
        feature_set_name=str(checkpoint_payload["feature_set_name"]),
        feature_names=[str(name) for name in checkpoint_payload["feature_names"]],
        random_seed=int(checkpoint_payload["random_seed"]),
        best_epoch_number=int(checkpoint_payload["best_epoch_number"]),
    )


def export_pytorch_model_to_onnx(
    model: nn.Module,
    input_dimension: int,
    onnx_output_path: Path,
    opset_version: int = 17,
) -> Path:
    """Serialize an eval-mode PyTorch classifier to ONNX with dynamic batch size and validate the graph."""
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)
    compute_device = select_compute_device()
    model.eval()
    sample_input_tensor = torch.zeros((1, input_dimension), dtype=torch.float32, device=compute_device)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["features"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "features": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        (sample_input_tensor,),
        str(onnx_output_path),
        **export_kwargs,
    )

    exported_onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(exported_onnx_model)
    return onnx_output_path


class OnnxInferenceEngine:
    """Standalone ONNX Runtime inference engine paired with a fitted PreCallPreprocessor."""

    def __init__(self, preprocessor: PreCallPreprocessor, onnx_model_path: Path) -> None:
        """Load the ONNX Runtime CPU session and bind it to the fitted preprocessor."""
        if not preprocessor.is_fitted:
            raise ValueError("PreCallPreprocessor must be fitted before creating OnnxInferenceEngine.")
        self.preprocessor = preprocessor
        self.onnx_model_path = onnx_model_path
        self.session = ort.InferenceSession(
            str(onnx_model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_tensor_name = str(self.session.get_inputs()[0].name)
        self.output_tensor_name = str(self.session.get_outputs()[0].name)

    def predict_from_matrix(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Run ONNX Runtime on a preprocessed float32 matrix and enforce output probability guardrails."""
        float32_features = np.ascontiguousarray(feature_matrix, dtype=np.float32)
        if float32_features.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, found shape {float32_features.shape}.")

        raw_outputs = self.session.run(
            [self.output_tensor_name],
            {self.input_tensor_name: float32_features},
        )
        raw_logits = np.asarray(raw_outputs[0], dtype=np.float64)
        probabilities = compute_sigmoid_probabilities(raw_logits)
        return validate_probability_outputs(probabilities)

    def predict_from_dataframe(
        self,
        raw_frame: pd.DataFrame,
        allow_missing_imputation: bool = False,
        raise_on_configured_bounds: bool = True,
    ) -> InferencePredictionBundle:
        """Apply input guardrails, preprocess raw records, and score probabilities via ONNX Runtime."""
        feature_matrix, guardrail_report = self.preprocessor.transform(
            input_frame=raw_frame,
            allow_missing_imputation=allow_missing_imputation,
            raise_on_configured_bounds=raise_on_configured_bounds,
        )
        predicted_probabilities = self.predict_from_matrix(feature_matrix)
        return InferencePredictionBundle(
            predicted_probabilities=predicted_probabilities,
            guardrail_report=guardrail_report,
        )


def verify_onnx_conformance(
    pytorch_model: nn.Module,
    onnx_engine: OnnxInferenceEngine,
    feature_matrix: np.ndarray,
    tolerance: float = 1e-4,
) -> OnnxConformanceReport:
    """Verify ONNX Runtime and PyTorch probabilities agree within tolerance on full and single-row batches."""
    pytorch_probabilities = validate_probability_outputs(
        predict_pytorch_probabilities(pytorch_model, feature_matrix)
    )
    onnx_probabilities = onnx_engine.predict_from_matrix(feature_matrix)
    absolute_differences = np.abs(pytorch_probabilities - onnx_probabilities)

    single_row_matrix = feature_matrix[:1]
    single_row_pytorch = predict_pytorch_probabilities(pytorch_model, single_row_matrix)
    single_row_onnx = onnx_engine.predict_from_matrix(single_row_matrix)
    single_row_max_diff = float(np.max(np.abs(single_row_pytorch - single_row_onnx)))

    max_absolute_difference = float(np.max(absolute_differences))
    mean_absolute_difference = float(np.mean(absolute_differences))
    passed_conformance = (max_absolute_difference <= tolerance) and (single_row_max_diff <= tolerance)

    return OnnxConformanceReport(
        sample_count=int(feature_matrix.shape[0]),
        tolerance=tolerance,
        max_absolute_difference=max_absolute_difference,
        mean_absolute_difference=mean_absolute_difference,
        single_row_max_difference=single_row_max_diff,
        passed_conformance=passed_conformance,
    )


def score_split_with_onnx(
    onnx_engine: OnnxInferenceEngine,
    split_frame: pd.DataFrame,
    target_indicator_column: str,
    top_selection_fraction: float,
    time_block_count: int,
    tie_break_seed: int,
) -> tuple[InferencePredictionBundle, TopBudgetMetrics, WithinBlockSummary]:
    """Score a raw split DataFrame through the ONNX engine and compute ranking metrics."""
    prediction_bundle = onnx_engine.predict_from_dataframe(split_frame)
    binary_targets = split_frame[target_indicator_column].to_numpy(dtype=int)

    whole_metrics = evaluate_top_budget_ranking(
        binary_targets=binary_targets,
        predicted_probabilities=prediction_bundle.predicted_probabilities,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=tie_break_seed,
    )
    block_summary = evaluate_within_time_blocks(
        binary_targets=binary_targets,
        predicted_probabilities=prediction_bundle.predicted_probabilities,
        time_block_count=time_block_count,
        top_selection_fraction=top_selection_fraction,
        tie_break_seed=tie_break_seed,
    )
    return prediction_bundle, whole_metrics, block_summary


def run_onnx_export_and_conformance(config_path: Path | None = None) -> None:
    """Export the saved validation-selected PyTorch model to ONNX and verify inference conformance."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]
    evaluation_config = config["evaluation"]
    training_config = config["training"]
    artifact_config = config["artifacts"]

    models_dir = resolve_project_path(str(artifact_config["models_dir"]))
    preprocessors_dir = resolve_project_path(str(artifact_config["preprocessors_dir"]))

    checkpoint_path = models_dir / "best_set_b_pytorch.pt"
    preprocessor_path = preprocessors_dir / "set_b_preprocessor.joblib"
    onnx_model_path = models_dir / "best_set_b_pytorch.onnx"

    loaded_artifact = load_pytorch_checkpoint(checkpoint_path)
    preprocessor = PreCallPreprocessor.load(preprocessor_path)

    exported_path = export_pytorch_model_to_onnx(
        model=loaded_artifact.model,
        input_dimension=loaded_artifact.architecture_config.input_dimension,
        onnx_output_path=onnx_model_path,
        opset_version=int(training_config["onnx_opset_version"]),
    )

    cleaned_frame = pd.read_csv(resolve_project_path(str(dataset_config["cleaned_csv_path"])))
    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )
    validation_frame = split_data.validation_frame
    validation_matrix, _ = preprocessor.transform(validation_frame)

    onnx_engine = OnnxInferenceEngine(preprocessor=preprocessor, onnx_model_path=exported_path)
    conformance_report = verify_onnx_conformance(
        pytorch_model=loaded_artifact.model,
        onnx_engine=onnx_engine,
        feature_matrix=validation_matrix,
        tolerance=float(training_config["onnx_conformance_tolerance"]),
    )

    if not conformance_report.passed_conformance:
        raise RuntimeError(
            "ONNX conformance check failed: "
            f"max_diff={conformance_report.max_absolute_difference:.8f} > {conformance_report.tolerance}"
        )

    prediction_bundle, whole_metrics, block_summary = score_split_with_onnx(
        onnx_engine=onnx_engine,
        split_frame=validation_frame,
        target_indicator_column=str(dataset_config["target_indicator_column"]),
        top_selection_fraction=float(evaluation_config["top_selection_fraction"]),
        time_block_count=int(evaluation_config["time_block_count"]),
        tie_break_seed=int(split_config["random_seeds"][0]),
    )

    invalid_sample = validation_frame.iloc[[0]].copy()
    invalid_sample["euribor3m"] = 99.0
    try:
        onnx_engine.predict_from_dataframe(invalid_sample)
    except ValueError as guardrail_error:
        guardrail_status = f"Blocked invalid inference input: {guardrail_error}"
    else:
        raise RuntimeError("Expected out-of-bounds inference input to be rejected.")

    print("=== ONNX Export and Graph Verification ===")
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Architecture: {loaded_artifact.architecture_config}")
    print(f"Exported and checked ONNX model: {exported_path}")

    print("\n=== PyTorch vs. ONNX Runtime Conformance Test (Validation Split, Test Set Untouched) ===")
    print(f"Samples evaluated: {conformance_report.sample_count}")
    print(f"Configured tolerance: {conformance_report.tolerance:.6f}")
    print(f"Max absolute probability difference: {conformance_report.max_absolute_difference:.8f}")
    print(f"Mean absolute probability difference: {conformance_report.mean_absolute_difference:.8f}")
    print(f"Single-row dynamic batch max difference: {conformance_report.single_row_max_difference:.8f}")
    print(f"Conformance passed: {conformance_report.passed_conformance}")

    print("\n=== Standalone ONNX Validation Metrics ===")
    print(f"Whole-split top-10% precision: {whole_metrics.precision_at_budget * 100.0:.2f}%")
    print(f"Whole-split top-10% lift: {whole_metrics.lift_at_budget:.4f}")
    print(f"Mean within-block top-10% lift: {block_summary.mean_within_block_lift:.4f}")
    print(f"Subscribers per 1,000 calls: {whole_metrics.subscribers_per_1000_calls:.1f}")
    print(
        f"Drift alerts flagged during inference: "
        f"{len(prediction_bundle.guardrail_report.out_of_training_range_by_column)} numeric columns out of range, "
        f"{len(prediction_bundle.guardrail_report.unseen_categories_by_column)} categorical columns with unseen levels"
    )
    print(f"Guardrail test: {guardrail_status}")


if __name__ == "__main__":
    run_onnx_export_and_conformance()
