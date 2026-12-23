
"""Model architectures, deterministic seeding, and baseline model factories."""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from bank_marketing_drift.data_pipeline import load_experiment_config


@dataclass(frozen=True)
class NeuralArchitectureConfig:
    """Configuration defining a PyTorch feedforward binary classification network."""

    architecture_name: str
    input_dimension: int
    hidden_dimensions: tuple[int, ...]
    dropout_rate: float = 0.2


def set_deterministic_seeds(random_seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random number generators for reproducibility."""
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)


def select_compute_device() -> torch.device:
    """Select CPU execution for deterministic, reproducible small-tabular PyTorch runs."""
    return torch.device("cpu")


class SingleHiddenLayerNetwork(nn.Module):
    """Feedforward neural network with one hidden layer outputting raw binary logits."""

    def __init__(
        self,
        input_dimension: int,
        hidden_dimension: int = 64,
        dropout_rate: float = 0.2,
    ) -> None:
        """Initialize a one-hidden-layer MLP with ReLU activation and dropout."""
        super().__init__()
        if input_dimension < 1 or hidden_dimension < 1:
            raise ValueError(
                "input_dimension and hidden_dimension must be positive integers."
            )
        if dropout_rate < 0.0 or dropout_rate >= 1.0:
            raise ValueError("dropout_rate must lie in [0.0, 1.0).")

        self.input_dimension = input_dimension
        self.hidden_dimension = hidden_dimension
        self.dropout_rate = dropout_rate

        self.network = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dimension, 1),
        )

    def forward(self, feature_tensor: torch.Tensor) -> torch.Tensor:
        """Compute raw binary classification logits with shape (batch_size, 1)."""
        return self.network(feature_tensor)


class TwoHiddenLayerNetwork(nn.Module):
    """Feedforward neural network with two hidden layers outputting raw binary logits."""

    def __init__(
        self,
        input_dimension: int,
        first_hidden_dimension: int = 64,
        second_hidden_dimension: int = 32,
        dropout_rate: float = 0.2,
    ) -> None:
        """Initialize a two-hidden-layer MLP with ReLU activations and dropout."""
        super().__init__()
        if (
            input_dimension < 1
            or first_hidden_dimension < 1
            or second_hidden_dimension < 1
        ):
            raise ValueError("Layer dimensions must be positive integers.")
        if dropout_rate < 0.0 or dropout_rate >= 1.0:
            raise ValueError("dropout_rate must lie in [0.0, 1.0).")

        self.input_dimension = input_dimension
        self.first_hidden_dimension = first_hidden_dimension
        self.second_hidden_dimension = second_hidden_dimension
        self.dropout_rate = dropout_rate

        self.network = nn.Sequential(
            nn.Linear(input_dimension, first_hidden_dimension),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(first_hidden_dimension, second_hidden_dimension),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(second_hidden_dimension, 1),
        )

    def forward(self, feature_tensor: torch.Tensor) -> torch.Tensor:
        """Compute raw binary classification logits with shape (batch_size, 1)."""
        return self.network(feature_tensor)


def build_pytorch_model(architecture_config: NeuralArchitectureConfig) -> nn.Module:
    """Instantiate a supported PyTorch model class from its architecture configuration."""
    if architecture_config.architecture_name == "mlp_one_hidden":
        if len(architecture_config.hidden_dimensions) != 1:
            raise ValueError("mlp_one_hidden requires exactly one hidden layer dimension.")
        return SingleHiddenLayerNetwork(
            input_dimension=architecture_config.input_dimension,
            hidden_dimension=architecture_config.hidden_dimensions[0],
            dropout_rate=architecture_config.dropout_rate,
        )

    if architecture_config.architecture_name == "mlp_two_hidden":
        if len(architecture_config.hidden_dimensions) != 2:
            raise ValueError("mlp_two_hidden requires exactly two hidden layer dimensions.")
        return TwoHiddenLayerNetwork(
            input_dimension=architecture_config.input_dimension,
            first_hidden_dimension=architecture_config.hidden_dimensions[0],
            second_hidden_dimension=architecture_config.hidden_dimensions[1],
            dropout_rate=architecture_config.dropout_rate,
        )

    raise ValueError(
        f"Unsupported architecture_name '{architecture_config.architecture_name}'. "
        "Expected 'mlp_one_hidden' or 'mlp_two_hidden'."
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total count of trainable scalar parameters in a PyTorch model."""
    return sum(
        int(parameter.numel())
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def predict_pytorch_probabilities(
    model: nn.Module,
    feature_matrix: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run eval-mode forward pass and convert logits to a 1D NumPy probability vector."""
    compute_device = select_compute_device() if device is None else device
    model.eval()
    feature_tensor = torch.from_numpy(
        np.ascontiguousarray(feature_matrix, dtype=np.float32)
    ).to(compute_device)
    with torch.no_grad():
        logits_tensor = model(feature_tensor)
        probabilities_tensor = torch.sigmoid(logits_tensor).squeeze(1)
    return probabilities_tensor.cpu().numpy().astype(np.float64)


def build_logistic_regression_model(
    inverse_regularization_strength: float = 1.0,
    max_iterations: int = 1000,
    random_seed: int = 42,
) -> LogisticRegression:
    """Create a class-balanced L2-regularized scikit-learn LogisticRegression baseline."""
    if inverse_regularization_strength <= 0.0:
        raise ValueError("inverse_regularization_strength must be positive.")

    init_parameters = inspect.signature(LogisticRegression.__init__).parameters

    if "alpha" in init_parameters:
        return LogisticRegression(
            alpha=1.0 / inverse_regularization_strength,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=max_iterations,
            random_state=random_seed,
        )

    return LogisticRegression(
        C=inverse_regularization_strength,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=max_iterations,
        random_state=random_seed,
    )


def serialize_architecture_config(
    architecture_config: NeuralArchitectureConfig,
) -> dict[str, Any]:
    """Convert a NeuralArchitectureConfig into a JSON/YAML-safe dictionary."""
    return {
        "architecture_name": architecture_config.architecture_name,
        "input_dimension": architecture_config.input_dimension,
        "hidden_dimensions": list(architecture_config.hidden_dimensions),
        "dropout_rate": architecture_config.dropout_rate,
    }


def deserialize_architecture_config(
    config_mapping: dict[str, Any],
) -> NeuralArchitectureConfig:
    """Reconstruct a NeuralArchitectureConfig from saved checkpoint metadata."""
    return NeuralArchitectureConfig(
        architecture_name=str(config_mapping["architecture_name"]),
        input_dimension=int(config_mapping["input_dimension"]),
        hidden_dimensions=tuple(
            int(unit_count) for unit_count in config_mapping["hidden_dimensions"]
        ),
        dropout_rate=float(config_mapping["dropout_rate"]),
    )


def run_model_architecture_verification() -> None:
    """Verify forward-pass shapes, parameter counts, and reproducibility for all model architectures."""
    config = load_experiment_config()
    training_config = config["training"]
    random_seed = int(config["splits"]["random_seeds"][0])

    sample_batch_size = 16
    sample_input_dimension = 60
    sample_features = np.random.default_rng(random_seed).normal(
        size=(sample_batch_size, sample_input_dimension)
    )

    single_layer_units = int(training_config["single_layer_hidden_units_grid"][1])
    two_layer_units = tuple(
        int(unit_count)
        for unit_count in training_config["two_layer_hidden_units_grid"][0]
    )

    candidate_configs = [
        NeuralArchitectureConfig(
            architecture_name="mlp_one_hidden",
            input_dimension=sample_input_dimension,
            hidden_dimensions=(single_layer_units,),
            dropout_rate=0.2,
        ),
        NeuralArchitectureConfig(
            architecture_name="mlp_two_hidden",
            input_dimension=sample_input_dimension,
            hidden_dimensions=two_layer_units,
            dropout_rate=0.2,
        ),
    ]

    print("=== PyTorch Architecture Smoke Test ===")
    for architecture_config in candidate_configs:
        set_deterministic_seeds(random_seed)
        first_instance = build_pytorch_model(architecture_config)
        first_probabilities = predict_pytorch_probabilities(
            first_instance, sample_features
        )

        set_deterministic_seeds(random_seed)
        second_instance = build_pytorch_model(architecture_config)
        second_probabilities = predict_pytorch_probabilities(
            second_instance, sample_features
        )

        max_reproducibility_diff = float(
            np.max(np.abs(first_probabilities - second_probabilities))
        )
        parameter_count = count_trainable_parameters(first_instance)
        print(
            f"  {architecture_config.architecture_name} "
            f"{architecture_config.hidden_dimensions}: "
            f"params={parameter_count}, output_shape={first_probabilities.shape}, "
            f"prob_range=[{float(np.min(first_probabilities)):.4f}, "
            f"{float(np.max(first_probabilities)):.4f}], "
            f"seed_diff={max_reproducibility_diff:.8f}"
        )

    logistic_model = build_logistic_regression_model(
        inverse_regularization_strength=1.0,
        max_iterations=int(training_config["logistic_max_iterations"]),
        random_seed=random_seed,
    )
    print(
        f"\n=== Logistic Regression Factory Check ===\n"
        f"  Initialized {type(logistic_model).__name__} with "
        f"inverse_regularization=1.0, "
        f"class_weight={logistic_model.class_weight}, "
        f"max_iter={logistic_model.max_iter}"
    )


if __name__ == "__main__":
    run_model_architecture_verification()
