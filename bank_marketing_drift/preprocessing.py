"""Train-only preprocessing, feature-set routing, input guardrails, and PyTorch Dataset utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

from bank_marketing_drift.data_pipeline import (
    add_deterministic_pre_call_features,
    load_experiment_config,
    resolve_project_path,
    split_chronologically,
)

PRIMARY_PRE_CALL_FEATURE_SETS: tuple[str, ...] = ("A", "B", "C")
STRICT_PRE_CALL_FEATURE_SETS: tuple[str, ...] = ("A_strict", "B_strict")
LEAKAGE_DEMO_FEATURE_SET: str = "B_with_duration"

AMBIGUOUS_PRE_CALL_COLUMNS: frozenset[str] = frozenset({"campaign", "contact", "month", "day_of_week"})

CUSTOMER_CONTINUOUS_COLUMNS: tuple[str, ...] = (
    "age",
    "log1p_campaign_contacts",
)

CUSTOMER_UNSCALED_COLUMNS: tuple[str, ...] = (
    "log1p_days_since_previous_contact",
    "log1p_previous_contacts",
    "was_previously_contacted",
    "pdays_not_contacted_code_indicator",
)


@dataclass(frozen=True)
class FeatureSetSpec:
    """Column specification defining raw inputs and transformed feature groups for an experiment."""

    feature_set_name: str
    raw_numeric_columns: tuple[str, ...]
    continuous_numeric_columns: tuple[str, ...]
    unscaled_numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    requires_customer_engineering: bool


@dataclass(frozen=True)
class InputGuardrailReport:
    """Validation and drift diagnostics produced whenever inputs are checked or transformed."""

    row_count: int
    missing_values_imputed_by_column: dict[str, int]
    out_of_configured_bounds_by_column: dict[str, int]
    out_of_training_range_by_column: dict[str, int]
    unseen_categories_by_column: dict[str, list[str]]
    unseen_category_row_counts_by_column: dict[str, int]


@dataclass(frozen=True)
class PreparedSplitArrays:
    """Transformed feature matrices, target arrays, and guardrail reports across chronological splits."""

    feature_set_name: str
    feature_names: list[str]
    train_features: np.ndarray
    train_targets: np.ndarray
    validation_features: np.ndarray
    validation_targets: np.ndarray
    test_features: np.ndarray
    test_targets: np.ndarray
    validation_guardrails: InputGuardrailReport
    test_guardrails: InputGuardrailReport


def build_feature_set_spec(
    feature_set_name: str,
    config: dict[str, Any],
    allow_leakage_features: bool = False,
) -> FeatureSetSpec:
    """Build the column specification for primary, strict pre-call, or opted-in leakage feature sets."""
    if feature_set_name == LEAKAGE_DEMO_FEATURE_SET and not allow_leakage_features:
        raise ValueError(
            f"Feature set '{LEAKAGE_DEMO_FEATURE_SET}' contains post-call duration leakage. "
            "Pass allow_leakage_features=True only for the dedicated leakage demonstration."
        )

    feature_config = config["features"]
    raw_customer_numeric = tuple(str(column_name) for column_name in feature_config["customer_and_campaign_numeric"])
    customer_categorical = tuple(
        str(column_name) for column_name in feature_config["customer_and_campaign_categorical"]
    )
    economic_numeric = tuple(str(column_name) for column_name in feature_config["economic_numeric"])

    strict_raw_customer_numeric = tuple(
        column_name for column_name in raw_customer_numeric if column_name not in AMBIGUOUS_PRE_CALL_COLUMNS
    )
    strict_customer_continuous = tuple(
        column_name for column_name in CUSTOMER_CONTINUOUS_COLUMNS if column_name != "log1p_campaign_contacts"
    )
    strict_customer_categorical = tuple(
        column_name for column_name in customer_categorical if column_name not in AMBIGUOUS_PRE_CALL_COLUMNS
    )

    specifications: dict[str, FeatureSetSpec] = {
        "A": FeatureSetSpec(
            feature_set_name="A",
            raw_numeric_columns=raw_customer_numeric,
            continuous_numeric_columns=CUSTOMER_CONTINUOUS_COLUMNS,
            unscaled_numeric_columns=CUSTOMER_UNSCALED_COLUMNS,
            categorical_columns=customer_categorical,
            requires_customer_engineering=True,
        ),
        "B": FeatureSetSpec(
            feature_set_name="B",
            raw_numeric_columns=raw_customer_numeric + economic_numeric,
            continuous_numeric_columns=CUSTOMER_CONTINUOUS_COLUMNS + economic_numeric,
            unscaled_numeric_columns=CUSTOMER_UNSCALED_COLUMNS,
            categorical_columns=customer_categorical,
            requires_customer_engineering=True,
        ),
        "C": FeatureSetSpec(
            feature_set_name="C",
            raw_numeric_columns=economic_numeric,
            continuous_numeric_columns=economic_numeric,
            unscaled_numeric_columns=(),
            categorical_columns=(),
            requires_customer_engineering=False,
        ),
        "A_strict": FeatureSetSpec(
            feature_set_name="A_strict",
            raw_numeric_columns=strict_raw_customer_numeric,
            continuous_numeric_columns=strict_customer_continuous,
            unscaled_numeric_columns=CUSTOMER_UNSCALED_COLUMNS,
            categorical_columns=strict_customer_categorical,
            requires_customer_engineering=True,
        ),
        "B_strict": FeatureSetSpec(
            feature_set_name="B_strict",
            raw_numeric_columns=strict_raw_customer_numeric + economic_numeric,
            continuous_numeric_columns=strict_customer_continuous + economic_numeric,
            unscaled_numeric_columns=CUSTOMER_UNSCALED_COLUMNS,
            categorical_columns=strict_customer_categorical,
            requires_customer_engineering=True,
        ),
        LEAKAGE_DEMO_FEATURE_SET: FeatureSetSpec(
            feature_set_name=LEAKAGE_DEMO_FEATURE_SET,
            raw_numeric_columns=raw_customer_numeric + economic_numeric + ("duration",),
            continuous_numeric_columns=CUSTOMER_CONTINUOUS_COLUMNS + economic_numeric + ("duration",),
            unscaled_numeric_columns=CUSTOMER_UNSCALED_COLUMNS,
            categorical_columns=customer_categorical,
            requires_customer_engineering=True,
        ),
    }

    if feature_set_name not in specifications:
        supported_names = sorted(specifications.keys())
        raise ValueError(f"Unknown feature_set_name '{feature_set_name}'. Supported: {supported_names}")
    return specifications[feature_set_name]


class PreCallPreprocessor:
    """Train-only feature transformer with deterministic engineering and two-tier input guardrails.

    Hard errors (raise ValueError or TypeError):
      - Missing required columns, non-numeric dtypes, or infinite values.
      - Missing values (NaN) unless allow_missing_imputation=True.
      - Configured physical bound violations unless raise_on_configured_bounds=False.

    Soft drift alerts (recorded in InputGuardrailReport without halting scoring):
      - Numeric values outside the observed training min/max range.
      - Categorical values unseen during training (encoded as all-zero one-hot indicators).
    """

    def __init__(
        self,
        feature_spec: FeatureSetSpec,
        configured_numeric_bounds: dict[str, list[float]],
        not_contacted_days_code: int = 999,
    ) -> None:
        """Initialize an unfitted preprocessor for a specific feature set."""
        self.feature_spec = feature_spec
        self.configured_numeric_bounds = {
            column_name: (float(bounds[0]), float(bounds[1]))
            for column_name, bounds in configured_numeric_bounds.items()
        }
        self.not_contacted_days_code = not_contacted_days_code

        self.numeric_scaler: StandardScaler | None = None
        self.categorical_encoder: OneHotEncoder | None = None
        self.training_raw_numeric_medians: dict[str, float] = {}
        self.training_raw_numeric_ranges: dict[str, tuple[float, float]] = {}
        self.known_categories_by_column: dict[str, set[str]] = {}
        self.output_feature_names: list[str] = []
        self.is_fitted: bool = False

    def fit(self, train_frame: pd.DataFrame) -> PreCallPreprocessor:
        """Fit scalers, encoders, medians, and training guardrail bounds on training data only."""
        self._validate_required_columns_present(train_frame)
        self._validate_raw_numeric_types_and_finiteness(train_frame, allow_missing_imputation=False)

        for column_name in self.feature_spec.raw_numeric_columns:
            column_values = train_frame[column_name].to_numpy(dtype=float)
            self.training_raw_numeric_medians[column_name] = float(np.median(column_values))
            self.training_raw_numeric_ranges[column_name] = (
                float(np.min(column_values)),
                float(np.max(column_values)),
            )

        for column_name in self.feature_spec.categorical_columns:
            if train_frame[column_name].isna().any():
                raise ValueError(f"Training categorical column '{column_name}' contains missing values.")
            observed_categories = set(train_frame[column_name].astype(str).unique().tolist())
            self.known_categories_by_column[column_name] = observed_categories

        working_frame = self._apply_deterministic_features(train_frame)
        feature_names: list[str] = []

        if self.feature_spec.continuous_numeric_columns:
            continuous_columns = list(self.feature_spec.continuous_numeric_columns)
            self.numeric_scaler = StandardScaler()
            self.numeric_scaler.fit(working_frame[continuous_columns].to_numpy(dtype=float))
            feature_names.extend(continuous_columns)

        if self.feature_spec.unscaled_numeric_columns:
            feature_names.extend(self.feature_spec.unscaled_numeric_columns)

        if self.feature_spec.categorical_columns:
            categorical_columns = list(self.feature_spec.categorical_columns)
            self.categorical_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.categorical_encoder.fit(working_frame[categorical_columns].astype(str))
            encoded_names = self.categorical_encoder.get_feature_names_out(categorical_columns).tolist()
            feature_names.extend(str(name) for name in encoded_names)

        self.output_feature_names = feature_names
        self.is_fitted = True
        return self

    def transform(
        self,
        input_frame: pd.DataFrame,
        allow_missing_imputation: bool = False,
        raise_on_configured_bounds: bool = True,
    ) -> tuple[np.ndarray, InputGuardrailReport]:
        """Validate inputs, enforce hard guardrails, log drift alerts, and return a float32 feature matrix."""
        if not self.is_fitted:
            raise RuntimeError("PreCallPreprocessor must be fitted on training data before transform.")

        self._validate_required_columns_present(input_frame)
        self._validate_raw_numeric_types_and_finiteness(
            input_frame,
            allow_missing_imputation=allow_missing_imputation,
        )

        sanitized_frame = input_frame.copy()
        missing_imputed_by_column: dict[str, int] = {}
        out_of_configured_bounds: dict[str, int] = {}
        out_of_training_range: dict[str, int] = {}
        unseen_categories_by_column: dict[str, list[str]] = {}
        unseen_row_counts_by_column: dict[str, int] = {}

        for column_name in self.feature_spec.raw_numeric_columns:
            column_values = sanitized_frame[column_name].to_numpy(dtype=float)
            missing_mask = np.isnan(column_values)
            missing_count = int(np.sum(missing_mask))
            if missing_count > 0:
                missing_imputed_by_column[column_name] = missing_count
                imputed_values = np.where(
                    missing_mask,
                    self.training_raw_numeric_medians[column_name],
                    column_values,
                )
                sanitized_frame[column_name] = imputed_values
                column_values = imputed_values

            if column_name in self.configured_numeric_bounds:
                lower_bound, upper_bound = self.configured_numeric_bounds[column_name]
                outside_config_count = int(np.sum((column_values < lower_bound) | (column_values > upper_bound)))
                if outside_config_count > 0:
                    out_of_configured_bounds[column_name] = outside_config_count

            train_min, train_max = self.training_raw_numeric_ranges[column_name]
            outside_train_count = int(np.sum((column_values < train_min) | (column_values > train_max)))
            if outside_train_count > 0:
                out_of_training_range[column_name] = outside_train_count

        if out_of_configured_bounds and raise_on_configured_bounds:
            raise ValueError(f"Configured physical bounds violated: {out_of_configured_bounds}")

        for column_name in self.feature_spec.categorical_columns:
            missing_categorical_mask = sanitized_frame[column_name].isna()
            missing_categorical_count = int(missing_categorical_mask.sum())
            if missing_categorical_count > 0:
                if not allow_missing_imputation:
                    raise ValueError(
                        f"Categorical column '{column_name}' has {missing_categorical_count} missing values."
                    )
                missing_imputed_by_column[column_name] = missing_categorical_count
                sanitized_frame.loc[missing_categorical_mask, column_name] = "unknown"

            string_series = sanitized_frame[column_name].astype(str)
            known_categories = self.known_categories_by_column[column_name]
            unseen_mask = ~string_series.isin(known_categories)
            unseen_row_count = int(unseen_mask.sum())
            if unseen_row_count > 0:
                unseen_values = sorted(string_series.loc[unseen_mask].unique().tolist())
                unseen_categories_by_column[column_name] = unseen_values
                unseen_row_counts_by_column[column_name] = unseen_row_count

        working_frame = self._apply_deterministic_features(sanitized_frame)
        matrix_blocks: list[np.ndarray] = []

        if self.feature_spec.continuous_numeric_columns and self.numeric_scaler is not None:
            continuous_columns = list(self.feature_spec.continuous_numeric_columns)
            scaled_continuous = self.numeric_scaler.transform(working_frame[continuous_columns].to_numpy(dtype=float))
            matrix_blocks.append(np.asarray(scaled_continuous, dtype=np.float32))

        if self.feature_spec.unscaled_numeric_columns:
            unscaled_columns = list(self.feature_spec.unscaled_numeric_columns)
            unscaled_matrix = working_frame[unscaled_columns].to_numpy(dtype=np.float32)
            matrix_blocks.append(unscaled_matrix)

        if self.feature_spec.categorical_columns and self.categorical_encoder is not None:
            categorical_columns = list(self.feature_spec.categorical_columns)
            encoded_categorical = self.categorical_encoder.transform(working_frame[categorical_columns].astype(str))
            matrix_blocks.append(np.asarray(encoded_categorical, dtype=np.float32))

        feature_matrix = np.hstack(matrix_blocks).astype(np.float32)
        if not bool(np.all(np.isfinite(feature_matrix))):
            raise ValueError("Transformed feature matrix contains NaN or infinite values.")

        report = InputGuardrailReport(
            row_count=int(len(input_frame)),
            missing_values_imputed_by_column=missing_imputed_by_column,
            out_of_configured_bounds_by_column=out_of_configured_bounds,
            out_of_training_range_by_column=out_of_training_range,
            unseen_categories_by_column=unseen_categories_by_column,
            unseen_category_row_counts_by_column=unseen_row_counts_by_column,
        )
        return feature_matrix, report

    def save(self, artifact_path: Path) -> Path:
        """Persist the fitted preprocessor to disk for standalone inference."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted preprocessor.")
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, artifact_path)
        return artifact_path

    @classmethod
    def load(cls, artifact_path: Path) -> PreCallPreprocessor:
        """Load a previously saved PreCallPreprocessor artifact from disk."""
        loaded_object = joblib.load(artifact_path)
        if not isinstance(loaded_object, cls):
            raise TypeError(f"Expected PreCallPreprocessor at {artifact_path}, found {type(loaded_object).__name__}.")
        return loaded_object

    def _validate_required_columns_present(self, input_frame: pd.DataFrame) -> None:
        """Verify all raw columns required by the feature set exist in input_frame."""
        required_columns = list(self.feature_spec.raw_numeric_columns) + list(self.feature_spec.categorical_columns)
        missing_columns = [column_name for column_name in required_columns if column_name not in input_frame.columns]
        if missing_columns:
            raise ValueError(
                f"Missing required columns for feature set '{self.feature_spec.feature_set_name}': {missing_columns}"
            )

    def _validate_raw_numeric_types_and_finiteness(
        self,
        input_frame: pd.DataFrame,
        allow_missing_imputation: bool,
    ) -> None:
        """Verify numeric columns have numeric dtype and contain no infinite or disallowed missing values."""
        for column_name in self.feature_spec.raw_numeric_columns:
            if not pd.api.types.is_numeric_dtype(input_frame[column_name]):
                raise TypeError(f"Numeric column '{column_name}' must have a numeric dtype.")
            column_values = input_frame[column_name].to_numpy(dtype=float)
            if bool(np.any(np.isinf(column_values))):
                raise ValueError(f"Numeric column '{column_name}' contains infinite values.")
            if not allow_missing_imputation and bool(np.any(np.isnan(column_values))):
                raise ValueError(f"Numeric column '{column_name}' contains NaN values.")

    def _apply_deterministic_features(self, input_frame: pd.DataFrame) -> pd.DataFrame:
        """Run shared stateless feature engineering when customer/campaign features are active."""
        if not self.feature_spec.requires_customer_engineering:
            return input_frame
        return add_deterministic_pre_call_features(
            input_frame=input_frame,
            not_contacted_days_code=self.not_contacted_days_code,
        )


def compute_positive_class_weight(train_targets: np.ndarray) -> float:
    """Compute negative-to-positive ratio strictly on training targets for weighted binary cross-entropy."""
    positive_count = float(np.sum(train_targets == 1))
    negative_count = float(np.sum(train_targets == 0))
    if positive_count <= 0.0:
        raise ValueError("Training targets contain no positive examples.")
    return negative_count / positive_count


def prepare_feature_set_splits(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_set_name: str,
    config: dict[str, Any],
    allow_leakage_features: bool = False,
) -> tuple[PreCallPreprocessor, PreparedSplitArrays]:
    """Fit a preprocessor on train_frame only and transform train, validation, and test splits."""
    dataset_config = config["dataset"]
    guardrail_config = config["guardrails"]
    target_column = str(dataset_config["target_indicator_column"])

    feature_spec = build_feature_set_spec(
        feature_set_name=feature_set_name,
        config=config,
        allow_leakage_features=allow_leakage_features,
    )
    preprocessor = PreCallPreprocessor(
        feature_spec=feature_spec,
        configured_numeric_bounds=guardrail_config["numeric_bounds"],
        not_contacted_days_code=int(dataset_config["not_contacted_days_code"]),
    )
    preprocessor.fit(train_frame)

    train_features, _ = preprocessor.transform(train_frame)
    validation_features, validation_guardrails = preprocessor.transform(validation_frame)
    test_features, test_guardrails = preprocessor.transform(test_frame)

    prepared_splits = PreparedSplitArrays(
        feature_set_name=feature_set_name,
        feature_names=list(preprocessor.output_feature_names),
        train_features=train_features,
        train_targets=train_frame[target_column].to_numpy(dtype=np.float32),
        validation_features=validation_features,
        validation_targets=validation_frame[target_column].to_numpy(dtype=np.float32),
        test_features=test_features,
        test_targets=test_frame[target_column].to_numpy(dtype=np.float32),
        validation_guardrails=validation_guardrails,
        test_guardrails=test_guardrails,
    )
    return preprocessor, prepared_splits


class BankMarketingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping preprocessed tabular feature matrices and binary subscription targets."""

    def __init__(self, feature_matrix: np.ndarray, target_vector: np.ndarray) -> None:
        """Convert NumPy feature and target arrays into float32 PyTorch tensors."""
        if len(feature_matrix) != len(target_vector):
            raise ValueError("feature_matrix and target_vector must have identical row counts.")
        self.feature_tensor = torch.from_numpy(np.ascontiguousarray(feature_matrix, dtype=np.float32))
        self.target_tensor = torch.from_numpy(np.ascontiguousarray(target_vector, dtype=np.float32))

    def __len__(self) -> int:
        """Return total number of examples in the dataset."""
        return int(self.feature_tensor.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a single (features, target) tensor pair."""
        return self.feature_tensor[index], self.target_tensor[index]


def build_dataloaders(
    prepared_splits: PreparedSplitArrays,
    batch_size: int = 256,
    random_seed: int = 42,
) -> dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    """Create train, validation, and test PyTorch DataLoaders with deterministic training shuffle."""
    train_dataset = BankMarketingDataset(prepared_splits.train_features, prepared_splits.train_targets)
    validation_dataset = BankMarketingDataset(prepared_splits.validation_features, prepared_splits.validation_targets)
    test_dataset = BankMarketingDataset(prepared_splits.test_features, prepared_splits.test_targets)

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(random_seed)

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=shuffle_generator,
        ),
        "validation": DataLoader(validation_dataset, batch_size=batch_size, shuffle=False),
        "test": DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
    }


def run_preprocessing_verification(config_path: Path | None = None) -> None:
    """Verify train-only preprocessing, guardrails, leakage isolation, recency scaling, and DataLoader batching."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]

    cleaned_frame = pd.read_csv(
        resolve_project_path(str(dataset_config["cleaned_csv_path"]))
    )
    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )

    print("=== Leakage Guardrail Check ===")
    try:
        build_feature_set_spec(LEAKAGE_DEMO_FEATURE_SET, config)
    except ValueError as leakage_error:
        print(f"Blocked '{LEAKAGE_DEMO_FEATURE_SET}' by default: {leakage_error}")
    else:
        raise RuntimeError(
            f"Expected '{LEAKAGE_DEMO_FEATURE_SET}' to be rejected without opt-in."
        )

    print("\n=== Feature Set Matrix Shapes and Guardrail Reports ===")
    fitted_preprocessors: dict[str, PreCallPreprocessor] = {}
    prepared_by_set: dict[str, PreparedSplitArrays] = {}

    feature_set_runs = [
        (feature_set_name, False)
        for feature_set_name in (
            PRIMARY_PRE_CALL_FEATURE_SETS + STRICT_PRE_CALL_FEATURE_SETS
        )
    ] + [(LEAKAGE_DEMO_FEATURE_SET, True)]

    for feature_set_name, allow_leakage in feature_set_runs:
        preprocessor, prepared = prepare_feature_set_splits(
            train_frame=split_data.train_frame,
            validation_frame=split_data.validation_frame,
            test_frame=split_data.test_frame,
            feature_set_name=feature_set_name,
            config=config,
            allow_leakage_features=allow_leakage,
        )
        fitted_preprocessors[feature_set_name] = preprocessor
        prepared_by_set[feature_set_name] = prepared

        print(
            f"\nFeature Set {feature_set_name}: "
            f"train={prepared.train_features.shape}, "
            f"val={prepared.validation_features.shape}, "
            f"test={prepared.test_features.shape}"
        )
        print(
            f"  Val out-of-configured-bounds: "
            f"{prepared.validation_guardrails.out_of_configured_bounds_by_column}"
        )
        print(
            f"  Test out-of-configured-bounds: "
            f"{prepared.test_guardrails.out_of_configured_bounds_by_column}"
        )
        print(
            f"  Val out-of-training-range: "
            f"{prepared.validation_guardrails.out_of_training_range_by_column}"
        )
        print(
            f"  Test out-of-training-range: "
            f"{prepared.test_guardrails.out_of_training_range_by_column}"
        )
        print(
            f"  Val unseen categories: "
            f"{prepared.validation_guardrails.unseen_categories_by_column}"
        )
        print(
            f"  Test unseen categories: "
            f"{prepared.test_guardrails.unseen_categories_by_column}"
        )

    print("\n=== Strict Pre-Call Column Isolation Check ===")
    strict_validation_frame = split_data.validation_frame.drop(
        columns=sorted(AMBIGUOUS_PRE_CALL_COLUMNS)
    )
    for strict_set_name in STRICT_PRE_CALL_FEATURE_SETS:
        stripped_features, _ = fitted_preprocessors[strict_set_name].transform(
            strict_validation_frame
        )
        max_strict_diff = float(
            np.max(
                np.abs(
                    prepared_by_set[strict_set_name].validation_features
                    - stripped_features
                )
            )
        )
        print(
            f"  {strict_set_name} without ambiguous columns | "
            f"max abs diff: {max_strict_diff:.8f}"
        )

    print("\n=== Hard Configured-Bounds Enforcement Check ===")
    set_b_preprocessor = fitted_preprocessors["B"]
    set_b_splits = prepared_by_set["B"]
    invalid_age_sample = split_data.validation_frame.iloc[[0]].copy()
    invalid_age_sample["age"] = -5
    try:
        set_b_preprocessor.transform(invalid_age_sample)
    except ValueError as bounds_error:
        print(f"Rejected invalid age (-5) as hard error: {bounds_error}")
    else:
        raise RuntimeError(
            "Expected negative age to raise a configured-bounds ValueError."
        )

    print("\n=== Training Recency Regimes and Scaled Diagnostics (Feature Set B) ===")
    train_pdays = split_data.train_frame["pdays"].to_numpy(dtype=int)
    train_previous = split_data.train_frame["previous"].to_numpy(dtype=int)
    not_contacted_code = int(dataset_config["not_contacted_days_code"])
    never_contacted_count = int(
        np.sum((train_pdays == not_contacted_code) & (train_previous == 0))
    )
    missing_recency_prior_count = int(
        np.sum((train_pdays == not_contacted_code) & (train_previous > 0))
    )
    valid_recency_count = int(np.sum(train_pdays != not_contacted_code))
    print(f"  Train never contacted (pdays==999, previous==0): {never_contacted_count}")
    print(
        f"  Train prior contact with missing recency "
        f"(pdays==999, previous>0): {missing_recency_prior_count}"
    )
    print(f"  Train valid recency (pdays!=999): {valid_recency_count}")

    recency_index = set_b_splits.feature_names.index(
        "log1p_days_since_previous_contact"
    )
    for split_label, matrix in (
        ("train", set_b_splits.train_features),
        ("validation", set_b_splits.validation_features),
        ("test", set_b_splits.test_features),
    ):
        scaled_recency = matrix[:, recency_index]
        print(
            f"  Unscaled log1p_days_since_previous_contact ({split_label}): "
            f"min={float(np.min(scaled_recency)):.3f}, "
            f"max={float(np.max(scaled_recency)):.3f}"
        )

    positive_weight = compute_positive_class_weight(set_b_splits.train_targets)
    print("\n=== Training Class Imbalance Weight ===")
    print(
        f"Positive class weight (negative_count / positive_count): "
        f"{positive_weight:.3f}"
    )

    preprocessors_dir = resolve_project_path(
        str(config["artifacts"]["preprocessors_dir"])
    )
    artifact_path = preprocessors_dir / "set_b_preprocessor.joblib"
    set_b_preprocessor.save(artifact_path)

    reloaded_preprocessor = PreCallPreprocessor.load(artifact_path)
    reloaded_validation_features, _ = reloaded_preprocessor.transform(
        split_data.validation_frame
    )
    max_reload_difference = float(
        np.max(
            np.abs(
                set_b_splits.validation_features
                - reloaded_validation_features
            )
        )
    )
    print("\n=== Preprocessor Persistence Check ===")
    print(
        f"Saved and reloaded {artifact_path} | "
        f"max abs diff: {max_reload_difference:.8f}"
    )

    dataloaders = build_dataloaders(
        set_b_splits,
        batch_size=256,
        random_seed=int(split_config["random_seeds"][0]),
    )
    first_batch_features, first_batch_targets = next(
        iter(dataloaders["train"])
    )
    print("\n=== PyTorch DataLoader Check (Feature Set B) ===")
    print(
        f"First train batch: features={tuple(first_batch_features.shape)} "
        f"({first_batch_features.dtype}), "
        f"targets={tuple(first_batch_targets.shape)} "
        f"({first_batch_targets.dtype})"
    )

if __name__ == "__main__":
    run_preprocessing_verification()
