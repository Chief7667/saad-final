"""Load, validate, clean, engineer deterministic pre-call features, and split the UCI Bank Marketing dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

ENGINEERED_PRE_CALL_NUMERIC_COLUMNS: tuple[str, ...] = (
    "age",
    "log1p_campaign_contacts",
    "days_since_previous_contact_clean",
    "log1p_previous_contacts",
    "was_previously_contacted",
    "pdays_not_contacted_code_indicator",
)
DEFAULT_CONFIG_RELATIVE_PATH: Path = Path("configs/experiment_config.yaml")


@dataclass(frozen=True)
class CleaningReport:
    """Summary metrics collected during dataset cleaning and quality inspection."""

    raw_row_count: int
    duplicate_row_count: int
    zero_duration_removed_count: int
    cleaned_row_count: int
    not_contacted_row_count: int
    not_contacted_with_previous_contacts_count: int
    retained_extreme_age_row_count: int
    retained_high_campaign_row_count: int
    unknown_counts_by_column: dict[str, int]
    ambiguous_column_cardinalities: dict[str, int]
    guardrail_warnings: list[str]


@dataclass(frozen=True)
class ChronologicalSplit:
    """Ordered train, validation, and test DataFrames preserving file sequence."""

    train_frame: pd.DataFrame
    validation_frame: pd.DataFrame
    test_frame: pd.DataFrame


def get_project_root() -> Path:
    """Return the repository root directory containing the package and config files."""
    return Path(__file__).resolve().parent.parent


def resolve_project_path(path_value: str | Path, base_directory: Path | None = None) -> Path:
    """Resolve a relative path against the repository root while preserving absolute paths."""
    candidate_path = Path(path_value)
    if candidate_path.is_absolute():
        return candidate_path
    root_directory = get_project_root() if base_directory is None else base_directory
    return root_directory / candidate_path


def load_experiment_config(config_path: Path | None = None) -> dict[str, Any]:
    """Read and parse the YAML experiment configuration file from any working directory."""
    resolved_config_path = resolve_project_path(
        DEFAULT_CONFIG_RELATIVE_PATH if config_path is None else config_path
    )
    with resolved_config_path.open("r", encoding="utf-8") as config_file:
        parsed_config = yaml.safe_load(config_file)
    if not isinstance(parsed_config, dict):
        raise ValueError(
            f"Expected a mapping in {resolved_config_path}, found {type(parsed_config).__name__}."
        )
    return parsed_config


def download_raw_dataset(dataset_url: str, destination_path: Path, timeout_seconds: int = 30) -> Path:
    """Download the dataset CSV to destination_path if it is not already cached locally."""
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if destination_path.exists():
        return destination_path

    response = requests.get(dataset_url, timeout=timeout_seconds)
    response.raise_for_status()
    destination_path.write_bytes(response.content)
    return destination_path


def load_raw_dataframe(csv_path: Path, separator: str = ";") -> pd.DataFrame:
    """Load the raw bank marketing CSV into a pandas DataFrame."""
    return pd.read_csv(csv_path, sep=separator)


def validate_input_schema(raw_frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Validate required columns, target values, numeric types, and configured value bounds."""
    feature_config = config["features"]
    dataset_config = config["dataset"]
    guardrail_config = config["guardrails"]

    expected_columns = (
        feature_config["customer_and_campaign_numeric"]
        + feature_config["customer_and_campaign_categorical"]
        + feature_config["economic_numeric"]
        + feature_config["leakage_only_columns"]
        + [dataset_config["target_column"]]
    )
    missing_columns = [column_name for column_name in expected_columns if column_name not in raw_frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    target_column = str(dataset_config["target_column"])
    valid_labels = set(guardrail_config["valid_target_labels"])
    observed_labels = set(raw_frame[target_column].dropna().unique().tolist())
    if not observed_labels.issubset(valid_labels):
        unexpected_labels = sorted(observed_labels - valid_labels)
        raise ValueError(f"Unexpected target labels found: {unexpected_labels}")
    if raw_frame[target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    numeric_bounds: dict[str, list[float]] = guardrail_config["numeric_bounds"]
    guardrail_warnings: list[str] = []

    for column_name, bounds in numeric_bounds.items():
        if not pd.api.types.is_numeric_dtype(raw_frame[column_name]):
            raise TypeError(f"Column '{column_name}' must be numeric.")
        column_values = raw_frame[column_name].to_numpy(dtype=float)
        if not bool(np.all(np.isfinite(column_values))):
            raise ValueError(f"Column '{column_name}' contains NaN or infinite values.")

        lower_bound, upper_bound = float(bounds[0]), float(bounds[1])
        out_of_bounds_mask = (column_values < lower_bound) | (column_values > upper_bound)
        out_of_bounds_count = int(np.sum(out_of_bounds_mask))
        if out_of_bounds_count > 0:
            guardrail_warnings.append(
                f"Column '{column_name}' has {out_of_bounds_count} values outside [{lower_bound}, {upper_bound}]."
            )

    return guardrail_warnings


def add_deterministic_pre_call_features(
    input_frame: pd.DataFrame,
    not_contacted_days_code: int = 999,
) -> pd.DataFrame:
    """Create stateless, leakage-free pre-call features shared across EDA, training, and inference."""
    enriched_frame = input_frame.copy()
    pdays_values = enriched_frame["pdays"].to_numpy(dtype=float)
    previous_values = enriched_frame["previous"].to_numpy(dtype=float)

    not_contacted_mask = pdays_values == float(not_contacted_days_code)
    clean_recency_days = np.where(not_contacted_mask, 0.0, pdays_values)
    enriched_frame["days_since_previous_contact_clean"] = clean_recency_days
    enriched_frame["log1p_days_since_previous_contact"] = np.log1p(clean_recency_days)
    enriched_frame["was_previously_contacted"] = ((~not_contacted_mask) | (previous_values > 0.0)).astype(int)
    enriched_frame["pdays_not_contacted_code_indicator"] = not_contacted_mask.astype(int)
    enriched_frame["log1p_previous_contacts"] = np.log1p(previous_values)

    if "campaign" in enriched_frame.columns:
        campaign_values = enriched_frame["campaign"].to_numpy(dtype=float)
        enriched_frame["log1p_campaign_contacts"] = np.log1p(campaign_values)

    return enriched_frame


def clean_dataset(
    raw_frame: pd.DataFrame,
    config: dict[str, Any],
    guardrail_warnings: list[str],
) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove duplicates and zero-duration rows in order, add deterministic features, and log an audit report."""
    dataset_config = config["dataset"]
    feature_config = config["features"]

    target_column = str(dataset_config["target_column"])
    target_indicator_column = str(dataset_config["target_indicator_column"])
    not_contacted_days_code = int(dataset_config["not_contacted_days_code"])

    raw_row_count = int(len(raw_frame))
    deduplicated_frame = raw_frame.drop_duplicates(keep="first").reset_index(drop=True)
    duplicate_row_count = raw_row_count - int(len(deduplicated_frame))

    zero_duration_mask = deduplicated_frame["duration"] == 0
    zero_duration_removed_count = int(zero_duration_mask.sum())
    filtered_frame = deduplicated_frame.loc[~zero_duration_mask].reset_index(drop=True)

    cleaned_frame = add_deterministic_pre_call_features(
        input_frame=filtered_frame,
        not_contacted_days_code=not_contacted_days_code,
    )
    cleaned_frame[target_indicator_column] = (cleaned_frame[target_column] == "yes").astype(int)
    cleaned_row_count = int(len(cleaned_frame))

    not_contacted_mask = cleaned_frame["pdays"] == not_contacted_days_code
    not_contacted_row_count = int(not_contacted_mask.sum())
    inconsistent_pdays_mask = not_contacted_mask & (cleaned_frame["previous"] > 0)
    not_contacted_with_previous_contacts_count = int(inconsistent_pdays_mask.sum())

    retained_extreme_age_row_count = int(((cleaned_frame["age"] < 18) | (cleaned_frame["age"] > 95)).sum())
    retained_high_campaign_row_count = int((cleaned_frame["campaign"] > 30).sum())

    categorical_columns = list(feature_config["customer_and_campaign_categorical"])
    unknown_counts_series = cleaned_frame[categorical_columns].apply(
        lambda column_series: int((column_series == "unknown").sum())
    )
    unknown_counts_by_column = {
        str(column_name): int(unknown_count)
        for column_name, unknown_count in unknown_counts_series.items()
    }

    ambiguous_columns = list(feature_config["ambiguous_pre_call_columns"])
    ambiguous_column_cardinalities = {
        column_name: int(cleaned_frame[column_name].nunique()) for column_name in ambiguous_columns
    }

    report = CleaningReport(
        raw_row_count=raw_row_count,
        duplicate_row_count=duplicate_row_count,
        zero_duration_removed_count=zero_duration_removed_count,
        cleaned_row_count=cleaned_row_count,
        not_contacted_row_count=not_contacted_row_count,
        not_contacted_with_previous_contacts_count=not_contacted_with_previous_contacts_count,
        retained_extreme_age_row_count=retained_extreme_age_row_count,
        retained_high_campaign_row_count=retained_high_campaign_row_count,
        unknown_counts_by_column=unknown_counts_by_column,
        ambiguous_column_cardinalities=ambiguous_column_cardinalities,
        guardrail_warnings=guardrail_warnings,
    )
    return cleaned_frame, report


def split_chronologically(
    cleaned_frame: pd.DataFrame,
    train_fraction: float,
    validation_fraction: float,
) -> ChronologicalSplit:
    """Split the DataFrame into train, validation, and test partitions preserving row order."""
    if train_fraction <= 0.0 or validation_fraction <= 0.0 or (train_fraction + validation_fraction) >= 1.0:
        raise ValueError("train_fraction and validation_fraction must be positive and sum to less than 1.0.")

    total_rows = len(cleaned_frame)
    train_end_index = int(total_rows * train_fraction)
    validation_end_index = int(total_rows * (train_fraction + validation_fraction))

    train_frame = cleaned_frame.iloc[:train_end_index].reset_index(drop=True)
    validation_frame = cleaned_frame.iloc[train_end_index:validation_end_index].reset_index(drop=True)
    test_frame = cleaned_frame.iloc[validation_end_index:].reset_index(drop=True)

    return ChronologicalSplit(
        train_frame=train_frame,
        validation_frame=validation_frame,
        test_frame=test_frame,
    )


def summarize_split_statistics(
    split_data: ChronologicalSplit,
    target_indicator_column: str,
    euribor_column: str = "euribor3m",
) -> pd.DataFrame:
    """Compute row counts, subscription rates, and euribor3m ranges for each chronological split."""
    split_pairs = [
        ("train", split_data.train_frame),
        ("validation", split_data.validation_frame),
        ("test", split_data.test_frame),
    ]
    summary_records: list[dict[str, Any]] = []
    for split_name, split_frame in split_pairs:
        target_array = split_frame[target_indicator_column].to_numpy(dtype=float)
        euribor_array = split_frame[euribor_column].to_numpy(dtype=float)
        summary_records.append(
            {
                "split": split_name,
                "row_count": int(len(split_frame)),
                "subscription_rate_percent": round(float(np.mean(target_array) * 100.0), 2),
                "euribor_min_percent": round(float(np.min(euribor_array)), 3),
                "euribor_max_percent": round(float(np.max(euribor_array)), 3),
            }
        )
    return pd.DataFrame(summary_records)


def run_data_audit(config_path: Path | None = None) -> None:
    """Execute download, validation, cleaning, chronological split, and print audit output."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]

    raw_csv_path = resolve_project_path(str(dataset_config["raw_csv_path"]))
    cleaned_csv_path = resolve_project_path(str(dataset_config["cleaned_csv_path"]))

    download_raw_dataset(
        dataset_url=str(dataset_config["source_url"]),
        destination_path=raw_csv_path,
        timeout_seconds=int(dataset_config["download_timeout_seconds"]),
    )
    raw_frame = load_raw_dataframe(csv_path=raw_csv_path, separator=str(dataset_config["separator"]))
    guardrail_warnings = validate_input_schema(raw_frame=raw_frame, config=config)
    cleaned_frame, report = clean_dataset(
        raw_frame=raw_frame,
        config=config,
        guardrail_warnings=guardrail_warnings,
    )

    cleaned_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_frame.to_csv(cleaned_csv_path, index=False)

    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )
    split_summary = summarize_split_statistics(
        split_data=split_data,
        target_indicator_column=str(dataset_config["target_indicator_column"]),
    )

    print("=== Data Cleaning Audit ===")
    print(f"Raw rows: {report.raw_row_count}")
    print(f"Duplicates removed (order preserved): {report.duplicate_row_count}")
    print(f"Zero-duration rows removed: {report.zero_duration_removed_count}")
    print(f"Cleaned rows: {report.cleaned_row_count}")
    print(f"Retained extreme-age rows (age < 18 or age > 95): {report.retained_extreme_age_row_count}")
    print(f"Retained high-campaign rows (campaign > 30): {report.retained_high_campaign_row_count}")
    print(f"pdays == 999 rows: {report.not_contacted_row_count}")
    print(f"pdays == 999 with previous > 0: {report.not_contacted_with_previous_contacts_count}")
    print(f"Guardrail warnings: {report.guardrail_warnings}")
    print("\n=== Chronological 60/20/20 Split Summary ===")
    print(split_summary.to_string(index=False))


if __name__ == "__main__":
    run_data_audit()
