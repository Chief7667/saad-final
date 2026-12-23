"""Exploratory data analysis, anomaly inspection, and diagnostic plots on the cleaned dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from bank_marketing_drift.data_pipeline import (
    ENGINEERED_PRE_CALL_NUMERIC_COLUMNS,
    load_experiment_config,
    resolve_project_path,
    split_chronologically,
)

HUMAN_READABLE_LABELS: dict[str, str] = {
    "age": "Client Age (Years)",
    "campaign": "Current Contacts (Count)",
    "log1p_campaign_contacts": "Log(1 + Current Contacts)",
    "pdays": "Raw Days Since Contact",
    "days_since_previous_contact_clean": "Clean Recency (Days)",
    "previous": "Prior Contacts (Count)",
    "log1p_previous_contacts": "Log(1 + Prior Contacts)",
    "was_previously_contacted": "Previously Contacted (0/1)",
    "pdays_not_contacted_code_indicator": "No-Recency Code 999 (0/1)",
    "emp.var.rate": "Employment Var. Rate (%)",
    "cons.price.idx": "Consumer Price Index",
    "cons.conf.idx": "Consumer Confidence Index",
    "euribor3m": "3-Month Euribor Rate (%)",
    "nr.employed": "Employed Workforce (k)",
    "subscribed_indicator": "Subscribed (0/1)",
    "job": "Occupation Category",
    "marital": "Marital Status",
    "education": "Education Level",
    "default": "Credit in Default Status",
    "housing": "Housing Loan Status",
    "loan": "Personal Loan Status",
    "contact": "Contact Communication Type",
    "month": "Last Contact Month",
    "day_of_week": "Last Contact Day of Week",
    "poutcome": "Previous Campaign Outcome",
}

MONTH_NAME_TO_NUMBER: dict[str, int] = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def reconstruct_chronological_dates(cleaned_frame: pd.DataFrame, start_year: int = 2008) -> pd.Series:
    """Infer calendar month dates from ordered month names starting in May 2008."""
    month_numbers = cleaned_frame["month"].str.lower().map(MONTH_NAME_TO_NUMBER).to_numpy(dtype=int)
    month_step_differences = np.diff(month_numbers, prepend=month_numbers[0])
    year_rollover_flags = (month_step_differences < 0).astype(int)
    reconstructed_years = start_year + np.cumsum(year_rollover_flags)
    return pd.to_datetime(
        {
            "year": reconstructed_years,
            "month": month_numbers,
            "day": np.ones_like(month_numbers),
        }
    )


def inspect_anomalous_records(cleaned_frame: pd.DataFrame, target_indicator_column: str) -> dict[str, Any]:
    """Summarize remaining edge-case records in the cleaned dataset."""
    zero_duration_subset = cleaned_frame[cleaned_frame["duration"] == 0]
    extreme_age_subset = cleaned_frame[(cleaned_frame["age"] < 18) | (cleaned_frame["age"] > 95)]
    high_campaign_subset = cleaned_frame[cleaned_frame["campaign"] > 30]
    inconsistent_pdays_mask = (cleaned_frame["pdays"] == 999) & (cleaned_frame["previous"] > 0)
    consistent_contacted_mask = cleaned_frame["pdays"] != 999

    return {
        "remaining_zero_duration_count": int(len(zero_duration_subset)),
        "retained_extreme_age_count": int(len(extreme_age_subset)),
        "retained_high_campaign_count": int(len(high_campaign_subset)),
        "pdays_999_with_previous_gt_0_rate_percent": round(
            float(cleaned_frame.loc[inconsistent_pdays_mask, target_indicator_column].mean() * 100.0), 2
        ),
        "pdays_valid_contacted_rate_percent": round(
            float(cleaned_frame.loc[consistent_contacted_mask, target_indicator_column].mean() * 100.0), 2
        ),
    }


def compute_training_correlations(
    train_frame: pd.DataFrame,
    numeric_columns: list[str],
    target_indicator_column: str,
) -> pd.DataFrame:
    """Compute Pearson correlations among engineered pre-call numeric features and target on training data."""
    selected_columns = numeric_columns + [target_indicator_column]
    return train_frame[selected_columns].corr(method="pearson")


def compute_training_mutual_information(
    train_frame: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    target_indicator_column: str,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Estimate mutual information in nats between each pre-call feature and subscription on training data."""
    numeric_matrix = train_frame[numeric_columns].to_numpy(dtype=float)

    ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoded_categorical_matrix = ordinal_encoder.fit_transform(train_frame[categorical_columns].astype(str))

    combined_feature_matrix = np.hstack([numeric_matrix, encoded_categorical_matrix])
    discrete_feature_mask = np.array(
        [False] * len(numeric_columns) + [True] * len(categorical_columns),
        dtype=bool,
    )
    target_array = train_frame[target_indicator_column].to_numpy(dtype=int)

    mutual_information_nats = mutual_info_classif(
        combined_feature_matrix,
        target_array,
        discrete_features=discrete_feature_mask,
        random_state=random_seed,
    )

    all_feature_names = numeric_columns + categorical_columns
    ranking_frame = pd.DataFrame(
        {
            "feature_name": all_feature_names,
            "display_label": [HUMAN_READABLE_LABELS.get(name, name) for name in all_feature_names],
            "mutual_information_nats": mutual_information_nats,
        }
    )
    return ranking_frame.sort_values("mutual_information_nats", ascending=False).reset_index(drop=True)


def plot_timeline_regime_shift(
    cleaned_frame: pd.DataFrame,
    reconstructed_dates: pd.Series,
    train_end_index: int,
    validation_end_index: int,
    target_indicator_column: str,
    output_path: Path,
) -> Figure:
    """Plot monthly subscription rate and 3-month Euribor rate with non-overlapping split labels."""
    timeline_frame = pd.DataFrame(
        {
            "calendar_month": reconstructed_dates,
            "subscribed_indicator": cleaned_frame[target_indicator_column].to_numpy(dtype=float),
            "euribor_rate_percent": cleaned_frame["euribor3m"].to_numpy(dtype=float),
        }
    )
    monthly_summary = (
        timeline_frame.groupby("calendar_month", as_index=False)
        .agg(
            subscription_rate_percent=("subscribed_indicator", lambda series: float(series.mean() * 100.0)),
            euribor_mean_percent=("euribor_rate_percent", "mean"),
        )
        .sort_values("calendar_month")
    )

    train_split_date = reconstructed_dates.iloc[train_end_index]
    validation_split_date = reconstructed_dates.iloc[validation_end_index]

    figure, primary_axis = plt.subplots(figsize=(10.8, 5.6))
    secondary_axis = primary_axis.twinx()

    line_subscription = primary_axis.plot(
        monthly_summary["calendar_month"],
        monthly_summary["subscription_rate_percent"],
        color="#1f5a99",
        marker="o",
        linewidth=2.0,
        markersize=4.5,
        label="Monthly Subscription Rate (%)",
    )
    line_euribor = secondary_axis.plot(
        monthly_summary["calendar_month"],
        monthly_summary["euribor_mean_percent"],
        color="#c85200",
        marker="s",
        linewidth=2.0,
        markersize=4.5,
        linestyle="--",
        label="Mean 3-Month Euribor Rate (%)",
    )

    primary_axis.axvline(train_split_date, color="#444444", linestyle=":", linewidth=1.4)
    primary_axis.axvline(validation_split_date, color="#444444", linestyle=":", linewidth=1.4)

    upper_subscription_limit = float(monthly_summary["subscription_rate_percent"].max()) * 1.18
    primary_axis.set_ylim(0.0, upper_subscription_limit)
    secondary_axis.set_ylim(0.0, 5.8)

    primary_axis.annotate(
        "Validation Start",
        xy=(train_split_date, upper_subscription_limit * 0.96),
        xytext=(5, 0),
        textcoords="offset points",
        fontsize=9,
        va="top",
        ha="left",
        color="#222222",
    )
    primary_axis.annotate(
        "Test Start",
        xy=(validation_split_date, upper_subscription_limit * 0.96),
        xytext=(5, 0),
        textcoords="offset points",
        fontsize=9,
        va="top",
        ha="left",
        color="#222222",
    )

    primary_axis.set_title(
        "Monthly Term-Deposit Subscription Rate and 3-Month Euribor Over Time (2008 to 2010)",
        pad=30,
    )
    primary_axis.set_xlabel("Campaign Month (Date)")
    primary_axis.set_ylabel("Subscription Rate (%)", color="#1f5a99")
    secondary_axis.set_ylabel("3-Month Euribor Rate (%)", color="#c85200")

    primary_axis.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    primary_axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    primary_axis.spines["top"].set_visible(False)
    secondary_axis.spines["top"].set_visible(False)

    combined_handles = line_subscription + line_euribor
    combined_labels = [str(handle.get_label()) for handle in combined_handles]
    primary_axis.legend(
        combined_handles,
        combined_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure


def plot_training_correlation_heatmap(correlation_matrix: pd.DataFrame, output_path: Path) -> Figure:
    """Plot a Pearson correlation matrix for engineered pre-call numeric features on training data."""
    display_labels = [HUMAN_READABLE_LABELS.get(column_name, column_name) for column_name in correlation_matrix.columns]
    correlation_values = correlation_matrix.to_numpy(dtype=float)

    figure, heatmap_axis = plt.subplots(figsize=(10.5, 8.6))
    image = heatmap_axis.imshow(correlation_values, cmap="coolwarm", vmin=-1.0, vmax=1.0)

    tick_positions = np.arange(len(display_labels))
    heatmap_axis.set_xticks(tick_positions)
    heatmap_axis.set_yticks(tick_positions)
    heatmap_axis.set_xticklabels(display_labels, rotation=40, ha="right", fontsize=9)
    heatmap_axis.set_yticklabels(display_labels, fontsize=9)

    row_count, column_count = correlation_values.shape
    for row_index in range(row_count):
        for column_index in range(column_count):
            cell_value = correlation_values[row_index, column_index]
            text_color = "white" if abs(cell_value) > 0.55 else "black"
            heatmap_axis.text(
                column_index,
                row_index,
                f"{cell_value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    colorbar = figure.colorbar(image, ax=heatmap_axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Pearson Correlation Coefficient (Unitless)")
    heatmap_axis.set_title("Training-Split Correlations of Engineered Pre-Call Numeric Features", pad=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure


def plot_mutual_information_ranking(
    mutual_information_frame: pd.DataFrame,
    economic_columns: list[str],
    output_path: Path,
    top_feature_count: int = 15,
) -> Figure:
    """Plot top pre-call features ranked by training-split mutual information in nats."""
    top_frame = mutual_information_frame.head(top_feature_count).iloc[::-1]
    bar_colors = [
        "#c85200" if feature_name in economic_columns else "#1f5a99"
        for feature_name in top_frame["feature_name"].to_list()
    ]

    figure, bar_axis = plt.subplots(figsize=(9.5, 6.0), constrained_layout=True)
    bar_axis.barh(top_frame["display_label"], top_frame["mutual_information_nats"], color=bar_colors)
    bar_axis.set_xlabel("Mutual Information with Subscription (Nats)")
    bar_axis.set_ylabel("Pre-Call Feature")
    bar_axis.set_title("Top Engineered Pre-Call Features by Training-Split Mutual Information")
    bar_axis.spines["top"].set_visible(False)
    bar_axis.spines["right"].set_visible(False)

    economic_patch = Rectangle((0, 0), 1, 1, color="#c85200")
    customer_patch = Rectangle((0, 0), 1, 1, color="#1f5a99")
    bar_axis.legend(
        [customer_patch, economic_patch],
        ["Customer and Campaign Features", "Economic Indicators"],
        loc="lower right",
        frameon=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure


def plot_training_pca_projection(
    train_frame: pd.DataFrame,
    numeric_columns: list[str],
    target_indicator_column: str,
    output_path: Path,
) -> tuple[Figure, np.ndarray, int]:
    """Plot full and zoomed 2D PCA views of standardized engineered numeric training features."""
    scaler = StandardScaler()
    standardized_matrix = scaler.fit_transform(train_frame[numeric_columns].to_numpy(dtype=float))

    pca_model = PCA(n_components=2, random_state=42)
    principal_components = pca_model.fit_transform(standardized_matrix)
    explained_variance_percent = pca_model.explained_variance_ratio_ * 100.0

    target_array = train_frame[target_indicator_column].to_numpy(dtype=int)
    non_subscriber_mask = target_array == 0
    subscriber_mask = target_array == 1

    component_one_values = principal_components[:, 0]
    component_two_values = principal_components[:, 1]
    x_low_percentile, x_high_percentile = np.percentile(component_one_values, [1.0, 99.0])
    y_low_percentile, y_high_percentile = np.percentile(component_two_values, [1.0, 99.0])

    x_padding = float((x_high_percentile - x_low_percentile) * 0.08)
    y_padding = float((y_high_percentile - y_low_percentile) * 0.08)
    x_zoom_bounds = (float(x_low_percentile) - x_padding, float(x_high_percentile) + x_padding)
    y_zoom_bounds = (float(y_low_percentile) - y_padding, float(y_high_percentile) + y_padding)

    inside_zoom_mask = (
        (component_one_values >= x_zoom_bounds[0])
        & (component_one_values <= x_zoom_bounds[1])
        & (component_two_values >= y_zoom_bounds[0])
        & (component_two_values <= y_zoom_bounds[1])
    )
    outside_zoom_count = int(np.sum(~inside_zoom_mask))

    figure, (full_axis, zoomed_axis) = plt.subplots(1, 2, figsize=(13.2, 5.4), constrained_layout=True)

    for axis in (full_axis, zoomed_axis):
        axis.scatter(
            component_one_values[non_subscriber_mask],
            component_two_values[non_subscriber_mask],
            c="#8aa6c1",
            alpha=0.18,
            s=9,
            label="Did Not Subscribe",
        )
        axis.scatter(
            component_one_values[subscriber_mask],
            component_two_values[subscriber_mask],
            c="#c85200",
            alpha=0.55,
            s=13,
            label="Subscribed",
        )
        axis.set_xlabel(f"Principal Component 1 ({explained_variance_percent[0]:.1f}% Variance)")
        axis.set_ylabel(f"Principal Component 2 ({explained_variance_percent[1]:.1f}% Variance)")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    zoom_box = Rectangle(
        (x_zoom_bounds[0], y_zoom_bounds[0]),
        x_zoom_bounds[1] - x_zoom_bounds[0],
        y_zoom_bounds[1] - y_zoom_bounds[0],
        fill=False,
        edgecolor="#333333",
        linestyle="--",
        linewidth=1.2,
        label="Zoomed Core Region",
    )
    full_axis.add_patch(zoom_box)
    full_axis.set_title("Full Training Distribution (All Outliers Visible)")
    full_axis.legend(loc="upper right", frameon=False, markerscale=1.6)

    zoomed_axis.set_xlim(x_zoom_bounds)
    zoomed_axis.set_ylim(y_zoom_bounds)
    zoomed_axis.set_title(f"Zoomed Core (1st to 99th Percentile; {outside_zoom_count} Points Outside Box)")
    zoomed_axis.legend(loc="upper right", frameon=False, markerscale=1.6)

    figure.suptitle("Training-Split 2D PCA of Standardized Engineered Pre-Call Numeric Features", fontsize=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    return figure, explained_variance_percent, outside_zoom_count


def run_eda(config_path: Path | None = None) -> None:
    """Run anomaly inspection, training-split EDA statistics, and save diagnostic plots."""
    config = load_experiment_config(config_path)
    dataset_config = config["dataset"]
    split_config = config["splits"]
    feature_config = config["features"]

    cleaned_frame = pd.read_csv(
    resolve_project_path(str(dataset_config["cleaned_csv_path"]))
)
    target_indicator_column = str(dataset_config["target_indicator_column"])

    reconstructed_dates = reconstruct_chronological_dates(cleaned_frame)
    anomaly_report = inspect_anomalous_records(
        cleaned_frame=cleaned_frame,
        target_indicator_column=target_indicator_column,
    )

    split_data = split_chronologically(
        cleaned_frame=cleaned_frame,
        train_fraction=float(split_config["train_fraction"]),
        validation_fraction=float(split_config["validation_fraction"]),
    )

    economic_columns = list(feature_config["economic_numeric"])
    engineered_numeric_columns = list(ENGINEERED_PRE_CALL_NUMERIC_COLUMNS) + economic_columns
    categorical_columns = list(feature_config["customer_and_campaign_categorical"])

    correlation_matrix = compute_training_correlations(
        train_frame=split_data.train_frame,
        numeric_columns=engineered_numeric_columns,
        target_indicator_column=target_indicator_column,
    )
    mutual_information_frame = compute_training_mutual_information(
        train_frame=split_data.train_frame,
        numeric_columns=engineered_numeric_columns,
        categorical_columns=categorical_columns,
        target_indicator_column=target_indicator_column,
        random_seed=int(split_config["random_seeds"][0]),
    )

    figures_dir = resolve_project_path(
    str(config["artifacts"]["figures_dir"])
)
    train_end_index = len(split_data.train_frame)
    validation_end_index = len(split_data.train_frame) + len(split_data.validation_frame)

    timeline_figure = plot_timeline_regime_shift(
        cleaned_frame=cleaned_frame,
        reconstructed_dates=reconstructed_dates,
        train_end_index=train_end_index,
        validation_end_index=validation_end_index,
        target_indicator_column=target_indicator_column,
        output_path=figures_dir / "eda_timeline_drift.png",
    )
    correlation_figure = plot_training_correlation_heatmap(
        correlation_matrix=correlation_matrix,
        output_path=figures_dir / "eda_train_correlations.png",
    )
    mutual_info_figure = plot_mutual_information_ranking(
        mutual_information_frame=mutual_information_frame,
        economic_columns=economic_columns,
        output_path=figures_dir / "eda_train_mutual_information.png",
    )
    pca_figure, pca_variance_percent, outside_zoom_count = plot_training_pca_projection(
        train_frame=split_data.train_frame,
        numeric_columns=engineered_numeric_columns,
        target_indicator_column=target_indicator_column,
        output_path=figures_dir / "eda_train_pca.png",
    )

    for figure_object in (timeline_figure, correlation_figure, mutual_info_figure, pca_figure):
        plt.close(figure_object)

    print("=== Post-Cleaning Edge-Case Verification ===")
    for metric_name, metric_value in anomaly_report.items():
        print(f"  {metric_name}: {metric_value}")

    print("\n=== Top 10 Training Mutual Information Features (Engineered, Nats) ===")
    print(mutual_information_frame.head(10)[["feature_name", "mutual_information_nats"]].to_string(index=False))

    print("\n=== Training PCA Summary (Engineered Numeric Features) ===")
    print(f"PC1: {pca_variance_percent[0]:.2f}%, PC2: {pca_variance_percent[1]:.2f}%")
    print(f"Points outside 1st-99th percentile zoom box (visible in full panel): {outside_zoom_count}")
    print(f"Updated 4 EDA figures in {figures_dir}/")


if __name__ == "__main__":
    run_eda()
