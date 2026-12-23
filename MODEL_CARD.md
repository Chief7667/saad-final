# Model Card: Bank Marketing Prediction

## Overview

This project uses machine learning to predict which bank customers are most likely to subscribe to a term deposit before receiving a marketing call.

The primary model is **Logistic Regression** using Feature Set `A_strict`, containing 41 pre-call features. A PyTorch neural network was also trained and evaluated for comparison.

The primary model was selected using validation results and exported to `artifacts/models/final_selected_model.joblib`.

## Dataset and Training

The project uses the UCI Bank Marketing dataset, containing records from a Portuguese bank between May 2008 and November 2010.

The data was split chronologically:

| Split | Rows | Date Range |
|---|---:|---|
| Training | 24,703 | May–November 2008 |
| Validation | 8,234 | November 2008–May 2009 |
| Test | 8,235 | May 2009–November 2010 |

Preprocessing was fitted on training data only. Validation data was used for model selection. The test data was reserved for final comparisons and additional analyses.

Post-call information, such as call duration, was excluded from the primary models to prevent data leakage.

## Test Results

The main evaluation metric is **top-10% lift**, which measures how effectively the model identifies subscribers among the highest-ranked 10% of customers.

| Model | Feature Set | Precision | Whole Lift | Within-Block Lift |
|---|---|---:|---:|---:|
| Previous-Success Rule | Rule | 69.58% | 2.257× | 1.500× |
| Logistic Regression | A_strict | 66.50% | 2.157× | 1.718× |
| Logistic Regression | A | 48.91% | 1.586× | 1.445× |
| Logistic Regression | B | 42.48% | 1.378× | 1.747× |
| PyTorch 2-Hidden MLP | A_strict | 34.26% | 1.111× | 1.054× |

The primary model exceeded the project's target of 1.50 mean within-block lift, achieving 1.718× on the test set.

However, the Previous-Success Rule achieved higher whole-test lift, showing that machine learning did not outperform every baseline.

## Key Findings

- Economic indicators changed substantially between training and test periods. Statistical drift tests flagged 12 of 21 features.
- Adding economic features changed 88.47% of the customers selected by Logistic Regression.
- The strict customer-focused feature set performed better than the corresponding economic-feature set in the primary comparison.
- Adding post-call call duration artificially increased model performance, demonstrating the importance of preventing data leakage.
- Model performance and customer selection rates varied across time periods and demographic groups.

## Limitations

- The dataset comes from one Portuguese bank and covers 2008–2010. Results may not generalize to current banking environments.
- The model's predicted scores are intended for ranking, not calibrated probabilities.
- Performance declined across the test periods, falling below the 1.50 lift target in the final block.
- Differences in selection rates across demographic and employment groups require further investigation.
- The analysis identifies historical patterns, not causal relationships.

## Model Artifacts

The final evaluation produces:

- `artifacts/models/final_selected_model.joblib`
- `artifacts/preprocessors/final_selected_preprocessor.joblib`
- `artifacts/models/final_selected_pytorch.onnx`

The ONNX neural network passed validation conformance testing against its PyTorch version.