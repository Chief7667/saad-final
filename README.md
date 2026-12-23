# Bank Marketing Under Economic Change

Saad Ahmad (@Chief7667)

## Purpose

This project evaluates how macroeconomic indicators affect pre-call term-deposit ranking when economic conditions change over time. Using the UCI Bank Marketing dataset (May 2008 to November 2010), it compares non-ML baselines, logistic regression, and PyTorch neural networks across chronological splits alongside SciPy drift tests, Captum Integrated Gradients, ONNX conformance checks, robustness curves, and fairness auditing.

## Usage Instructions

### Clone and Install

Requires Python 3.11 or 3.12 and `uv`.

```bash
git clone [https://github.com/Chief7667/saad-final.git](https://github.com/Chief7667/saad-final.git)
cd saad-final
uv sync --all-groups
```

### Run the Pipeline

Run the modules sequentially from the repository root:

```bash
uv run python -m bank_marketing_drift.data_pipeline
uv run python -m bank_marketing_drift.eda
uv run python -m bank_marketing_drift.preprocessing
uv run python -m bank_marketing_drift.metrics
uv run python -m bank_marketing_drift.train
uv run python -m bank_marketing_drift.inference
uv run python -m bank_marketing_drift.ablation_and_explainability
uv run python -m bank_marketing_drift.drift_and_final_evaluation

### 4. Re-Execute or Inspect the Notebook Locally

After running the pipeline above to populate `artifacts/`, re-execute the notebook in place to refresh all embedded tables and graphs:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/bank_marketing_drift.ipynb
```

You can then open `notebooks/bank_marketing_drift.ipynb` in VS Code or launch JupyterLab with `uv run jupyter lab` to view everything interactively.
```

### Inference Example

```python
from pathlib import Path
import pandas as pd
from bank_marketing_drift.inference import OnnxInferenceEngine
from bank_marketing_drift.preprocessing import PreCallPreprocessor

sample = pd.read_csv("data/processed/bank-additional-cleaned.csv").tail(5)
preprocessor = PreCallPreprocessor.load(Path("artifacts/preprocessors/final_selected_pytorch_preprocessor.joblib"))
engine = OnnxInferenceEngine(preprocessor, Path("artifacts/models/final_selected_pytorch.onnx"))
print(engine.predict_from_dataframe(sample).predicted_probabilities.round(4))
```

## Known Issues

- PyTorch 2.9 logs a `DeprecationWarning` during legacy TorchScript ONNX export (`dynamo=False`), kept for dynamic-batch compatibility.
- Generated files under `data/` and `artifacts/` are excluded by `.gitignore` and recreated by running the pipeline.

## Feature Roadmap

- Automate rolling-window retraining triggered by SciPy drift thresholds.
- Calibrate output scores on recent validation cohorts and add unit tests under `tests/`.

## Contributing

Open a pull request after placing functions over 20 lines in `bank_marketing_drift/`, passing `uv run ruff check bank_marketing_drift` and `uv run mypy bank_marketing_drift`, and writing commit messages completing "When applied, this commit will...".
 
## License

Code is licensed under [LICENSE](./LICENSE). Dataset records are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Contact

Saad Ahmad @ Chief7667