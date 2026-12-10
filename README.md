# Logistics Predictive Optimization (v1)

Predicts shipment delivery time on synthetic logistics data, flags high-risk routes and generates optimization recommendations.

> **Note:** This version is superseded by v2, which is leakage-aware, cross-validated and includes a Streamlit demo.

## Features

- Generates a synthetic dataset of 1,200 shipments (random seed 42)
- Compares Linear Regression, Decision Tree and Random Forest models
- Runs 5-fold cross-validation on the base Random Forest
- Tunes the Random Forest with GridSearchCV
- Selects and saves the best model
- Plots model comparison, actual vs. predicted values, residuals and feature importance
- Flags high-risk routes (90th percentile threshold)
- Produces optimization recommendations, a transportation cost analysis and a KPI summary

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The dataset is generated only if `data/logistics_data.csv` does not exist. Delete that file to regenerate it.

## Project structure

```
.
├── main.py              # Runs the whole pipeline
├── requirements.txt
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── optimization.py
├── data/                # Dataset (created at runtime)
├── models/              # Saved model (created at runtime)
├── outputs/             # Result files (created at runtime)
└── visualizations/      # Charts (created at runtime)
```

## Main outputs

| Path | Contents |
|---|---|
| `models/best_delivery_time_model.pkl` | Best model, saved with joblib |
| `outputs/predictions.csv` | Test-set actual and predicted delivery times, errors and shipment details |
| `outputs/` | Also receives model comparison, feature importance, route risk and recommendation results |
| `visualizations/` | Charts |

## Limitations

- The data is synthetic, so results do not reflect real-world performance.
- The best model is chosen from test-set results, so its reported score may be optimistic.
- High-risk routes are identified from the test set only, not the full dataset.
