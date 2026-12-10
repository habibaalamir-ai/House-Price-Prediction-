# Testing Report

## Checks performed on the supplied project

- Confirmed all eight required feature columns and the `MedHouseVal` target are present in the processed-data artifact.
- Confirmed the test prediction CSV contains 4,128 rows and no missing values.
- Loaded the saved `StandardScaler` and `RandomForestRegressor`.
- Recreated Random Forest predictions from `X_test_raw`; maximum absolute difference from `Dataset/predictions.csv` was approximately `1.33e-15`.
- Recalculated regression metrics from the saved prediction CSV: MAE `0.32865`, MSE `0.25698`, RMSE `0.50693`, and R² `0.80389`.
- Added automated pytest checks in `tests/test_project.py` for artifact presence, feature order, model/scaler consistency, metadata, and a sample prediction.

## Run tests

From the repository root:

```bash
python -m pip install pytest
python -m pytest -q
```

## Environment compatibility

The supplied model artifacts were serialized using scikit-learn 1.9.1. The requirements file pins that version to reduce pickle compatibility warnings and failures. Use a compatible Python release (recommended 3.10–3.12).

## Limitations

The full Streamlit browser session was not launched in this packaging environment. The application code and artifact loading/prediction path were reviewed and covered by the artifact tests. The dataset's target is capped at 5.00001 ($500,001), and predictions should be interpreted as regional estimates rather than individual property appraisals.
