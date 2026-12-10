# House Price Prediction — California Housing

An end-to-end Machine Learning project built around the **California Housing Dataset** from `scikit-learn`. The primary task is regression: predict `MedHouseVal`, the median house value for a California census block group. Additional tracks demonstrate price-tier classification and geographic/socioeconomic clustering.

## Project deliverables

- Data preprocessing, missing-value/duplicate checks, outlier clipping, train/test split, and feature scaling.
- Exploratory Data Analysis (descriptive statistics, histograms, and correlation heatmap).
- Visualizations (geographic distribution, feature importance, model comparison, and actual-vs-predicted plot).
- Regression comparison: Linear Regression, Decision Tree Regressor, and Random Forest Regressor.
- Classification into Low / Medium / High price tiers.
- K-Means clustering with Elbow and Silhouette analysis.
- Evaluation metrics: MAE, MSE, RMSE, and R².
- Streamlit interface that loads the saved regression model and scaler.
- Documentation and automated artifact consistency tests.

## Repository structure

```text
House-Price-Prediction/
├── Dataset/
│   ├── processed_data.pkl
│   └── predictions.csv
├── Notebooks/
│   ├── 01_Data_Preprocessing.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Visualization.ipynb
│   ├── 04_Regression.ipynb
│   ├── 05_Classification.ipynb
│   ├── 06_Clustering.ipynb
│   ├── 07_Evaluation.ipynb
│   └── Main_Integration.ipynb
├── charts/
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── model_metadata.json
├── app/
│   └── app.py
├── tests/
│   └── test_project.py
├── Documentation/
├── README.md
├── requirements.txt
├── run_app.bat
└── run_app.sh
```

## Dataset and features

Dataset: `fetch_california_housing(as_frame=True)`

Target: `MedHouseVal` (units of $100,000; the dataset target is capped at 5.00001).

Features: `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, and `Longitude`.

The target is a regional median, not the price of an individual property. Inputs therefore describe a census block group.

## Setup

Python 3.10–3.12 is recommended for broad package compatibility. Use the same scikit-learn version specified below because the saved `.pkl` model and scaler were serialized with scikit-learn 1.9.1.

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/app.py
```

Or use `run_app.bat` on Windows / `bash run_app.sh` on macOS or Linux.

## Run the notebooks

Open the project folder in Jupyter, then run notebooks in this order:

1. `01_Data_Preprocessing.ipynb`
2. `02_EDA.ipynb`
3. `04_Regression.ipynb`
4. `03_Visualization.ipynb`
5. `05_Classification.ipynb`
6. `06_Clustering.ipynb`
7. `07_Evaluation.ipynb`
8. `Main_Integration.ipynb` (integrated demonstration)

**Important:** the notebooks use relative paths such as `../Dataset/` and are intended to be run with the notebook working directory set to `Notebooks/`. The preprocessing, regression, and evaluation notebooks regenerate shared artifacts. Run preprocessing before regression; run regression before visualization and evaluation.

The first dataset fetch may require an internet connection to download the California Housing dataset into the scikit-learn cache.

## Run the consistency tests

From the project root:

```bash
pip install pytest
python -m pytest -q
```

The tests check required artifacts, feature order, model/scaler consistency, metadata thresholds, and a sample prediction.

## Current saved regression results

The supplied prediction file was independently checked against the saved scaler and Random Forest model. The reproduced predictions match the CSV (maximum absolute difference below `1e-8`).

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.533 (approx.) | 0.746 (approx.) | 0.648 (approx.) |
| Decision Tree | 0.454 (approx.) | 0.579 (approx.) | 0.681 (approx.) |
| Random Forest | 0.3287 | 0.5069 | 0.8039 |

Metric units for MAE/RMSE are $100,000 units. Multiply by 100,000 to express them in dollars. These are the saved run's results; retraining can produce slightly different values depending on library versions and settings.

## Notes and limitations

- `MedHouseVal` is a regional median and not an exact listing or appraisal value.
- The dataset is historical and geographically limited to California.
- Predictions are constrained by the dataset's target ceiling.
- The saved model/scaler are pickle artifacts. Load only files from this trusted repository.
- The preprocessing notebook clips selected feature outliers using dataset-wide 1st/99th percentiles before the train/test split. This preserves consistency with the supplied saved artifacts, but it introduces a small preprocessing leakage risk. A stricter future experiment should estimate clipping thresholds on training data only and apply those same thresholds to the test data and app.
- Classification and clustering are supplementary tracks; regression remains the project's primary objective.
