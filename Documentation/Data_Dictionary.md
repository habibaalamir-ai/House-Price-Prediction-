# Data Dictionary — California Housing Dataset

## Dataset Source
- **Name:** California Housing Dataset
- **Source:** Scikit-learn (`sklearn.datasets.fetch_california_housing`)
- **Reference URL:** https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html
- **Records:** 20,640 California census block groups (1990 U.S. Census)
- **Features:** 8 numeric features + 1 numeric target (`MedHouseVal`)
- **Missing Values:** 0

## Feature Descriptions

| Feature | Type | Unit / Scale | Description |
| :--- | :--- | :--- | :--- |
| `MedInc` | `float64` | Tens of thousands of USD ($10k) | Median income in the block group |
| `HouseAge` | `float64` | Years | Median house age in the block group |
| `AveRooms` | `float64` | Count | Average number of rooms per household |
| `AveBedrms` | `float64` | Count | Average number of bedrooms per household |
| `Population` | `float64` | People | Total block group population |
| `AveOccup` | `float64` | People / household | Average number of household members |
| `Latitude` | `float64` | Degrees | Block group geographic latitude |
| `Longitude` | `float64` | Degrees | Block group geographic longitude |

## Target Variable

| Target | Type | Unit / Scale | Description |
| :--- | :--- | :--- | :--- |
| `MedHouseVal` | `float64` | Hundreds of thousands of USD ($100k) | Median house value for California districts (capped at `5.00001` = $500,001) |
