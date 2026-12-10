from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="California House Price Prediction", page_icon="🏠", layout="wide")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]


@st.cache_resource
def load_artifacts():
    required = [MODEL_PATH, SCALER_PATH, METADATA_PATH]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    # Load only the pickle artifacts included with this trusted project.
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    with SCALER_PATH.open("rb") as file:
        scaler = pickle.load(file)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, scaler, metadata


def prepare_input(values: dict, scaler, metadata: dict) -> pd.DataFrame:
    frame = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    for column, bounds in metadata.get("outlier_clipping", {}).items():
        if column in frame.columns:
            frame[column] = frame[column].clip(bounds["lower"], bounds["upper"])
    scaled = scaler.transform(frame)
    return pd.DataFrame(scaled, columns=FEATURES)


def price_tier(value: float, metadata: dict) -> str:
    thresholds = metadata["price_category_thresholds"]
    if value < thresholds["low_upper"]:
        return "Low"
    if value < thresholds["medium_upper"]:
        return "Medium"
    return "High"


def main():
    st.title("🏠 California House Price Prediction")
    st.caption("Enter the area details below. The trained Random Forest model will predict after you submit.")
    st.warning(
        "This project predicts the median house value of a California census block group. "
        "It is a machine-learning estimate based on the dataset, not a live market quote or an appraisal."
    )

    try:
        model, scaler, metadata = load_artifacts()
    except Exception as exc:
        st.error(f"Could not load the trained model files: {exc}")
        st.info("Keep the models/ folder beside the app/ folder in the project structure.")
        st.stop()

    st.subheader("Enter property-area information")
    st.write("Fill in all eight features, then press **Predict House Price**.")

    with st.form("house_prediction_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            med_inc = st.number_input(
                "Median Income (MedInc, in $10,000s)", min_value=0.5, max_value=15.0,
                value=3.87, step=0.1, help="Median income for the block group."
            )
            house_age = st.number_input(
                "Median House Age (years)", min_value=1.0, max_value=52.0,
                value=28.0, step=1.0
            )
            ave_rooms = st.number_input(
                "Average Rooms (AveRooms)", min_value=1.0, max_value=20.0,
                value=5.4, step=0.1
            )
            ave_bedrms = st.number_input(
                "Average Bedrooms (AveBedrms)", min_value=0.5, max_value=10.0,
                value=1.1, step=0.05
            )
        with c2:
            population = st.number_input(
                "Block Group Population", min_value=10, max_value=15000,
                value=1425, step=50
            )
            ave_occup = st.number_input(
                "Average Occupancy (AveOccup)", min_value=1.0, max_value=15.0,
                value=3.0, step=0.1
            )
            latitude = st.number_input(
                "Latitude", min_value=32.5, max_value=42.0,
                value=34.05, step=0.05, format="%.2f"
            )
            longitude = st.number_input(
                "Longitude", min_value=-124.5, max_value=-114.0,
                value=-118.24, step=0.05, format="%.2f"
            )

        submitted = st.form_submit_button(
            "Predict House Price", type="primary", use_container_width=True
        )

    if submitted:
        values = {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }
        try:
            model_input = prepare_input(values, scaler, metadata)
            prediction = float(model.predict(model_input)[0])
            if not np.isfinite(prediction):
                raise ValueError("The model returned an invalid prediction.")

            price_usd = prediction * 100_000
            st.divider()
            st.subheader("Prediction Result")
            r1, r2 = st.columns(2)
            with r1:
                st.metric("Estimated Median House Value", f"${price_usd:,.0f}")
            with r2:
                st.metric("Predicted Price Category", price_tier(prediction, metadata))
            st.caption(
                f"Model output: {prediction:.4f} × $100,000. "
                "The dataset target has an upper cap of $500,001."
            )
            with st.expander("Show the values sent to the model"):
                st.dataframe(
                    pd.DataFrame({"Feature": list(values.keys()), "Entered value": list(values.values())}),
                    hide_index=True,
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("No prediction has been generated yet. Enter your values above and press Predict House Price.")


if __name__ == "__main__":
    main()
