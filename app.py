from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.joblib"
DATA_PATH =  BASE / "data" / "california_housing_new.csv"

CITIES = {
    "Los Angeles": (34.05, -118.25),
    "San Francisco": (37.77, -122.42),
    "San Diego": (32.72, -117.16),
    "San Jose": (37.34, -121.89),
    "Sacramento": (38.58, -121.49),
    "Fresno": (36.74, -119.79),
}

st.set_page_config(page_title="California House Price Predictor", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def test_results():
    """Rebuild the notebook's test split to measure the saved model."""
    df = pd.read_csv(DATA_PATH)
    x, y = df.drop(columns=["MedHouseVal"]), df["MedHouseVal"]
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    pred = load_model().predict(x_test)
    mae = mean_absolute_error(y_test, pred) * 100000
    return pred, y_test.to_numpy() - pred, mae


st.title("California House Price Predictor")
st.caption("Estimates the median house value of a neighbourhood, based on 1990 census data.")

if not MODEL_PATH.exists():
    st.error("model.joblib not found. Run the joblib.dump line in your Day 8 notebook, "
             "then keep model.joblib in the same folder as app.py.")
    st.stop()

model = load_model()
predict_tab, performance_tab = st.tabs(["Predict", "Model performance"])

with predict_tab:
    inputs_col, map_col = st.columns(2, gap="large")

    with map_col:
        city = st.selectbox("Start from a city", list(CITIES))
        lat0, lon0 = CITIES[city]
        lat = st.slider("Latitude", 32.54, 41.95, lat0, 0.01, key=f"lat_{city}")
        lon = st.slider("Longitude", -124.35, -114.31, lon0, 0.01, key=f"lon_{city}")
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=8, size=800)

    with inputs_col:
        income = st.number_input("Median household income (US$, 1990)",
                                 5000, 150000, 35000, 1000)
        age = st.slider("Median house age (years)", 1, 52, 29)
        rooms = st.slider("Average rooms per household", 1.0, 12.0, 5.2, 0.1)
        bedrooms = st.slider("Average bedrooms per household", 0.5, 4.0, 1.05, 0.05)
        population = st.number_input("Neighbourhood population", 3, 10000, 1166, 50)
        occupancy = st.slider("Average people per household", 1.0, 8.0, 2.8, 0.1)
        clicked = st.button("Predict price", type="primary")

        if clicked:
            row = pd.DataFrame([{
                "MedInc": income / 10000,
                "HouseAge": age,
                "AveRooms": rooms,
                "AveBedrms": bedrooms,
                "Population": population,
                "AveOccup": occupancy,
                "Latitude": lat,
                "Longitude": lon,
            }])
            price = model.predict(row)[0] * 100000
            st.metric("Estimated median house value (1990)", f"${price:,.0f}")
            if DATA_PATH.exists():
                st.write(f"On test data, the model is off by ${test_results()[2]:,.0f} on average.")
            if price >= 450000:
                st.warning("The training data is capped near $500,000, "
                           "so estimates this high are less reliable.")

with performance_tab:
    st.subheader("Cross-validation comparison (before tuning)")
    st.dataframe(pd.DataFrame({
        "Model": ["HistGradientBoosting", "Random Forest", "Ridge",
                  "Linear Regression", "Lasso"],
        "RMSE": [0.472, 0.512, 0.721, 0.721, 1.156],
        "MAE": [0.317, 0.335, 0.529, 0.529, 0.914],
        "R²": [0.833, 0.804, 0.611, 0.611, 0.000],
    }), hide_index=True)

    if DATA_PATH.exists():
        pred, residuals, _ = test_results()
        st.subheader("Residuals on test data")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(pred, residuals, s=6)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xlabel("Predicted (in $100,000)")
        ax.set_ylabel("Actual minus predicted")
        st.pyplot(fig)
    else:
        st.info("Add california_housing_new.csv next to app.py to see test results.")