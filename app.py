import json

import altair as alt
import keras
import numpy as np
import pandas as pd
import shap
import streamlit as st
from xgboost import XGBRegressor

MODEL_DIR = "model"
MONTHS = {"April": 4, "May": 5, "June": 6, "July": 7, "August": 8,
          "September": 9, "October": 10, "November": 11}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

UTC_OFFSET = {
    "ATL": -5, "BOS": -5, "CLT": -5, "DTW": -5, "EWR": -5, "IAD": -5,
    "JFK": -5, "LGA": -5, "MIA": -5, "PHL": -5,
    "DFW": -6, "ORD": -6, "DEN": -7, "LAX": -8, "OAK": -8, "SFO": -8,
}

CITIES = {
    "ATL": "Atlanta", "BOS": "Boston", "CLT": "Charlotte", "DEN": "Denver",
    "DFW": "Dallas", "DTW": "Detroit", "EWR": "Newark", "IAD": "Washington",
    "JFK": "New York", "LAX": "Los Angeles", "LGA": "New York", "MIA": "Miami",
    "OAK": "Oakland", "ORD": "Chicago", "PHL": "Philadelphia", "SFO": "San Francisco",
}

LABELS = {
    "distance_miles": "Distance", "days_left": "Days before departure",
    "dep_hour": "Departure hour", "arr_hour": "Arrival hour",
    "is_basic_economy": "Basic economy", "airline": "Airline", "origin": "Origin",
    "destination": "Destination", "stops": "Stops", "duration_hours": "Duration",
    "flight_month": "Month", "flight_dow": "Day of week",
}
BLUE, RED, GRAY = "#3f5fd1", "#b04e57", "#6b7280"


@st.cache_resource
def load_artifacts():
    with open(f"{MODEL_DIR}/meta.json") as f:
        meta = json.load(f)
    xgb = XGBRegressor()
    xgb.load_model(f"{MODEL_DIR}/xgb_model.json")
    fnn = keras.models.load_model(f"{MODEL_DIR}/fnn_model.keras")
    with open(f"{MODEL_DIR}/scalers.json") as f:
        scalers = json.load(f)
    routes = pd.read_csv(f"{MODEL_DIR}/route_defaults.csv")
    explainer = shap.TreeExplainer(xgb)
    route_airlines = pd.read_csv(f"{MODEL_DIR}/route_airlines.csv")
    month_days = pd.read_csv(f"{MODEL_DIR}/month_days.csv", index_col="flight_month")
    return meta, xgb, fnn, scalers, routes, explainer, route_airlines, month_days


def build_features(trip, days_left, columns):
    """Turn the user input into rows with the same columns as the training data."""
    rows = pd.DataFrame(0.0, index=range(len(days_left)), columns=columns)
    for name in ["stops", "duration_hours", "distance_miles", "distance_missing",
                 "is_basic_economy",
                 "dep_hour", "arr_hour", "flight_dow", "flight_month"]:
        rows[name] = trip[name]
    rows["days_left"] = days_left
    for name in ["origin", "destination", "airline"]:
        rows[f"{name}_{trip[name]}"] = 1.0
    return rows


def predict_fnn(fnn, scalers, rows):
    x = rows.copy()
    cols = scalers["scale_cols"]
    x[cols] = (x[cols] - np.array(scalers["x_mean"])) / np.array(scalers["x_scale"])
    pred = fnn.predict(x.values.astype("float32"), verbose=0).ravel()
    return pred * scalers["y_scale"] + scalers["y_mean"]


st.set_page_config(page_title="Flight Fare Prediction", page_icon="✈️", layout="wide")
meta, xgb, fnn, scalers, routes, explainer, route_airlines, month_days = load_artifacts()

st.title("US Flight Fare Prediction")
st.caption("One-way coach fares, based on Expedia searches from April to October 2022.")

with st.sidebar:
    st.header("Trip details")
    def airport_name(code):
        return f"{code} · {CITIES[code]}"

    origin = st.selectbox("Origin", meta["origins"], index=meta["origins"].index("LAX"),
                          format_func=airport_name)
    destinations = [d for d in meta["destinations"] if d != origin]
    destination = st.selectbox("Destination", destinations, format_func=airport_name,
                               index=destinations.index("JFK") if "JFK" in destinations else 0)

    route = routes[(routes["origin"] == origin) & (routes["destination"] == destination)]
    if route.empty:
        st.warning("No data for this route. Please pick another one.")
        st.stop()

    stops = st.selectbox("Number of stops", sorted(route["stops"].unique()),
                         format_func=lambda n: "Nonstop" if n == 0 else f"{n} stop(s)")
    airlines = sorted(route_airlines.query(
        "origin == @origin and destination == @destination and stops == @stops")["airline"])
    airline = st.selectbox("Airline", airlines,
                           index=airlines.index("American Airlines") if "American Airlines" in airlines else 0)
    month = st.selectbox("Departure month", list(MONTHS), index=2)
    day = st.selectbox("Departure day", DAYS)
    dep_hour = st.slider("Departure hour (local time)", 0, 23, 9)
    first_day, last_day = month_days.loc[MONTHS[month], ["min", "max"]].astype(int).tolist()
    days_left = st.slider("Days before departure", first_day, last_day,
                          min(max(14, first_day), last_day))
    basic = st.checkbox("Basic economy")

info = route[route["stops"] == stops].iloc[0]
time_diff = UTC_OFFSET[destination] - UTC_OFFSET[origin]
arr_hour = int(dep_hour + 0.5 + info["duration_hours"] + time_diff) % 24

distance = info["distance_miles"]
missing = int(pd.isna(distance))
if missing:
    distance = route["distance_miles"].median()
    if pd.isna(distance):
        distance = routes["distance_miles"].median()

trip = {
    "origin": origin,
    "destination": destination,
    "airline": airline,
    "stops": stops,
    "duration_hours": info["duration_hours"],
    "distance_miles": distance,
    "distance_missing": missing,
    "is_basic_economy": int(basic),
    "dep_hour": dep_hour,
    "arr_hour": arr_hour,
    "flight_dow": DAYS.index(day),
    "flight_month": MONTHS[month],
}

row = build_features(trip, [days_left], meta["feature_columns"])
xgb_price = max(float(xgb.predict(row)[0]), 0)
fnn_price = max(float(predict_fnn(fnn, scalers, row)[0]), 0)

col1, col2 = st.columns(2)
for col, label, price, mae, mape in [
        (col1, "XGBoost", xgb_price, meta["xgb_mae"], meta.get("xgb_mape")),
        (col2, "Neural Network", fnn_price, meta["nn_mae"], meta.get("nn_mape"))]:
    with col.container(border=True):
        st.metric(label, f"${price:,.0f}")
        if mape:
            st.caption(f"Typical error about ±{mape:.0f}% (test MAPE), "
                       f"roughly ${price * (1 - mape / 100):,.0f} to ${price * (1 + mape / 100):,.0f}")
        else:
            st.caption(f"Typical error: ±${mae:,.0f} (test MAE)")

if abs(xgb_price - fnn_price) > 0.3 * min(xgb_price, fnn_price):
    st.warning("The models disagree by more than 30%. Treat these estimates with caution.",
               icon="⚠️")

hours, minutes = divmod(round(info["duration_hours"] * 60), 60)
with st.container(border=True):
    st.markdown(f"**Estimated trip**  {hours}h {minutes:02d}m · {distance:,.0f} mi · "
                f"arrives around {arr_hour:02d}:00 local")
    if info["n"] < 30:
        st.caption("This route has very few samples, so the prediction is less reliable.")

all_days = np.arange(first_day, last_day + 1)
curve_rows = build_features(trip, all_days, meta["feature_columns"])
curve = pd.DataFrame({
    "days": all_days,
    "XGBoost": xgb.predict(curve_rows),
    "Neural Network": predict_fnn(fnn, scalers, curve_rows),
}).melt("days", var_name="model", value_name="fare")

with st.container(border=True):
    st.subheader("Estimated fare by days before departure")
    models = ["XGBoost", "Neural Network"]
    lines = alt.Chart(curve).mark_line(strokeWidth=2.5).encode(
        x=alt.X("days:Q", title="Days before departure",
                scale=alt.Scale(domain=[first_day, last_day])),
        y=alt.Y("fare:Q", title="Fare (USD)", scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=models, range=[BLUE, GRAY])),
        strokeDash=alt.StrokeDash("model:N", legend=None,
                                  scale=alt.Scale(domain=models, range=[[1, 0], [6, 4]])),
        tooltip=["model", "days", alt.Tooltip("fare:Q", format="$,.0f")],
    )
    marker = alt.Chart(pd.DataFrame({"days": [days_left]})).mark_rule(
        color=GRAY, strokeDash=[2, 3]).encode(x="days:Q")
    st.altair_chart(lines + marker, width="stretch")
    st.caption("Compares different flights searched at different times, it is not the price history of "
               "one flight. A model estimate from one period of data, not a guarantee of future prices.")

values = pd.Series(explainer.shap_values(row)[0], index=row.columns)

groups = values.index.to_series().str.replace(r"^(origin|destination|airline)_.*", r"\1", regex=True)
values = values.groupby(groups).sum().drop("distance_missing")
effects = pd.DataFrame({"input": values.index.map(LABELS), "effect": values.values})
effects["direction"] = np.where(effects["effect"] > 0, "Raises fare", "Lowers fare")
effects = effects.sort_values("effect", key=abs, ascending=False)

with st.container(border=True):
    st.subheader("Why this price?")
    bars = alt.Chart(effects, height=alt.Step(28)).mark_bar().encode(
        x=alt.X("effect:Q", title="Impact on estimated fare (USD)"),
        y=alt.Y("input:N", title=None, sort=list(effects["input"]),
                axis=alt.Axis(labelLimit=200)),
        color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=["Lowers fare", "Raises fare"], range=[BLUE, RED])),
        tooltip=["input", alt.Tooltip("effect:Q", format="+$,.0f")],
    )
    st.altair_chart(bars, width="stretch")
    base = float(np.ravel(explainer.expected_value)[0])
    st.caption(f"SHAP values from XGBoost, starting from an average fare of ${base:,.0f}.")