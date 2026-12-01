import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Hotel Reservation Cancellation Predictor",
    page_icon="🏨",
    layout="wide"
)

MODEL_PATH = "random_forest_model.joblib"
DATA_PATH = "Hotel Reservations.csv"

# These mappings follow LabelEncoder's alphabetical ordering
# used in the supplied Jupyter Notebook.
MEAL_MAPPING = {
    "Meal Plan 1": 0,
    "Meal Plan 2": 1,
    "Meal Plan 3": 2,
    "Not Selected": 3
}
ROOM_MAPPING = {
    "Room_Type 1": 0,
    "Room_Type 2": 1,
    "Room_Type 3": 2,
    "Room_Type 4": 3,
    "Room_Type 5": 4,
    "Room_Type 6": 5,
    "Room_Type 7": 6
}
MARKET_MAPPING = {
    "Aviation": 0,
    "Complementary": 1,
    "Corporate": 2,
    "Offline": 3,
    "Online": 4
}

FEATURES = [
    "no_of_adults",
    "no_of_children",
    "no_of_weekend_nights",
    "no_of_week_nights",
    "type_of_meal_plan",
    "required_car_parking_space",
    "room_type_reserved",
    "lead_time",
    "market_segment_type",
    "repeated_guest",
    "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled",
    "avg_price_per_room",
    "no_of_special_requests"
]

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"'{MODEL_PATH}' file nahi mili. Is file ko app.py ke same folder mein rakhein."
        )
        st.stop()
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_scaler():
    """
    Notebook ke same preprocessing steps se scaler dobara fit karta hai:
    - Booking_ID remove
    - arrival date columns remove
    - lead_time aur avg_price_per_room ke IQR outliers remove
    - StandardScaler fit
    """
    if not os.path.exists(DATA_PATH):
        st.error(
            f"'{DATA_PATH}' file nahi mili. Original CSV ko app.py ke same folder mein rakhein."
        )
        st.stop()

    df = pd.read_csv(DATA_PATH)

    required = ["lead_time", "avg_price_per_room", "no_of_adults"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        st.error(f"CSV mein required columns missing hain: {missing}")
        st.stop()

    # --- Same order as the notebook (cells 19, 20, 42, 46) ---
    # 1) replace price 0 with the mean price
    df["avg_price_per_room"] = df["avg_price_per_room"].replace(
        0, df["avg_price_per_room"].mean()
    )
    # 2) drop bookings with 0 adults
    df = df[df["no_of_adults"] != 0]

    # 3) IQR outlier removal on lead_time and avg_price_per_room
    cols = ["lead_time", "avg_price_per_room"]
    q1 = df[cols].quantile(0.25)
    q3 = df[cols].quantile(0.75)
    iqr = q3 - q1
    mask = ~(
        (df[cols] < (q1 - 1.5 * iqr)) |
        (df[cols] > (q3 + 1.5 * iqr))
    ).any(axis=1)
    clean_df = df.loc[mask].copy()

    scaler = StandardScaler()
    scaler.fit(clean_df[["lead_time", "avg_price_per_room"]])
    return scaler

model = load_model()
scaler = load_scaler()

# ============================================================
# APPLICATION TITLE
# ============================================================
st.title("🏨 Hotel Reservation Cancellation Prediction")
st.write(
    "Booking details enter karein. Random Forest model predict karega "
    "ki booking cancel hone ki possibility hai ya nahi."
)
st.divider()

# ============================================================
# INPUT FORM
# ============================================================
with st.form("booking_form"):
    st.subheader("🧾 Booking Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        no_of_adults = st.number_input("Number of Adults", 0, 20, 2)
        no_of_children = st.number_input("Number of Children", 0, 20, 0)
        weekend_nights = st.number_input("Weekend Nights", 0, 30, 1)
        week_nights = st.number_input("Week Nights", 0, 60, 2)
        lead_time = st.number_input("Lead Time (days)", 0, 1000, 100)

    with c2:
        meal = st.selectbox(
            "Meal Plan",
            ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"]
        )
        room_type = st.selectbox(
            "Room Type Reserved",
            [
                "Room_Type 1", "Room_Type 2", "Room_Type 3",
                "Room_Type 4", "Room_Type 5", "Room_Type 6",
                "Room_Type 7"
            ]
        )
        market_segment = st.selectbox(
            "Market Segment",
            ["Online", "Offline", "Corporate", "Complementary", "Aviation"]
        )
        repeated_guest = st.selectbox(
            "Repeated Guest",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )
        parking = st.number_input("Required Car Parking Spaces", 0, 10, 0)

    with c3:
        previous_cancellations = st.number_input(
            "Previous Cancellations", 0, 100, 0
        )
        previous_not_cancelled = st.number_input(
            "Previous Bookings Not Cancelled", 0, 100, 0
        )
        avg_price = st.number_input(
            "Average Price per Room", 0.0, 10000.0, 100.0, step=1.0
        )
        special_requests = st.number_input(
            "Number of Special Requests", 0, 20, 0
        )

    submitted = st.form_submit_button(
        "🔮 Predict Cancellation",
        use_container_width=True
    )

# ============================================================
# PREDICTION
# ============================================================
if submitted:
    # Build columns with EXACT names and order used in notebook.
    input_df = pd.DataFrame([{
        "no_of_adults": no_of_adults,
        "no_of_children": no_of_children,
        "no_of_weekend_nights": weekend_nights,
        "no_of_week_nights": week_nights,
        "type_of_meal_plan": MEAL_MAPPING[meal],
        "required_car_parking_space": parking,
        "room_type_reserved": ROOM_MAPPING[room_type],
        "lead_time": lead_time,
        "market_segment_type": MARKET_MAPPING[market_segment],
        "repeated_guest": repeated_guest,
        "no_of_previous_cancellations": previous_cancellations,
        "no_of_previous_bookings_not_canceled": previous_not_cancelled,
        "avg_price_per_room": avg_price,
        "no_of_special_requests": special_requests
    }], columns=FEATURES)

    # Apply the same StandardScaler transformation used in training.
    # Cast to float first so scaled values (e.g. 0.37) are never truncated to ints.
    input_df = input_df.astype(float)
    raw_values = input_df.copy()
    input_df[["lead_time", "avg_price_per_room"]] = scaler.transform(
        input_df[["lead_time", "avg_price_per_room"]]
    )

    try:
        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("📊 Prediction Result")

        # Notebook LabelEncoder mapping:
        # Canceled = 0, Not_Canceled = 1
        if str(prediction) == "0":
            result_label = "CANCELLED"
            st.error("❌ Booking is predicted to be CANCELLED")
        elif str(prediction) == "1":
            result_label = "NOT CANCELLED"
            st.success("✅ Booking is predicted to be NOT CANCELLED")
        else:
            result_label = str(prediction)
            st.warning(f"Model returned an unexpected class: {prediction}")

        # Show the probability belonging to the predicted class.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            class_probabilities = {
                str(cls): float(prob)
                for cls, prob in zip(model.classes_, probabilities)
            }

            predicted_probability = class_probabilities.get(str(prediction))
            if predicted_probability is not None:
                st.metric(
                    "Prediction Confidence",
                    f"{predicted_probability * 100:.2f}%"
                )

            st.write("**Class-wise probabilities:**")
            for cls, prob in class_probabilities.items():
                label = "Cancelled" if cls == "0" else (
                    "Not Cancelled" if cls == "1" else f"Class {cls}"
                )
                st.write(f"{label}: {prob * 100:.2f}%")

        with st.expander("View values sent to the model"):
            st.write("**Raw values entered:**")
            st.dataframe(raw_values, use_container_width=True)
            st.write("**Values actually sent to the model (lead_time & price scaled):**")
            st.dataframe(input_df, use_container_width=True)
            st.write(
                f"Scaler: lead_time mean={scaler.mean_[0]:.2f}, std={scaler.scale_[0]:.2f} | "
                f"price mean={scaler.mean_[1]:.2f}, std={scaler.scale_[1]:.2f}"
            )

        st.caption(
            "Note: Confidence is the model's estimated class probability; "
            "it is not a guarantee that the booking will be cancelled or retained."
        )

    except Exception as e:
        st.error("Prediction complete nahi ho payi. Error details:")
        st.exception(e)
        st.info(
            "Check karein ki random_forest_model.joblib isi notebook ke "
            "trained model se bana hai aur usmein exactly ye 14 features hain."
        )
