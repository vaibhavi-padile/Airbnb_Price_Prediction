import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Airbnb Price Predictor",
    page_icon="🏡",
    layout="wide"
)

# ------------------ Load Model ------------------
@st.cache_resource
def load_model():
    return joblib.load("model/price_model.pkl")

model = load_model()

# ------------------ Sidebar ------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Price Prediction", "Feature Importance"]
)

# ------------------ Overview ------------------
if page == "Overview":
    st.title("🏡 Airbnb Price Prediction App")
    st.markdown(
        """
        End-to-end ML product that predicts Airbnb listing prices using
        location, availability, demand signals, and host metrics.
        
        **Stack:** Pandas · Scikit-learn · Streamlit  
        **Model:** Random Forest Regressor (log-transformed target)
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Type", "Random Forest")
    col2.metric("R² Score", "0.995")
    col3.metric("Status", "Production Ready")

# ------------------ Price Prediction ------------------
elif page == "Price Prediction":
    st.title("💰 Predict Airbnb Price")

    col1, col2 = st.columns(2)

    with col1:
        lat = st.number_input("Latitude", value=40.7, format="%.4f")
        long = st.number_input("Longitude", value=-73.9, format="%.4f")
        availability = st.slider("Availability (days/year)", 0, 365, 180)
        min_nights = st.number_input("Minimum Nights", 1, 60, 2)

    with col2:
        service_fee = st.number_input("Service Fee", 0.0, 500.0, 50.0)
        reviews_pm = st.number_input("Reviews per Month", 0.0, 20.0, 1.5)
        review_rate = st.slider("Review Rating", 0.0, 5.0, 4.5)
        host_listings = st.number_input("Host Listings Count", 1, 100, 1)

    if st.button("Predict Price 🚀"):
        input_df = pd.DataFrame([{
            "lat": lat,
            "long": long,
            "availability_365": availability,
            "reviews_per_month": reviews_pm,
            "minimum_nights": min_nights,
            "service_fee": service_fee,
            "review_rate_number": review_rate,
            "calculated_host_listings_count": host_listings
        }])

        prediction = model.predict(input_df)[0]
        final_price = np.expm1(prediction)  # reverse log transform

        st.success(f"💵 Estimated Price: ${round(final_price, 2)}")

# ------------------ Feature Importance ------------------
else:
    st.title("📌 Feature Importance")

    features = [
        "lat",
        "long",
        "availability_365",
        "reviews_per_month",
        "minimum_nights",
        "service_fee",
        "review_rate_number",
        "calculated_host_listings_count"
    ]

    importance = model.feature_importances_

    imp_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False)

    st.bar_chart(imp_df.set_index("Feature"))
