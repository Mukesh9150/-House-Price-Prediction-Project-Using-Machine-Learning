
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# --------------------------------
# 2. Load ML Model and Dataset
# --------------------------------

@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data.csv")


try:
    model = load_model()
    df = load_data()

except FileNotFoundError:
    st.error(
        "Please keep data.csv and "
        "house_price_model.pkl in the project folder."
    )
    st.stop()


# --------------------------------
# 3. Application Title
# --------------------------------

st.title("🏠 House Price Prediction System")

st.write(
    "Predict house prices using Machine Learning "
    "with Random Forest Regression."
)

st.divider()

# --------------------------------
# 4. User Input Form
# --------------------------------

st.subheader("Enter House Details")

col1, col2 = st.columns(2)

with st.form("house_prediction_form"):

    with col1:

        st.subheader("Property Details")

        bedrooms = st.number_input(
            "Number of Bedrooms",
            min_value=1,
            max_value=20,
            value=3
        )

        bathrooms = st.number_input(
            "Number of Bathrooms",
            min_value=0.5,
            max_value=20.0,
            value=2.0,
            step=0.5
        )

        sqft_living = st.number_input(
            "Living Area (sqft)",
            min_value=100,
            value=1800
        )

        sqft_lot = st.number_input(
            "Land Area (sqft)",
            min_value=100,
            value=5000
        )

        floors = st.number_input(
            "Number of Floors",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.5
        )

        sqft_above = st.number_input(
            "Above Ground Area (sqft)",
            min_value=0,
            value=1800
        )

        sqft_basement = st.number_input(
            "Basement Area (sqft)",
            min_value=0,
            value=0
        )

    with col2:

        st.subheader("Location & Condition")

        cities = sorted(
            df["city"].dropna().unique().tolist()
        )

        zip_codes = sorted(
            df["statezip"].dropna().unique().tolist()
        )

        city = st.selectbox(
            "Select City",
            cities
        )

        statezip = st.selectbox(
            "Select State ZIP",
            zip_codes
        )

        waterfront = st.selectbox(
            "Waterfront",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        view = st.number_input(
            "View Rating",
            min_value=0,
            max_value=5,
            value=0
        )

        condition = st.number_input(
            "House Condition",
            min_value=1,
            max_value=5,
            value=3
        )

        yr_built = st.number_input(
            "Year Built",
            min_value=1800,
            max_value=2026,
            value=2005
        )

        renovated = st.selectbox(
            "Renovated?",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    st.divider()

    st.subheader("Sale Details")

    sale_year = st.number_input(
        "Sale Year",
        min_value=1900,
        max_value=2026,
        value=2014
    )

    sale_month = st.number_input(
        "Sale Month",
        min_value=1,
        max_value=12,
        value=5
    )

    predict_button = st.form_submit_button(
        "Predict House Price",
        use_container_width=True
    )


# --------------------------------
# 5. Machine Learning Prediction
# --------------------------------

if predict_button:

    house_age = sale_year - yr_built

    if house_age < 0:
        st.error("Year built cannot be after the sale year.")

    elif sqft_above + sqft_basement != sqft_living:
        st.error(
            "Above-ground area + basement area "
            "should equal living area."
        )

    else:

        input_data = pd.DataFrame([{

            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft_living": sqft_living,
            "sqft_lot": sqft_lot,
            "floors": floors,
            "waterfront": waterfront,
            "view": view,
            "condition": condition,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "yr_built": yr_built,
            "city": city,
            "statezip": statezip,
            "sale_year": sale_year,
            "sale_month": sale_month,
            "house_age": house_age,
            "renovated": renovated

        }])

        try:

            prediction = model.predict(input_data)[0]

            st.success("House Price Prediction Completed!")

            st.metric(
                label="Estimated House Price",
                value=f"${prediction:,.2f}"
            )

            st.info(
                "This prediction is an estimate based "
                "on the historical training dataset."
            )

            st.subheader("House Details")

            st.dataframe(
                input_data,
                use_container_width=True
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")
