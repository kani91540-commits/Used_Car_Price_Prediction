
import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Used Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# -------------------------------
# LOAD FILES
# -------------------------------

@st.cache_resource
def load_model():
    return joblib.load("used_car_price_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("car_data.csv")

@st.cache_data
def load_results():
    return pd.read_csv("model_comparison.csv")

data = load_data()
model = load_model()
results = load_results()

# Get exact model feature names
feature_columns = list(model.feature_names_in_)

# Check required columns
missing_columns = [
    col for col in feature_columns if col not in data.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()

# Find actual best model
if "R2 Score" in results.columns:
    best_model_name = results.loc[
        results["R2 Score"].idxmax(), "Model"
    ]
else:
    best_model_name = "Trained Regression Model"

# -------------------------------
# SIDEBAR NAVIGATION
# -------------------------------

st.sidebar.title("🚗 Car Price AI")
st.sidebar.write("Used Car Price Prediction System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Data Analysis",
        "Model Performance",
        "Price Prediction",
        "Key Insights"
    ]
)

# -------------------------------
# OVERVIEW
# -------------------------------

if page == "Overview":

    st.title("🚗 Used Car Price Prediction")
    st.write("Machine Learning Based Used Car Price Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Cars", f"{len(data):,}")
    col2.metric("Total Features", len(data.columns))
    col3.metric("Best Model", best_model_name)

    st.subheader("Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)

    st.subheader("Model Comparison")
    st.dataframe(results, use_container_width=True)

# -------------------------------
# DATA ANALYSIS
# -------------------------------

elif page == "Data Analysis":

    st.title("📊 Data Analysis")

    st.subheader("Selling Price Distribution")

    st.bar_chart(
        data["selling_price"].value_counts().sort_index()
    )

    st.subheader("Average Price by Fuel Type")

    fuel_prices = data.groupby("fuel")[
        "selling_price"
    ].mean().sort_values(ascending=False)

    st.bar_chart(fuel_prices)

    st.subheader("Average Price by Transmission")

    transmission_prices = data.groupby("transmission")[
        "selling_price"
    ].mean()

    st.bar_chart(transmission_prices)

# -------------------------------
# MODEL PERFORMANCE
# -------------------------------

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    st.subheader("Algorithm Comparison")

    st.dataframe(results, use_container_width=True)

    if "R2 Score" in results.columns:

        st.subheader("R² Score Comparison")

        chart_data = results.set_index("Model")[["R2 Score"]]

        st.bar_chart(chart_data)

    st.success(f"Best Model: {best_model_name}")

# -------------------------------
# PRICE PREDICTION
# -------------------------------

elif page == "Price Prediction":

    st.title("💰 Used Car Price Prediction")

    st.write(
        "Enter the vehicle details below to estimate its selling price."
    )

    st.info(
        "Select or enter values for all 19 features used during training."
    )

    input_values = {}

    with st.form("car_prediction_form"):

        st.subheader("Enter Car Specifications")

        # Create two columns for the form
        col1, col2 = st.columns(2)

        for i, feature in enumerate(feature_columns):

            source = data[feature].dropna()

            if source.empty:
                st.error(f"No available values for {feature}")
                st.stop()

            with col1 if i % 2 == 0 else col2:

                # Numerical feature
                if pd.api.types.is_numeric_dtype(data[feature]):

                    minimum = float(source.min())
                    maximum = float(source.max())
                    default = float(source.median())

                    value = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=default,
                        key=f"input_{feature}"
                    )

                    # Preserve integer columns
                    if pd.api.types.is_integer_dtype(data[feature]):
                        value = int(value)

                # Categorical feature
                else:

                    options = sorted(
                        source.astype(str).unique().tolist()
                    )

                    value = st.selectbox(
                        feature,
                        options,
                        key=f"input_{feature}"
                    )

                input_values[feature] = value

        submitted = st.form_submit_button(
            "🔍 Predict Used Car Price",
            use_container_width=True
        )

    if submitted:

        # Create input in exact training feature order
        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        try:

            prediction = model.predict(input_df)[0]

            st.divider()

            st.subheader("Predicted Selling Price")

            st.metric(
                "Estimated Car Price",
                f"₹ {prediction:,.0f}"
            )

            st.success("Price prediction completed successfully!")

            st.caption(
                "This is a machine learning estimate, not a guaranteed market price."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")

# -------------------------------
# KEY INSIGHTS
# -------------------------------

elif page == "Key Insights":

    st.title("📌 Key Insights")

    st.metric("Total Vehicles", len(data))

    st.metric(
        "Average Selling Price",
        f"₹ {data['selling_price'].mean():,.0f}"
    )

    st.metric(
        "Highest Selling Price",
        f"₹ {data['selling_price'].max():,.0f}"
    )

    st.metric(
        "Lowest Selling Price",
        f"₹ {data['selling_price'].min():,.0f}"
    )

    st.subheader("Most Common Car Brands")

    st.bar_chart(data["make"].value_counts().head(10))

    st.subheader("Fuel Type Distribution")

    st.bar_chart(data["fuel"].value_counts())

