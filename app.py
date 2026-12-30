
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AutoVision | Vehicle Intelligence",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "car details v4.csv"
MODEL_FILE = BASE_DIR / "used_car_price_model.pkl"
COMPARISON_FILE = BASE_DIR / "model_comparison.csv"

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #F7F9FC;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    .main-header {
        background: white;
        padding: 24px 30px;
        border: 1px solid #E5EAF2;
        border-radius: 16px;
        margin-bottom: 24px;
    }

    .brand-name {
        font-size: 28px;
        font-weight: 800;
        color: #155EEF;
        letter-spacing: -1px;
    }

    .header-subtitle {
        color: #667085;
        font-size: 13px;
        margin-top: 5px;
    }

    .section-title {
        color: #172B4D;
        font-size: 23px;
        font-weight: 750;
        margin-top: 12px;
        margin-bottom: 5px;
    }

    .section-subtitle {
        color: #667085;
        font-size: 13px;
        margin-bottom: 22px;
    }

    .metric-card {
        background: white;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 20px;
        min-height: 115px;
    }

    .metric-label {
        color: #667085;
        font-size: 13px;
        font-weight: 500;
    }

    .metric-value {
        color: #172B4D;
        font-size: 26px;
        font-weight: 750;
        margin-top: 10px;
    }

    .metric-note {
        color: #12B76A;
        font-size: 11px;
        margin-top: 4px;
    }

    .panel {
        background: white;
        border: 1px solid #E5EAF2;
        border-radius: 14px;
        padding: 20px;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5EAF2;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #667085;
    }

    .stButton > button {
        background-color: #155EEF;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #004EEB;
        color: white;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label {
        font-weight: 600;
        color: #344054;
    }

    h1, h2, h3 {
        color: #172B4D;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)

    # Remove extra spaces from column names
    data.columns = data.columns.astype(str).str.strip()

    # Standardize dataset column names
    rename_columns = {
        "Make": "make",
        "Model": "model",
        "Price": "selling_price",
        "Year": "year",
        "Kilometer": "km_driven",
        "Fuel Type": "fuel",
        "Transmission": "transmission",
        "Location": "location",
        "Color": "color",
        "Owner": "owner",
        "Seller Type": "seller_type",
        "Engine": "engine",
        "Max Power": "max_power",
        "Max Torque": "max_torque",
        "Drivetrain": "drivetrain",
        "Length": "length",
        "Width": "width",
        "Height": "height",
        "Seating Capacity": "seating_capacity",
        "Fuel Tank Capacity": "fuel_tank_capacity"
    }

    data = data.rename(columns=rename_columns)

    if "selling_price" not in data.columns:
        raise ValueError(
            "Price column not found. Check that your CSV contains Price."
        )

    # Convert price to numeric
    data["selling_price"] = pd.to_numeric(
        data["selling_price"].astype(str).str.replace(",", "", regex=False),
        errors="coerce"
    )

    # Clean numeric fields for dashboard analysis
    numeric_columns = [
        "year",
        "km_driven",
        "engine",
        "max_power",
        "length",
        "width",
        "height",
        "seating_capacity",
        "fuel_tank_capacity"
    ]

    for col in numeric_columns:
        if col in data.columns:
            extracted = (
                data[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.extract(r"([-+]?\d*\.?\d+)", expand=False)
            )
            data[col] = pd.to_numeric(extracted, errors="coerce")

    data = data.dropna(subset=["selling_price"])
    data = data[data["selling_price"] > 0]

    return data


@st.cache_resource
def load_model():
    if MODEL_FILE.exists():
        return joblib.load(MODEL_FILE)
    return None


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset loading error: {error}")
    st.stop()

try:
    model = load_model()
except Exception as error:
    st.error(f"Model loading error: {error}")
    st.info(
        "Check that the saved model was created with a compatible "
        "Python, NumPy and scikit-learn environment."
    )
    st.stop()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def format_inr(value):
    if pd.isna(value):
        return "N/A"
    return "₹" + format(float(value), ",.0f")


def section_heading(title, subtitle):
    st.markdown(
        f'<div class="section-title">{title}</div>'
        f'<div class="section-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def safe_unique(column):
    if column not in df.columns:
        return ["Not available"]

    values = df[column].dropna().astype(str).unique().tolist()
    values = sorted(values)

    return values if values else ["Not available"]


def chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Inter", color="#344054"),
        margin=dict(l=20, r=20, t=45, b=20),
        legend_title_text=""
    )

    fig.update_xaxes(
        showgrid=False,
        linecolor="#E5EAF2"
    )

    fig.update_yaxes(
        gridcolor="#EEF2F6",
        zeroline=False
    )

    return fig


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="main-header">
    <div class="brand-name">AutoVision</div>
    <div class="header-subtitle">
        Vehicle Intelligence Platform · Used Car Market Analytics
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# NAVIGATION
# =========================================================

pages = [
    "Overview",
    "Market Intelligence",
    "Vehicle Explorer",
    "Model Laboratory",
    "Price Studio",
    "Insights & Reports"
]

selected_page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()


# =========================================================
# GLOBAL FILTERS
# =========================================================

with st.expander("Dashboard Filters", expanded=False):

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:
        fuel_options = ["All"] + safe_unique("fuel")
        selected_fuel = st.selectbox(
            "Fuel Type",
            fuel_options
        )

    with filter_col2:
        transmission_options = ["All"] + safe_unique("transmission")
        selected_transmission = st.selectbox(
            "Transmission",
            transmission_options
        )

    with filter_col3:
        make_options = ["All"] + safe_unique("make")
        selected_make = st.selectbox(
            "Brand",
            make_options
        )


filtered_df = df.copy()

if selected_fuel != "All":
    filtered_df = filtered_df[
        filtered_df["fuel"].astype(str) == selected_fuel
    ]

if selected_transmission != "All":
    filtered_df = filtered_df[
        filtered_df["transmission"].astype(str) == selected_transmission
    ]

if selected_make != "All":
    filtered_df = filtered_df[
        filtered_df["make"].astype(str) == selected_make
    ]

if filtered_df.empty:
    st.warning("No vehicles match the selected filters.")
    st.stop()


# =========================================================
# PAGE 1: OVERVIEW
# =========================================================

if selected_page == "Overview":

    section_heading(
        "Market Overview",
        "A complete snapshot of the used car market."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Vehicles",
            f"{len(filtered_df):,}",
            "Vehicles in selected data"
        )

    with col2:
        metric_card(
            "Average Price",
            format_inr(filtered_df["selling_price"].mean()),
            "Average listed price"
        )

    with col3:
        metric_card(
            "Minimum Price",
            format_inr(filtered_df["selling_price"].min()),
            "Lowest listed price"
        )

    with col4:
        metric_card(
            "Maximum Price",
            format_inr(filtered_df["selling_price"].max()),
            "Highest listed price"
        )

    st.write("")

    left, right = st.columns(2)

    with left:
        st.markdown("### Price Distribution")

        fig = px.histogram(
            filtered_df,
            x="selling_price",
            nbins=30,
            color_discrete_sequence=["#155EEF"],
            labels={"selling_price": "Price (₹)"}
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:
        st.markdown("### Vehicles by Fuel Type")

        if "fuel" in filtered_df.columns:
            fuel_data = (
                filtered_df["fuel"]
                .fillna("Unknown")
                .value_counts()
                .reset_index()
            )

            fuel_data.columns = ["Fuel Type", "Count"]

            fig = px.pie(
                fuel_data,
                names="Fuel Type",
                values="Count",
                hole=0.55,
                color_discrete_sequence=px.colors.sequential.Blues_r
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    st.markdown("### Average Price by Brand")

    if "make" in filtered_df.columns:
        brand_prices = (
            filtered_df.groupby("make")["selling_price"]
            .mean()
            .sort_values(ascending=False)
            .head(12)
            .reset_index()
        )

        fig = px.bar(
            brand_prices,
            x="make",
            y="selling_price",
            color="selling_price",
            color_continuous_scale="Blues",
            labels={
                "make": "Brand",
                "selling_price": "Average Price (₹)"
            }
        )

        st.plotly_chart(
            chart_layout(fig, 400),
            use_container_width=True
        )

    st.markdown("### Recent Dataset Records")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# PAGE 2: MARKET INTELLIGENCE
# =========================================================

elif selected_page == "Market Intelligence":

    section_heading(
        "Market Intelligence",
        "Explore price patterns and vehicle characteristics."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Price by Transmission")

        if "transmission" in filtered_df.columns:
            fig = px.box(
                filtered_df,
                x="transmission",
                y="selling_price",
                color="transmission",
                labels={
                    "transmission": "Transmission",
                    "selling_price": "Price (₹)"
                }
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    with col2:
        st.markdown("### Price by Vehicle Age")

        if "year" in filtered_df.columns:
            year_data = filtered_df.dropna(subset=["year"]).copy()
            year_data["Vehicle Age"] = (
                pd.Timestamp.now().year - year_data["year"]
            )

            age_data = (
                year_data.groupby("Vehicle Age")["selling_price"]
                .mean()
                .reset_index()
            )

            fig = px.line(
                age_data,
                x="Vehicle Age",
                y="selling_price",
                markers=True,
                color_discrete_sequence=["#155EEF"],
                labels={
                    "Vehicle Age": "Vehicle Age (Years)",
                    "selling_price": "Average Price (₹)"
                }
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    st.markdown("### Kilometer vs Price")

    if "km_driven" in filtered_df.columns:
        scatter_data = filtered_df.dropna(
            subset=["km_driven", "selling_price"]
        )

        fig = px.scatter(
            scatter_data,
            x="km_driven",
            y="selling_price",
            color="fuel" if "fuel" in scatter_data.columns else None,
            opacity=0.65,
            labels={
                "km_driven": "Kilometers Driven",
                "selling_price": "Price (₹)"
            }
        )

        st.plotly_chart(
            chart_layout(fig, 420),
            use_container_width=True
        )

    st.markdown("### Vehicle Statistics")

    st.dataframe(
        filtered_df.describe(include="all").T,
        use_container_width=True
    )


# =========================================================
# PAGE 3: VEHICLE EXPLORER
# =========================================================

elif selected_page == "Vehicle Explorer":

    section_heading(
        "Vehicle Explorer",
        "Search and compare vehicles from the dataset."
    )

    search_col1, search_col2 = st.columns(2)

    with search_col1:
        search_text = st.text_input(
            "Search brand or model",
            placeholder="Enter a vehicle name..."
        )

    with search_col2:
        sort_option = st.selectbox(
            "Sort vehicles by",
            [
                "Price: Low to High",
                "Price: High to Low",
                "Year: Newest First",
                "Kilometers: Lowest First"
            ]
        )

    vehicle_data = filtered_df.copy()

    if search_text:
        mask = (
            vehicle_data["make"].astype(str).str.contains(
                search_text, case=False, na=False
            )
            |
            vehicle_data["model"].astype(str).str.contains(
                search_text, case=False, na=False
            )
        )

        vehicle_data = vehicle_data[mask]

    if sort_option == "Price: Low to High":
        vehicle_data = vehicle_data.sort_values(
            "selling_price", ascending=True
        )

    elif sort_option == "Price: High to Low":
        vehicle_data = vehicle_data.sort_values(
            "selling_price", ascending=False
        )

    elif sort_option == "Year: Newest First":
        vehicle_data = vehicle_data.sort_values(
            "year", ascending=False
        )

    elif sort_option == "Kilometers: Lowest First":
        vehicle_data = vehicle_data.sort_values(
            "km_driven", ascending=True
        )

    st.write(f"**{len(vehicle_data):,} vehicles found**")

    display_data = vehicle_data.copy()

    display_data["selling_price"] = display_data[
        "selling_price"
    ].apply(format_inr)

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Vehicle Data",
        data=vehicle_data.to_csv(index=False).encode("utf-8"),
        file_name="autovision_vehicle_data.csv",
        mime="text/csv"
    )


# =========================================================
# PAGE 4: MODEL LABORATORY
# =========================================================

elif selected_page == "Model Laboratory":

    section_heading(
        "Model Laboratory",
        "Evaluate the machine learning model and its performance."
    )

    if model is None:
        st.warning(
            "The trained model file was not found. "
            "Add used_car_price_model.pkl to the project folder."
        )

    else:
        st.success("Saved machine learning model loaded successfully.")

        if hasattr(model, "feature_names_in_"):
            expected_features = list(model.feature_names_in_)

            st.markdown("### Model Input Features")

            st.write(
                f"The saved model expects **{len(expected_features)} features**."
            )

            st.dataframe(
                pd.DataFrame({
                    "Expected Feature": expected_features
                }),
                use_container_width=True,
                hide_index=True
            )

        if hasattr(model, "named_steps"):
            st.markdown("### Pipeline Information")

            for step_name, step_object in model.named_steps.items():
                st.write(f"**{step_name}**: {type(step_object).__name__}")

    st.markdown("### Model Comparison")

    if COMPARISON_FILE.exists():

        comparison = pd.read_csv(COMPARISON_FILE)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        score_column = next(
            (
                col for col in comparison.columns
                if col.lower().replace(" ", "").replace("²", "2")
                in ["r2", "r2score", "r2_score"]
            ),
            None
        )

        model_column = next(
            (
                col for col in comparison.columns
                if col.lower() in ["model", "algorithm", "model name"]
            ),
            None
        )

        if score_column and model_column:

            fig = px.bar(
                comparison,
                x=model_column,
                y=score_column,
                color=score_column,
                color_continuous_scale="Blues",
                labels={
                    model_column: "Algorithm",
                    score_column: "R² Score"
                }
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

    else:
        st.info(
            "model_comparison.csv was not found. "
            "Add this file if you want to display model comparison results."
        )


# =========================================================
# PAGE 5: PRICE STUDIO
# =========================================================

elif selected_page == "Price Studio":

    section_heading(
        "Price Studio",
        "Estimate a vehicle's price using your trained ML model."
    )

    if model is None:
        st.error(
            "Model file not found. Please add "
            "used_car_price_model.pkl to the project folder."
        )

    else:

        # The saved model expects these exact feature names.
        # These map the standardized dataset columns to the
        # names used when the model was trained.

        feature_mapping = {
            "make": "make",
            "model": "model",
            "year": "year",
            "km_driven": "km_driven",
            "fuel": "fuel",
            "transmission": "transmission",
            "location": "location",
            "color": "Color",
            "owner": "Owner",
            "seller_type": "Seller Type",
            "engine": "Engine",
            "max_power": "Max Power",
            "max_torque": "Max Torque",
            "drivetrain": "Drivetrain",
            "length": "Length",
            "width": "Width",
            "height": "Height",
            "seating_capacity": "Seating Capacity",
            "fuel_tank_capacity": "Fuel Tank Capacity"
        }

        if not hasattr(model, "feature_names_in_"):
            st.error(
                "Your saved model does not expose feature_names_in_. "
                "Please retrain and save the complete model pipeline "
                "with its input columns."
            )
            st.stop()

        expected_features = list(model.feature_names_in_)

        # Build mapping in the exact order expected by the model.
        reverse_mapping = {
            model_name: dataset_name
            for dataset_name, model_name in feature_mapping.items()
        }

        missing_features = [
            feature for feature in expected_features
            if feature not in reverse_mapping
            or reverse_mapping[feature] not in df.columns
        ]

        if missing_features:
            st.error(
                f"Dataset is missing these model inputs: {missing_features}"
            )
            st.stop()

        st.success(
            f"Model ready · {len(expected_features)} input features matched"
        )

        st.markdown("### Enter Vehicle Details")

        # These features are numeric after dataset cleaning.
        numeric_features = {
            "year",
            "km_driven",
            "Engine",
            "Max Power",
            "Length",
            "Width",
            "Height",
            "Seating Capacity",
            "Fuel Tank Capacity"
        }

        categorical_features = {
            "make",
            "model",
            "fuel",
            "transmission",
            "location",
            "Color",
            "Owner",
            "Seller Type",
            "Max Torque",
            "Drivetrain"
        }

        # Create a form for vehicle information.
        with st.form("price_prediction_form"):

            input_values = {}

            form_columns = st.columns(2)

            for index, feature in enumerate(expected_features):

                dataset_column = reverse_mapping[feature]

                with form_columns[index % 2]:

                    if feature in numeric_features:

                        numeric_values = pd.to_numeric(
                            df[dataset_column],
                            errors="coerce"
                        ).dropna()

                        if len(numeric_values) == 0:
                            default_value = 0.0
                            minimum_value = 0.0
                            maximum_value = 1000000.0
                        else:
                            default_value = float(numeric_values.median())
                            minimum_value = float(numeric_values.min())
                            maximum_value = float(numeric_values.max())

                        # Make the number input usable even when all
                        # available values are identical.
                        if minimum_value == maximum_value:
                            maximum_value = minimum_value + 1

                        input_values[feature] = st.number_input(
                            feature.replace("_", " ").title(),
                            min_value=float(minimum_value),
                            max_value=float(maximum_value),
                            value=float(default_value)
                        )

                    else:

                        options = safe_unique(dataset_column)

                        input_values[feature] = st.selectbox(
                            feature.replace("_", " ").title(),
                            options
                        )

            predict_button = st.form_submit_button(
                "Predict Vehicle Price",
                use_container_width=True
            )

        if predict_button:

            try:
                # Build the model input using the exact feature names
                # and exact order expected by the saved model.
                input_df = pd.DataFrame(
                    [input_values],
                    columns=expected_features
                )

                # Predict
                prediction = model.predict(input_df)

                predicted_price = float(np.asarray(prediction).ravel()[0])

                st.divider()

                st.markdown("### Estimated Vehicle Price")

                st.markdown(
                    f"""
                    <div style="
                        background:white;
                        border:1px solid #D6E4FF;
                        border-radius:16px;
                        padding:30px;
                        text-align:center;
                    ">
                        <div style="
                            color:#667085;
                            font-size:14px;
                        ">
                            Predicted Selling Price
                        </div>
                        <div style="
                            color:#155EEF;
                            font-size:40px;
                            font-weight:800;
                            margin-top:10px;
                        ">
                            {format_inr(predicted_price)}
                        </div>
                        <div style="
                            color:#667085;
                            font-size:12px;
                            margin-top:8px;
                        ">
                            Estimated value from the trained machine learning model
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(
                    "This is a model-based estimate, not a guaranteed "
                    "market selling price."
                )

                st.markdown("### Submitted Vehicle Details")

                st.dataframe(
                    input_df.T.rename(columns={0: "Selected Value"}),
                    use_container_width=True
                )

            except Exception as error:

                st.error(f"Prediction failed: {error}")

                st.info(
                    "Check whether the saved model was trained with the "
                    "same feature names, data types and preprocessing "
                    "used in this dashboard."
                )


# =========================================================
# PAGE 6: INSIGHTS AND REPORTS
# =========================================================

elif selected_page == "Insights & Reports":

    section_heading(
        "Insights & Reports",
        "Key information and downloadable reports from your dataset."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Dataset Information")

        st.write(f"**Total Records:** {len(df):,}")
        st.write(f"**Total Features:** {len(df.columns)}")
        st.write(
            f"**Missing Values:** {int(df.isnull().sum().sum()):,}"
        )
        st.write(
            f"**Average Vehicle Price:** "
            f"{format_inr(df['selling_price'].mean())}"
        )

    with col2:

        st.markdown("### Data Quality")

        missing_data = (
            df.isnull()
            .sum()
            .reset_index()
        )

        missing_data.columns = ["Column", "Missing Values"]

        missing_data = missing_data[
            missing_data["Missing Values"] > 0
        ]

        if not missing_data.empty:

            fig = px.bar(
                missing_data,
                x="Column",
                y="Missing Values",
                color="Missing Values",
                color_continuous_scale="Blues"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        else:
            st.success("No missing values found.")

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Dataset Summary")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )

    st.download_button(
        "Download Complete Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="autovision_complete_dataset.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Filtered Dataset",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="autovision_filtered_dataset.csv",
        mime="text/csv"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#98A2B3;
    font-size:12px;
    padding:15px;
">
    AutoVision · Vehicle Intelligence Platform<br>
    Machine Learning Based Used Car Price Prediction
</div>
""", unsafe_allow_html=True)
