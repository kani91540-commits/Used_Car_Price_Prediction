
# ============================================================
# AUTOVISION PREMIUM
# Used Car Price Prediction & Automotive Market Intelligence
# ============================================================

# 1. IMPORT LIBRARIES

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AutoVision | Smart Car Analytics",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 3. PREMIUM WHITE UI CSS
# ============================================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #FFFFFF;
    color: #263449;
    font-family: 'Segoe UI', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding: 1.5rem 2.5rem 3rem 2.5rem;
}

/* Header */

.top-logo {
    color: #173A70;
    font-size: 29px;
    font-weight: 850;
    letter-spacing: -1px;
}

.top-caption {
    color: #8793A5;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

/* Hero */

.hero-panel {
    background: linear-gradient(115deg, #EAF2FF, #FFFFFF 75%);
    border: 1px solid #E3EAF4;
    border-radius: 22px;
    padding: 38px;
    margin: 20px 0 25px 0;
}

.hero-tag {
    color: #2563EB;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.hero-title {
    color: #173A70;
    font-size: 38px;
    font-weight: 850;
    line-height: 1.2;
    margin: 15px 0;
}

.hero-description {
    color: #69788C;
    font-size: 15px;
    line-height: 1.8;
    max-width: 700px;
}

/* Section headings */

.section-title {
    color: #173A70;
    font-size: 23px;
    font-weight: 750;
    margin-top: 28px;
    margin-bottom: 17px;
}

/* KPI cards */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E4EAF2;
    border-radius: 16px;
    padding: 21px;
    min-height: 120px;
    box-shadow: 0 4px 16px rgba(25,55,95,.05);
}

.metric-label {
    color: #7B8798;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .5px;
}

.metric-value {
    color: #173A70;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
    overflow-wrap: anywhere;
}

/* Brand cards */

.brand-card {
    background: #FFFFFF;
    border: 1px solid #E2E7EF;
    border-radius: 15px;
    padding: 18px 8px;
    text-align: center;
    min-height: 100px;
    box-shadow: 0 3px 12px rgba(25,55,95,.04);
}

.brand-icon {
    font-size: 27px;
    margin-bottom: 7px;
}

.brand-name {
    color: #344256;
    font-weight: 700;
    font-size: 14px;
}

.brand-count {
    color: #8793A3;
    font-size: 11px;
    margin-top: 5px;
}

/* Plotly chart containers */

div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E7ECF2;
    border-radius: 16px;
    padding: 10px;
    box-shadow: 0 4px 15px rgba(25,55,95,.04);
}

/* Dataframes */

div[data-testid="stDataFrame"] {
    border: 1px solid #E7ECF2;
    border-radius: 13px;
    overflow: hidden;
}

/* Buttons */

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    background: #2563EB;
    color: #FFFFFF;
    border: 1px solid #2563EB;
    border-radius: 10px;
    font-weight: 650;
    min-height: 42px;
}

.stButton button:hover,
.stDownloadButton button:hover,
.stFormSubmitButton button:hover {
    background: #174EA6;
    color: #FFFFFF;
    border-color: #174EA6;
}

/* Inputs */

div[data-baseweb="select"] > div {
    border-radius: 10px;
}

div[data-testid="stTextInput"] input {
    border-radius: 10px;
}

/* Navigation */

div[role="radiogroup"] {
    gap: 8px;
}

div[role="radiogroup"] label {
    font-weight: 650;
    color: #344256;
}

/* Divider */

hr {
    border-color: #E9EDF2;
}

/* Alerts */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. FILE LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent


def find_file(possible_names):

    for filename in possible_names:

        path = BASE_DIR / filename

        if path.exists():
            return path

    return None


DATA_FILE = find_file([
    "car_data.csv",
    "car_details_v4.csv",
    "car details v4.csv",
    "cleaned_car_data.csv"
])

MODEL_FILE = find_file([
    "used_car_price_model.pkl",
    "best_car_model.pkl",
    "car_price_model.pkl"
])

RESULT_FILE = find_file([
    "model_comparison.csv",
    "model_results.csv",
    "results.csv"
])


if DATA_FILE is None:
    st.error(
        "Dataset file not found. Add your cleaned car CSV "
        "to the same folder as app.py."
    )
    st.stop()

if MODEL_FILE is None:
    st.error(
        "Trained model file not found. Add "
        "used_car_price_model.pkl to your project folder."
    )
    st.stop()


@st.cache_data
def load_dataset(path):

    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()

    return df


@st.cache_resource
def load_trained_model(path):

    return joblib.load(path)


@st.cache_data
def load_model_results(path):

    if path is None:
        return pd.DataFrame()

    return pd.read_csv(path)


try:

    data = load_dataset(str(DATA_FILE))
    model = load_trained_model(str(MODEL_FILE))
    results = load_model_results(
        str(RESULT_FILE) if RESULT_FILE else None
    )

except Exception as error:

    st.error("Unable to load the project files.")
    st.exception(error)
    st.stop()


# ============================================================
# 5. DATA VALIDATION
# ============================================================

TARGET = "selling_price"

if TARGET not in data.columns:

    st.error(
        "The dataset does not contain the selling_price column."
    )

    st.write("Available columns:", data.columns.tolist())
    st.stop()


# Model feature order

if hasattr(model, "feature_names_in_"):

    feature_columns = list(model.feature_names_in_)

else:

    feature_columns = [
        col for col in data.columns
        if col != TARGET
    ]


missing_features = [
    col for col in feature_columns
    if col not in data.columns
]

if missing_features:

    st.error(
        f"Model input columns missing from dataset: {missing_features}"
    )
    st.stop()


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def money(value):

    return "₹ {:,.0f}".format(value)


def metric_card(label, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_title(title):

    st.markdown(
        f"<div class='section-title'>{title}</div>",
        unsafe_allow_html=True
    )


def style_chart(fig, height=370):

    fig.update_layout(

        height=height,

        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",

        font=dict(
            family="Segoe UI",
            color="#42516A",
            size=12
        ),

        title_font=dict(
            color="#173A70",
            size=17
        ),

        margin=dict(
            l=25,
            r=25,
            t=60,
            b=35
        ),

        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_size=13
        ),

        legend_title_text=""
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="#EDF1F6",
        zeroline=False
    )

    return fig


def get_column(candidates, dataframe):

    for column in candidates:

        if column in dataframe.columns:
            return column

    return None


# ============================================================
# 7. TOP NAVIGATION
# ============================================================

left, right = st.columns([2, 3])

with left:

    st.markdown("""
    <div class="top-logo">🚘 AutoVision</div>
    <div class="top-caption">
        AUTOMOTIVE INTELLIGENCE PLATFORM
    </div>
    """, unsafe_allow_html=True)

with right:

    st.markdown("""
    <div style="
        text-align:right;
        padding-top:12px;
        color:#8190A3;
        font-size:13px;
    ">
        SMART VEHICLE VALUATION
        &nbsp; • &nbsp;
        MARKET ANALYTICS
    </div>
    """, unsafe_allow_html=True)


st.markdown("---")


# ============================================================
# 8. PAGE NAVIGATION
# ============================================================

page = st.radio(

    "Navigation",

    [
        "Overview",
        "Market Intelligence",
        "Vehicle Explorer",
        "Model Laboratory",
        "Price Studio",
        "Insights & Reports"
    ],

    horizontal=True,

    label_visibility="collapsed"

)


st.markdown("---")


# ============================================================
# 9. FILTER BAR
# ============================================================

st.markdown("##### Explore the vehicle market")

f1, f2, f3 = st.columns(3)


with f1:

    fuel_options = ["All"]

    if "fuel" in data.columns:

        fuel_options += sorted(
            data["fuel"].dropna().astype(str).unique().tolist()
        )

    selected_fuel = st.selectbox(
        "Fuel Type",
        fuel_options
    )


with f2:

    transmission_options = ["All"]

    if "transmission" in data.columns:

        transmission_options += sorted(
            data["transmission"].dropna().astype(str).unique().tolist()
        )

    selected_transmission = st.selectbox(
        "Transmission",
        transmission_options
    )


with f3:

    brand_options = ["All"]

    if "make" in data.columns:

        brand_options += sorted(
            data["make"].dropna().astype(str).unique().tolist()
        )

    selected_brand = st.selectbox(
        "Car Brand",
        brand_options
    )


filtered = data.copy()


if selected_fuel != "All":

    filtered = filtered[
        filtered["fuel"].astype(str) == selected_fuel
    ]


if selected_transmission != "All":

    filtered = filtered[
        filtered["transmission"].astype(str)
        == selected_transmission
    ]


if selected_brand != "All":

    filtered = filtered[
        filtered["make"].astype(str) == selected_brand
    ]


if filtered.empty:

    st.warning("No vehicles found for the selected filters.")
    st.stop()


# ============================================================
# 10. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    # Hero section

    st.markdown("""
    <div class="hero-panel">

        <div class="hero-tag">
            SMART AUTOMOTIVE ANALYTICS
        </div>

        <div class="hero-title">
            Discover the value<br>
            behind every drive.
        </div>

        <div class="hero-description">
            Explore the used car market, analyse vehicle prices
            and discover intelligent valuations powered by
            machine learning.
        </div>

    </div>
    """, unsafe_allow_html=True)


    # Brand collection

    section_title("Explore by popular brands")

    if "make" in data.columns:

        popular_brands = (
            data["make"]
            .dropna()
            .astype(str)
            .value_counts()
            .head(8)
        )

        brand_columns = st.columns(4)

        for index, (brand, count) in enumerate(
            popular_brands.items()
        ):

            with brand_columns[index % 4]:

                st.markdown(
                    f"""
                    <div class="brand-card">

                        <div class="brand-icon">🚘</div>

                        <div class="brand-name">
                            {brand}
                        </div>

                        <div class="brand-count">
                            {count:,} vehicles
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("")


    # KPIs

    section_title("Market at a glance")

    c1, c2, c3, c4 = st.columns(4)

    average_price = filtered[TARGET].mean()
    median_price = filtered[TARGET].median()
    highest_price = filtered[TARGET].max()

    with c1:

        metric_card(
            "TOTAL VEHICLES",
            f"{len(filtered):,}"
        )

    with c2:

        metric_card(
            "AVERAGE PRICE",
            money(average_price)
        )

    with c3:

        metric_card(
            "MEDIAN PRICE",
            money(median_price)
        )

    with c4:

        metric_card(
            "HIGHEST PRICE",
            money(highest_price)
        )


    # Charts

    section_title("Market performance")

    col1, col2 = st.columns(2)


    with col1:

        fig = px.histogram(
            filtered,
            x=TARGET,
            nbins=35,
            title="Used Car Price Distribution",
            color_discrete_sequence=["#2878E8"]
        )

        fig.update_xaxes(title="Selling Price (₹)")
        fig.update_yaxes(title="Number of Vehicles")

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )


    with col2:

        if "make" in filtered.columns:

            brand_data = (
                filtered.groupby("make")[TARGET]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )

            fig = px.bar(
                brand_data,
                x=TARGET,
                y="make",
                orientation="h",
                title="Average Selling Price by Brand",
                color=TARGET,
                color_continuous_scale="Blues"
            )

            fig.update_layout(
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    col1, col2 = st.columns(2)


    with col1:

        if "fuel" in filtered.columns:

            fuel_data = filtered["fuel"].value_counts().reset_index()

            fuel_data.columns = ["Fuel", "Count"]

            fig = px.pie(
                fuel_data,
                names="Fuel",
                values="Count",
                hole=0.55,
                title="Fuel Type Distribution",
                color_discrete_sequence=px.colors.qualitative.Set2
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    with col2:

        if "transmission" in filtered.columns:

            trans_data = (
                filtered["transmission"]
                .value_counts()
                .reset_index()
            )

            trans_data.columns = ["Transmission", "Count"]

            fig = px.pie(
                trans_data,
                names="Transmission",
                values="Count",
                hole=0.55,
                title="Transmission Distribution"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    # Recent vehicles

    section_title("Discover vehicles")

    display_cols = [

        col for col in [
            "make",
            "model",
            "year",
            "km_driven",
            "fuel",
            "transmission",
            TARGET
        ]

        if col in filtered.columns

    ]

    st.dataframe(
        filtered[display_cols].head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 11. MARKET INTELLIGENCE
# ============================================================

elif page == "Market Intelligence":

    section_title("Automotive Market Intelligence")

    st.write(
        "Understand how vehicle specifications influence selling prices."
    )


    col1, col2 = st.columns(2)


    with col1:

        if "km_driven" in filtered.columns:

            fig = px.scatter(

                filtered,

                x="km_driven",

                y=TARGET,

                color="fuel" if "fuel" in filtered.columns else None,

                hover_data=[
                    col for col in ["make", "model", "year"]
                    if col in filtered.columns
                ],

                title="Kilometres Driven vs Selling Price"

            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    with col2:

        if "year" in filtered.columns:

            fig = px.scatter(

                filtered,

                x="year",

                y=TARGET,

                color=(
                    "transmission"
                    if "transmission" in filtered.columns
                    else None
                ),

                hover_data=[
                    col for col in ["make", "model"]
                    if col in filtered.columns
                ],

                title="Vehicle Year vs Selling Price"

            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    col1, col2 = st.columns(2)


    with col1:

        if "fuel" in filtered.columns:

            fig = px.box(
                filtered,
                x="fuel",
                y=TARGET,
                color="fuel",
                title="Price Comparison by Fuel Type"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    with col2:

        if "transmission" in filtered.columns:

            fig = px.box(
                filtered,
                x="transmission",
                y=TARGET,
                color="transmission",
                title="Price Comparison by Transmission"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    section_title("Brand performance")

    if "make" in filtered.columns:

        brand_summary = (
            filtered.groupby("make")
            .agg(
                Average_Price=(TARGET, "mean"),
                Vehicle_Count=(TARGET, "count"),
                Highest_Price=(TARGET, "max")
            )
            .reset_index()
            .sort_values("Average_Price", ascending=False)
        )

        st.dataframe(
            brand_summary,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 12. VEHICLE EXPLORER
# ============================================================

elif page == "Vehicle Explorer":

    section_title("Explore the vehicle collection")

    st.write(
        "Search and explore the available used car dataset."
    )


    search = st.text_input(
        "Search vehicle",
        placeholder="Enter brand or model name..."
    )


    vehicle_data = filtered.copy()


    if search:

        search_mask = pd.Series(
            False,
            index=vehicle_data.index
        )

        for column in ["make", "model"]:

            if column in vehicle_data.columns:

                search_mask |= (
                    vehicle_data[column]
                    .astype(str)
                    .str.contains(
                        search,
                        case=False,
                        na=False
                    )
                )

        vehicle_data = vehicle_data[search_mask]


    st.write(
        f"### {len(vehicle_data):,} vehicles found"
    )


    st.dataframe(
        vehicle_data,
        use_container_width=True,
        hide_index=True
    )


    csv_data = vehicle_data.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(
        "Download Vehicle Dataset",
        data=csv_data,
        file_name="autovision_vehicles.csv",
        mime="text/csv"
    )


# ============================================================
# 13. MODEL LABORATORY
# ============================================================

elif page == "Model Laboratory":

    section_title("Machine Learning Model Laboratory")

    st.write(
        "Compare the performance of the trained regression models."
    )


    if results.empty:

        st.warning(
            "Model comparison file is unavailable. "
            "Add model_comparison.csv to display these results."
        )

    else:

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )


        model_col = get_column(
            ["Model", "Algorithm", "Model Name"],
            results
        )

        r2_col = get_column(
            ["R2 Score", "R2", "R²", "R2_Score"],
            results
        )

        mae_col = get_column(
            ["MAE", "Mean Absolute Error"],
            results
        )

        rmse_col = get_column(
            ["RMSE", "Root Mean Squared Error"],
            results
        )


        if model_col and r2_col:

            chart_data = results.copy()

            chart_data[r2_col] = pd.to_numeric(
                chart_data[r2_col],
                errors="coerce"
            )


            valid = chart_data.dropna(
                subset=[r2_col]
            )


            if not valid.empty:

                best = valid.loc[
                    valid[r2_col].idxmax()
                ]


                c1, c2 = st.columns(2)


                with c1:

                    metric_card(
                        "BEST PERFORMING MODEL",
                        str(best[model_col])
                    )


                with c2:

                    metric_card(
                        "BEST R² SCORE",
                        f"{best[r2_col]:.4f}"
                    )


                fig = px.bar(

                    valid,

                    x=model_col,

                    y=r2_col,

                    color=model_col,

                    title="Model R² Score Comparison"

                )

                st.plotly_chart(
                    style_chart(fig),
                    use_container_width=True
                )


        if model_col and (mae_col or rmse_col):

            error_columns = [
                col for col in [mae_col, rmse_col]
                if col is not None
            ]

            error_data = results.melt(

                id_vars=[model_col],

                value_vars=error_columns,

                var_name="Metric",

                value_name="Error"

            )

            error_data["Error"] = pd.to_numeric(
                error_data["Error"],
                errors="coerce"
            )

            fig = px.bar(

                error_data,

                x=model_col,

                y="Error",

                color="Metric",

                barmode="group",

                title="Model Error Comparison"

            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


    st.info(
        "Higher R² and lower MAE/RMSE generally indicate "
        "better regression performance on the evaluated test data."
    )


# ============================================================
# 14. SMART PRICE STUDIO
# ============================================================

elif page == "Price Studio":

    section_title("Smart Vehicle Price Estimator")

    st.write(
        "Enter vehicle specifications to estimate its selling price."
    )


    st.markdown("""
    <div class="hero-panel">

        <div class="hero-tag">
            AI POWERED VEHICLE VALUATION
        </div>

        <div class="hero-title">
            Estimate your car's value.
        </div>

        <div class="hero-description">
            Complete the vehicle details below and let the
            trained machine learning model estimate its value.
        </div>

    </div>
    """, unsafe_allow_html=True)


    input_values = {}


    with st.form("prediction_form"):

        section_title("Vehicle information")

        col1, col2 = st.columns(2)


        for index, feature in enumerate(feature_columns):

            source = data[feature].dropna()

            if source.empty:

                st.error(
                    f"No available training values for {feature}."
                )

                st.stop()


            container = col1 if index % 2 == 0 else col2


            with container:

                # Numeric input

                if pd.api.types.is_numeric_dtype(data[feature]):

                    minimum = float(source.min())
                    maximum = float(source.max())
                    default = float(source.median())

                    if minimum == maximum:

                        value = st.number_input(
                            feature,
                            value=default
                        )

                    else:

                        value = st.number_input(
                            feature,
                            min_value=minimum,
                            max_value=maximum,
                            value=default
                        )


                    if pd.api.types.is_integer_dtype(
                        data[feature]
                    ):

                        value = int(value)


                # Categorical input

                else:

                    options = sorted(
                        source.astype(str).unique().tolist()
                    )

                    value = st.selectbox(
                        feature,
                        options
                    )


                input_values[feature] = value


        submitted = st.form_submit_button(
            "✨ Predict Vehicle Price",
            use_container_width=True
        )


    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )


        try:

            prediction = float(
                model.predict(input_df)[0]
            )


            if not np.isfinite(prediction):

                st.error("The model returned an invalid prediction.")

            else:

                st.markdown("---")

                section_title("Your vehicle valuation")

                st.markdown(
                    f"""
                    <div class="hero-panel"
                         style="text-align:center;">

                        <div class="hero-tag">
                            ESTIMATED SELLING PRICE
                        </div>

                        <div style="
                            font-size:42px;
                            font-weight:850;
                            color:#173A70;
                            margin:20px 0;
                        ">
                            ₹ {prediction:,.0f}
                        </div>

                        <div class="hero-description"
                             style="margin:auto;">

                            Your estimated vehicle price has been
                            generated using the trained machine
                            learning model.

                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )


                st.success(
                    "Vehicle price prediction completed successfully."
                )


                st.caption(
                    "This is a model-based estimate, not a guaranteed "
                    "market selling price."
                )


        except Exception as error:

            st.error(
                "Prediction failed. The input format may not match "
                "the saved model's training pipeline."
            )

            st.exception(error)


# ============================================================
# 15. INSIGHTS AND REPORTS
# ============================================================

elif page == "Insights & Reports":

    section_title("Business Insights & Reports")


    c1, c2, c3 = st.columns(3)


    with c1:

        metric_card(
            "AVERAGE PRICE",
            money(filtered[TARGET].mean())
        )


    with c2:

        if "make" in filtered.columns:

            metric_card(
                "BRANDS AVAILABLE",
                str(filtered["make"].nunique())
            )


    with c3:

        metric_card(
            "TOTAL VEHICLES",
            f"{len(filtered):,}"
        )


    section_title("Top vehicle brands")


    if "make" in filtered.columns:

        ranking = (

            filtered.groupby("make")

            .agg(

                Vehicle_Count=(TARGET, "count"),

                Average_Price=(TARGET, "mean")

            )

            .reset_index()

            .sort_values(
                "Vehicle_Count",
                ascending=False
            )

            .head(10)

        )


        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True
        )


    section_title("Export your report")


    report_csv = filtered.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(

        "Download Market Analysis CSV",

        data=report_csv,

        file_name="AutoVision_Market_Report.csv",

        mime="text/csv"

    )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    padding:20px;
    color:#8793A3;
    font-size:12px;
">

    <div style="
        font-size:20px;
        font-weight:800;
        color:#173A70;
        margin-bottom:8px;
    ">
        🚘 AutoVision
    </div>

    Intelligent Used Car Price Prediction Platform

    <br><br>

    Developed using Python | Streamlit | Machine Learning | Plotly

</div>
""", unsafe_allow_html=True)
