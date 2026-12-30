
# ============================================================
# AUTOVISION PREMIUM
# USED CAR PRICE PREDICTION DASHBOARD
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AutoVision | Used Car Analytics",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# 2. PREMIUM WHITE THEME
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #FFFFFF;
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
    font-size: 30px;
    font-weight: 850;
    letter-spacing: -1px;
}

.top-caption {
    color: #8491A3;
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 700;
}

/* Navigation */

div[role="radiogroup"] {
    gap: 12px;
}

div[role="radiogroup"] label {
    color: #344256;
    font-weight: 650;
}

/* Hero */

.hero-panel {
    background: linear-gradient(115deg, #EDF4FF, #FFFFFF 85%);
    border: 1px solid #E1EAF6;
    border-radius: 22px;
    padding: 38px;
    margin: 20px 0 28px 0;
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
    max-width: 720px;
}

/* Section headings */

.section-title {
    color: #173A70;
    font-size: 23px;
    font-weight: 750;
    margin-top: 30px;
    margin-bottom: 17px;
}

/* Metric cards */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF1;
    border-radius: 16px;
    padding: 22px;
    min-height: 118px;
    box-shadow: 0 4px 16px rgba(25,55,95,.05);
}

.metric-label {
    color: #8290A2;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1px;
}

.metric-value {
    color: #173A70;
    font-size: 25px;
    font-weight: 800;
    margin-top: 13px;
    overflow-wrap: anywhere;
}

/* Brand cards - TEXT ONLY */

.brand-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 22px 10px;
    text-align: center;
    min-height: 76px;
    box-shadow: 0 3px 12px rgba(25,55,95,.035);
}

.brand-name {
    color: #263B59;
    font-weight: 750;
    font-size: 15px;
}

.brand-count {
    color: #8995A5;
    font-size: 11px;
    margin-top: 7px;
}

/* Chart cards */

div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E8EDF3;
    border-radius: 16px;
    padding: 10px;
    box-shadow: 0 4px 15px rgba(25,55,95,.04);
}

/* Tables */

div[data-testid="stDataFrame"] {
    border: 1px solid #E7ECF2;
    border-radius: 13px;
    overflow: hidden;
}

/* Inputs */

div[data-baseweb="select"] > div {
    border-radius: 10px;
    border-color: #DCE4EF;
}

div[data-testid="stTextInput"] input {
    border-radius: 10px;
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

/* Dividers */

hr {
    border-color: #E9EDF3;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "car details v4.csv"
MODEL_FILE = BASE_DIR / "used_car_price_model.pkl"
RESULT_FILE = BASE_DIR / "model_comparison.csv"


# ============================================================
# 4. LOAD DATASET AND MODEL
# ============================================================

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_results(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


if not DATA_FILE.exists():
    st.error("Dataset not found: car details v4.csv")
    st.info("Place the dataset in the same folder as app.py.")
    st.stop()

if not MODEL_FILE.exists():
    st.error("Trained model not found: used_car_price_model.pkl")
    st.info("Place your trained model file in the same folder as app.py.")
    st.stop()

try:
    data = load_data(DATA_FILE)
    model = load_model(MODEL_FILE)
    results = load_results(RESULT_FILE)

except Exception as error:
    st.error("Unable to load project files.")
    st.exception(error)
    st.stop()


# ============================================================
# 5. DATA VALIDATION
# ============================================================

TARGET = "selling_price"

if TARGET not in data.columns:
    st.error("selling_price column is missing from the dataset.")
    st.write("Available columns:", data.columns.tolist())
    st.stop()

data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
data = data.dropna(subset=[TARGET]).copy()

if data.empty:
    st.error("No valid selling_price values were found.")
    st.stop()

if hasattr(model, "feature_names_in_"):
    feature_columns = list(model.feature_names_in_)
else:
    feature_columns = [c for c in data.columns if c != TARGET]

missing_features = [
    c for c in feature_columns if c not in data.columns
]

if missing_features:
    st.error("Model features are missing from the dataset.")
    st.write(missing_features)
    st.stop()


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def money(value):
    return "₹ {:,.0f}".format(value)


def metric_card(label, value):
    st.markdown(f"""
<div class="metric-card">
<div class="metric-label">{label}</div>
<div class="metric-value">{value}</div>
</div>
""", unsafe_allow_html=True)


def section_title(title):
    st.markdown(f"""
<div class="section-title">{title}</div>
""", unsafe_allow_html=True)


def hero(tag, title, description):
    st.markdown(f"""
<div class="hero-panel">
<div class="hero-tag">{tag}</div>
<div class="hero-title">{title}</div>
<div class="hero-description">{description}</div>
</div>
""", unsafe_allow_html=True)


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
        margin=dict(l=25, r=25, t=60, b=35),
        legend_title_text=""
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EDF1F6")

    return fig


def find_column(possible_names, df):
    for name in possible_names:
        if name in df.columns:
            return name
    return None


# ============================================================
# 7. TOP HEADER
# ============================================================

left, right = st.columns([2, 3])

with left:
    st.markdown("""
<div class="top-logo">AutoVision</div>
<div class="top-caption">AUTOMOTIVE INTELLIGENCE PLATFORM</div>
""", unsafe_allow_html=True)

with right:
    st.markdown("""
<div style="text-align:right; padding-top:13px; color:#8491A3; font-size:13px;">
SMART VEHICLE VALUATION &nbsp; | &nbsp; MARKET ANALYTICS
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ============================================================
# 8. HORIZONTAL NAVIGATION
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
# 9. GLOBAL FILTERS
# ============================================================

section_title("Explore the vehicle market")

f1, f2, f3 = st.columns(3)

with f1:
    fuel_options = ["All"]
    if "fuel" in data.columns:
        fuel_options += sorted(
            data["fuel"].dropna().astype(str).unique().tolist()
        )
    selected_fuel = st.selectbox("Fuel Type", fuel_options)

with f2:
    transmission_options = ["All"]
    if "transmission" in data.columns:
        transmission_options += sorted(
            data["transmission"].dropna().astype(str).unique().tolist()
        )
    selected_transmission = st.selectbox(
        "Transmission", transmission_options
    )

with f3:
    brand_options = ["All"]
    if "make" in data.columns:
        brand_options += sorted(
            data["make"].dropna().astype(str).unique().tolist()
        )
    selected_brand = st.selectbox("Car Brand", brand_options)


filtered = data.copy()

if selected_fuel != "All":
    filtered = filtered[
        filtered["fuel"].astype(str) == selected_fuel
    ]

if selected_transmission != "All":
    filtered = filtered[
        filtered["transmission"].astype(str) == selected_transmission
    ]

if selected_brand != "All":
    filtered = filtered[
        filtered["make"].astype(str) == selected_brand
    ]

if filtered.empty:
    st.warning("No vehicles match the selected filters.")
    st.stop()


# ============================================================
# 10. OVERVIEW
# ============================================================

if page == "Overview":

    hero(
        "SMART AUTOMOTIVE ANALYTICS",
        "Discover the value<br>behind every drive.",
        "Explore the used car market, understand vehicle pricing "
        "and discover intelligent valuations powered by machine learning."
    )

    # Brand collection - names only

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

        for index, (brand, count) in enumerate(popular_brands.items()):

            with brand_columns[index % 4]:

                st.markdown(f"""
<div class="brand-card">
<div class="brand-name">{brand}</div>
<div class="brand-count">{count:,} vehicles available</div>
</div>
""", unsafe_allow_html=True)

                st.write("")

    # KPI cards

    section_title("Market at a glance")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL VEHICLES", f"{len(filtered):,}")

    with c2:
        metric_card("AVERAGE PRICE", money(filtered[TARGET].mean()))

    with c3:
        metric_card("MEDIAN PRICE", money(filtered[TARGET].median()))

    with c4:
        metric_card("HIGHEST PRICE", money(filtered[TARGET].max()))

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

            brand_prices = (
                filtered.groupby("make")[TARGET]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )

            fig = px.bar(
                brand_prices,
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
                title="Fuel Type Distribution"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

    with col2:
        if "transmission" in filtered.columns:

            transmission_data = (
                filtered["transmission"].value_counts().reset_index()
            )

            transmission_data.columns = ["Transmission", "Count"]

            fig = px.pie(
                transmission_data,
                names="Transmission",
                values="Count",
                hole=0.55,
                title="Transmission Distribution"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

    section_title("Recently listed vehicles")

    display_columns = [
        c for c in [
            "make", "model", "year", "km_driven",
            "fuel", "transmission", TARGET
        ]
        if c in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns].head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 11. MARKET INTELLIGENCE
# ============================================================

elif page == "Market Intelligence":

    hero(
        "MARKET INTELLIGENCE",
        "Understand the used car market.",
        "Analyse pricing patterns, vehicle age, fuel preferences "
        "and the factors associated with used car prices."
    )

    col1, col2 = st.columns(2)

    with col1:
        if "km_driven" in filtered.columns:

            fig = px.scatter(
                filtered,
                x="km_driven",
                y=TARGET,
                color="fuel" if "fuel" in filtered.columns else None,
                title="Kilometres Driven vs Selling Price",
                hover_data=[
                    c for c in ["make", "model", "year"]
                    if c in filtered.columns
                ]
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

    section_title("Brand performance comparison")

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

    hero(
        "VEHICLE EXPLORER",
        "Find the right vehicle.",
        "Search through the available dataset and explore vehicle "
        "specifications, prices and market information."
    )

    search = st.text_input(
        "Search vehicle",
        placeholder="Enter a brand or model name..."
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
                    .str.contains(search, case=False, na=False)
                )

        vehicle_data = vehicle_data[search_mask]

    section_title(f"{len(vehicle_data):,} vehicles found")

    st.dataframe(
        vehicle_data,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Vehicle Dataset",
        data=vehicle_data.to_csv(index=False).encode("utf-8"),
        file_name="AutoVision_Vehicles.csv",
        mime="text/csv"
    )


# ============================================================
# 13. MODEL LABORATORY
# ============================================================

elif page == "Model Laboratory":

    hero(
        "MACHINE LEARNING",
        "Explore model performance.",
        "Compare regression algorithms and understand how well "
        "the trained models estimate used car prices."
    )

    if results.empty:

        st.warning(
            "Model comparison results are unavailable. "
            "Add model_comparison.csv to your project folder."
        )

    else:

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        model_col = find_column(
            ["Model", "Algorithm", "Model Name"], results
        )

        r2_col = find_column(
            ["R2 Score", "R2", "R²", "R2_Score"], results
        )

        mae_col = find_column(
            ["MAE", "Mean Absolute Error"], results
        )

        rmse_col = find_column(
            ["RMSE", "Root Mean Squared Error"], results
        )

        if model_col and r2_col:

            chart_data = results.copy()

            chart_data[r2_col] = pd.to_numeric(
                chart_data[r2_col], errors="coerce"
            )

            valid = chart_data.dropna(subset=[r2_col])

            if not valid.empty:

                best = valid.loc[valid[r2_col].idxmax()]

                c1, c2 = st.columns(2)

                with c1:
                    metric_card(
                        "BEST MODEL",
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
                c for c in [mae_col, rmse_col] if c is not None
            ]

            error_data = results.melt(
                id_vars=[model_col],
                value_vars=error_columns,
                var_name="Metric",
                value_name="Error"
            )

            error_data["Error"] = pd.to_numeric(
                error_data["Error"], errors="coerce"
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
        "A higher R² score and lower MAE/RMSE generally indicate "
        "better performance on the evaluated test dataset."
    )


# ============================================================
# 14. PRICE STUDIO
# ============================================================

elif page == "Price Studio":

    hero(
        "AI POWERED VEHICLE VALUATION",
        "Estimate your car's value.",
        "Enter your vehicle specifications and receive a price "
        "estimate generated by the trained machine learning model."
    )

    section_title("Enter vehicle specifications")

    input_values = {}

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        for index, feature in enumerate(feature_columns):

            source = data[feature].dropna()

            if source.empty:
                st.error(f"No training values available for {feature}.")
                st.stop()

            container = col1 if index % 2 == 0 else col2

            with container:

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

                    if pd.api.types.is_integer_dtype(data[feature]):
                        value = int(value)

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
            "Predict Vehicle Price",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        try:

            prediction = float(model.predict(input_df)[0])

            if not np.isfinite(prediction):

                st.error("The model returned an invalid prediction.")

            else:

                st.markdown("---")

                section_title("Your vehicle valuation")

                st.markdown(f"""
<div class="hero-panel" style="text-align:center;">
<div class="hero-tag">ESTIMATED SELLING PRICE</div>
<div style="font-size:43px; font-weight:850; color:#173A70; margin:20px 0;">
₹ {prediction:,.0f}
</div>
<div class="hero-description" style="margin:auto;">
Your estimated vehicle price has been generated using the
trained machine learning model.
</div>
</div>
""", unsafe_allow_html=True)

                st.success("Price prediction completed successfully.")

                st.caption(
                    "This is a machine learning estimate, not a guaranteed "
                    "market selling price."
                )

        except Exception as error:

            st.error(
                "Prediction failed. Check whether the model expects "
                "the same input columns and preprocessing used during training."
            )

            st.exception(error)


# ============================================================
# 15. INSIGHTS AND REPORTS
# ============================================================

elif page == "Insights & Reports":

    hero(
        "BUSINESS INTELLIGENCE",
        "Turn vehicle data into insights.",
        "Explore market statistics and export filtered vehicle "
        "information for further analysis."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "AVERAGE PRICE",
            money(filtered[TARGET].mean())
        )

    with c2:
        metric_card(
            "TOTAL VEHICLES",
            f"{len(filtered):,}"
        )

    with c3:
        if "make" in filtered.columns:
            metric_card(
                "AVAILABLE BRANDS",
                str(filtered["make"].nunique())
            )
        else:
            metric_card("AVAILABLE BRANDS", "N/A")

    section_title("Top vehicle brands")

    if "make" in filtered.columns:

        ranking = (
            filtered.groupby("make")
            .agg(
                Vehicle_Count=(TARGET, "count"),
                Average_Price=(TARGET, "mean")
            )
            .reset_index()
            .sort_values("Vehicle_Count", ascending=False)
            .head(10)
        )

        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True
        )

    section_title("Export market report")

    st.download_button(
        "Download Market Analysis CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="AutoVision_Market_Report.csv",
        mime="text/csv"
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:25px; color:#8793A3; font-size:12px;">
<div style="font-size:22px; font-weight:850; color:#173A70; margin-bottom:10px;">
AutoVision
</div>
Intelligent Used Car Price Prediction Platform
<br><br>
Developed using Python | Streamlit | Machine Learning | Plotly
</div>
""", unsafe_allow_html=True)
