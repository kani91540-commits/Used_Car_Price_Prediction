
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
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
RESULT_FILE = BASE_DIR / "model_comparison.csv"


# =========================================================
# 2. PREMIUM WHITE UI
# =========================================================

st.markdown("""
<style>
.stApp {
    background: #FFFFFF;
    color: #25354B;
    font-family: 'Segoe UI', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding: 1.5rem 2.5rem 3rem;
}

.top-logo {
    font-size: 31px;
    font-weight: 850;
    letter-spacing: -1.5px;
    color: #173A70;
}

.top-caption {
    color: #8493A8;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 2px;
}

.hero-panel {
    background: linear-gradient(115deg, #EDF4FF, #FFFFFF);
    border: 1px solid #E0E9F6;
    border-radius: 22px;
    padding: 42px;
    margin: 24px 0;
}

.hero-tag {
    color: #2563EB;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.7px;
}

.hero-title {
    font-size: 40px;
    font-weight: 850;
    color: #173A70;
    line-height: 1.2;
    margin: 16px 0;
}

.hero-description {
    color: #697B92;
    font-size: 15px;
    line-height: 1.8;
    max-width: 750px;
}

.section-title {
    color: #173A70;
    font-size: 23px;
    font-weight: 800;
    margin: 32px 0 18px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E6EBF2;
    border-radius: 17px;
    padding: 23px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(20,50,90,.045);
}

.metric-label {
    font-size: 11px;
    color: #8795A8;
    font-weight: 750;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 25px;
    color: #173A70;
    font-weight: 850;
    margin-top: 15px;
    overflow-wrap: anywhere;
}

.brand-card {
    background: white;
    border: 1px solid #E5EAF1;
    border-radius: 15px;
    text-align: center;
    padding: 23px 10px;
    min-height: 85px;
    box-shadow: 0 4px 15px rgba(20,50,90,.035);
}

.brand-name {
    font-size: 16px;
    color: #263D5C;
    font-weight: 800;
}

.brand-count {
    font-size: 11px;
    color: #8795A8;
    margin-top: 8px;
}

div[data-testid="stPlotlyChart"] {
    border: 1px solid #E9EDF3;
    border-radius: 16px;
    padding: 9px;
    background: white;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E5EAF1;
    border-radius: 13px;
}

.stButton button,
.stDownloadButton button,
.stFormSubmitButton button {
    background: #2563EB;
    color: white;
    border: 1px solid #2563EB;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
}

.stButton button:hover,
.stDownloadButton button:hover,
.stFormSubmitButton button:hover {
    background: #174EA6;
    color: white;
}

hr {
    border-color: #E9EDF3;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD DATASET AND MODEL
# =========================================================

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


@st.cache_resource
def load_model(path):
    return joblib.load(path)


if not DATA_FILE.exists():
    st.error("Dataset not found.")
    st.write("Expected file:", DATA_FILE.name)
    st.write("Files in project folder:",
             [p.name for p in BASE_DIR.iterdir()])
    st.stop()

try:
    data = load_data(DATA_FILE)
except Exception as e:
    st.error("Unable to read the dataset.")
    st.exception(e)
    st.stop()


# =========================================================
# 4. STANDARDIZE DATASET COLUMN NAMES
# =========================================================

column_mapping = {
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

data = data.rename(columns=column_mapping)

TARGET = "selling_price"

if TARGET not in data.columns:
    st.error("Price column not found.")
    st.write("Available columns:", data.columns.tolist())
    st.stop()

data[TARGET] = pd.to_numeric(
    data[TARGET].astype(str).str.replace(",", "", regex=False),
    errors="coerce"
)

data = data.dropna(subset=[TARGET]).copy()

if data.empty:
    st.error("No valid prices found in the dataset.")
    st.stop()

# Convert numeric-looking columns for analytics
numeric_columns = [
    "year", "km_driven", "engine", "max_power",
    "length", "width", "height",
    "seating_capacity", "fuel_tank_capacity"
]

for col in numeric_columns:
    if col in data.columns:
        data[col] = pd.to_numeric(
            data[col].astype(str)
            .str.extract(r"([-+]?\d*\.?\d+)")[0],
            errors="coerce"
        )


# =========================================================
# 5. MODEL LOADING
# =========================================================

model = None
model_error = None

if MODEL_FILE.exists():
    try:
        model = load_model(MODEL_FILE)
    except Exception as e:
        model_error = str(e)


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def money(value):
    return f"₹ {value:,.0f}"


def section_title(title):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def hero(tag, title, description):
    st.markdown(f"""
    <div class="hero-panel">
        <div class="hero-tag">{tag}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig, height=380):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Segoe UI", color="#42516A"),
        margin=dict(l=25, r=25, t=65, b=35),
        legend_title_text=""
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EDF1F6")
    return fig


def get_model_features(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)

    return None


# =========================================================
# 7. HEADER
# =========================================================

left, right = st.columns([2, 3])

with left:
    st.markdown("""
    <div class="top-logo">AutoVision</div>
    <div class="top-caption">AUTOMOTIVE INTELLIGENCE PLATFORM</div>
    """, unsafe_allow_html=True)

with right:
    st.markdown("""
    <div style="text-align:right; padding-top:13px;
    color:#8491A3; font-size:12px;">
    VEHICLE VALUATION &nbsp; | &nbsp; MARKET ANALYTICS
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")


# =========================================================
# 8. NAVIGATION
# =========================================================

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


# =========================================================
# 9. FILTERS
# =========================================================

section_title("Explore the vehicle market")

f1, f2, f3 = st.columns(3)

with f1:
    fuel_options = ["All"] + sorted(
        data["fuel"].dropna().astype(str).unique().tolist()
    ) if "fuel" in data.columns else ["All"]

    selected_fuel = st.selectbox("Fuel Type", fuel_options)

with f2:
    transmission_options = ["All"] + sorted(
        data["transmission"].dropna().astype(str).unique().tolist()
    ) if "transmission" in data.columns else ["All"]

    selected_transmission = st.selectbox(
        "Transmission", transmission_options
    )

with f3:
    brand_options = ["All"] + sorted(
        data["make"].dropna().astype(str).unique().tolist()
    ) if "make" in data.columns else ["All"]

    selected_brand = st.selectbox("Car Brand", brand_options)

filtered = data.copy()

if selected_fuel != "All":
    filtered = filtered[filtered["fuel"].astype(str) == selected_fuel]

if selected_transmission != "All":
    filtered = filtered[
        filtered["transmission"].astype(str) == selected_transmission
    ]

if selected_brand != "All":
    filtered = filtered[filtered["make"].astype(str) == selected_brand]

if filtered.empty:
    st.warning("No vehicles match the selected filters.")
    st.stop()


# =========================================================
# 10. OVERVIEW
# =========================================================

if page == "Overview":

    hero(
        "SMART AUTOMOTIVE ANALYTICS",
        "Discover the value<br>behind every drive.",
        "Explore the used car market, understand vehicle pricing "
        "and discover intelligent valuations powered by machine learning."
    )

    section_title("Explore by popular brands")

    if "make" in data.columns:
        brands = data["make"].value_counts().head(8)
        brand_cols = st.columns(4)

        for i, (brand, count) in enumerate(brands.items()):
            with brand_cols[i % 4]:
                st.markdown(f"""
                <div class="brand-card">
                    <div class="brand-name">{brand}</div>
                    <div class="brand-count">{count:,} vehicles</div>
                </div>
                """, unsafe_allow_html=True)
                st.write("")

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

    section_title("Market performance")

    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(
            filtered,
            x=TARGET,
            nbins=35,
            title="Vehicle Price Distribution",
            color_discrete_sequence=["#2878E8"]
        )
        fig.update_xaxes(title="Selling Price (₹)")
        fig.update_yaxes(title="Number of Vehicles")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with c2:
        if "make" in filtered.columns:
            brand_prices = (
                filtered.groupby("make")[TARGET]
                .mean()
                .nlargest(10)
                .reset_index()
            )

            fig = px.bar(
                brand_prices,
                x=TARGET,
                y="make",
                orientation="h",
                title="Average Price by Brand",
                color=TARGET,
                color_continuous_scale="Blues"
            )
            fig.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_chart(fig), use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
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
            st.plotly_chart(style_chart(fig), use_container_width=True)

    with c2:
        if "transmission" in filtered.columns:
            trans_data = (
                filtered["transmission"].value_counts().reset_index()
            )
            trans_data.columns = ["Transmission", "Count"]

            fig = px.pie(
                trans_data,
                names="Transmission",
                values="Count",
                hole=0.55,
                title="Transmission Distribution"
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    section_title("Vehicle listings")

    display_cols = [
        c for c in [
            "make", "model", "year", "km_driven",
            "fuel", "transmission", TARGET
        ] if c in filtered.columns
    ]

    st.dataframe(
        filtered[display_cols].head(12),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 11. MARKET INTELLIGENCE
# =========================================================

elif page == "Market Intelligence":

    hero(
        "MARKET INTELLIGENCE",
        "Understand the used car market.",
        "Discover how mileage, vehicle age, fuel type and transmission "
        "relate to used vehicle prices."
    )

    c1, c2 = st.columns(2)

    with c1:
        if "km_driven" in filtered.columns:
            fig = px.scatter(
                filtered,
                x="km_driven",
                y=TARGET,
                color="fuel" if "fuel" in filtered.columns else None,
                title="Mileage vs Selling Price"
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    with c2:
        if "year" in filtered.columns:
            fig = px.scatter(
                filtered,
                x="year",
                y=TARGET,
                color="transmission" if "transmission" in filtered.columns else None,
                title="Manufacturing Year vs Selling Price"
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    c1, c2 = st.columns(2)

    with c1:
        if "fuel" in filtered.columns:
            fig = px.box(
                filtered,
                x="fuel",
                y=TARGET,
                color="fuel",
                title="Price by Fuel Type"
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    with c2:
        if "transmission" in filtered.columns:
            fig = px.box(
                filtered,
                x="transmission",
                y=TARGET,
                color="transmission",
                title="Price by Transmission"
            )
            st.plotly_chart(style_chart(fig), use_container_width=True)

    if "make" in filtered.columns:
        section_title("Brand performance")

        summary = (
            filtered.groupby("make")
            .agg(
                Average_Price=(TARGET, "mean"),
                Vehicle_Count=(TARGET, "count"),
                Highest_Price=(TARGET, "max")
            )
            .reset_index()
            .sort_values("Average_Price", ascending=False)
        )

        st.dataframe(summary, use_container_width=True, hide_index=True)


# =========================================================
# 12. VEHICLE EXPLORER
# =========================================================

elif page == "Vehicle Explorer":

    hero(
        "VEHICLE EXPLORER",
        "Find the right vehicle.",
        "Search the vehicle dataset by manufacturer or model and "
        "explore detailed specifications."
    )

    search = st.text_input(
        "Search vehicles",
        placeholder="Search brand or model..."
    )

    vehicle_data = filtered.copy()

    if search:
        mask = pd.Series(False, index=vehicle_data.index)

        for col in ["make", "model"]:
            if col in vehicle_data.columns:
                mask |= vehicle_data[col].astype(str).str.contains(
                    search, case=False, na=False
                )

        vehicle_data = vehicle_data[mask]

    section_title(f"{len(vehicle_data):,} vehicles found")

    st.dataframe(
        vehicle_data,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Vehicle Dataset",
        vehicle_data.to_csv(index=False).encode("utf-8"),
        "AutoVision_Vehicles.csv",
        "text/csv"
    )


# =========================================================
# 13. MODEL LABORATORY
# =========================================================

elif page == "Model Laboratory":

    hero(
        "MACHINE LEARNING",
        "Explore model performance.",
        "Compare regression algorithms and review their predictive "
        "performance on the test dataset."
    )

    if RESULT_FILE.exists():
        try:
            results = pd.read_csv(RESULT_FILE)

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            model_col = next(
                (c for c in ["Model", "Algorithm", "Model Name"]
                 if c in results.columns),
                None
            )

            r2_col = next(
                (c for c in ["R2 Score", "R2", "R²", "R2_Score"]
                 if c in results.columns),
                None
            )

            if model_col and r2_col:
                results[r2_col] = pd.to_numeric(
                    results[r2_col], errors="coerce"
                )

                valid = results.dropna(subset=[r2_col])

                if not valid.empty:
                    best = valid.loc[valid[r2_col].idxmax()]

                    c1, c2 = st.columns(2)

                    with c1:
                        metric_card("BEST MODEL", str(best[model_col]))

                    with c2:
                        metric_card("BEST R² SCORE", f"{best[r2_col]:.4f}")

                    fig = px.bar(
                        valid,
                        x=model_col,
                        y=r2_col,
                        color=model_col,
                        title="R² Score Comparison"
                    )
                    st.plotly_chart(style_chart(fig), use_container_width=True)

        except Exception as e:
            st.error("Unable to read model comparison file.")
            st.exception(e)
    else:
        st.info("Upload model_comparison.csv to display model comparisons.")

    if model_error:
        st.error("The saved model could not be loaded.")
        st.code(model_error)

    elif model is None:
        st.warning("The trained model file is not available.")


# =========================================================
# 14. PRICE STUDIO
# =========================================================

elif page == "Price Studio":

    hero(
        "AI POWERED VEHICLE VALUATION",
        "Estimate your car's value.",
        "Enter your vehicle specifications to generate a price "
        "estimate using your trained machine learning model."
    )

    if model is None:
        st.error(
            "Prediction is unavailable because the model could not be loaded."
        )
        if model_error:
            st.code(model_error)

    else:
        feature_columns = get_model_features(model)

        if feature_columns is None:
            st.error(
                "Cannot identify the model's training features. "
                "Please save the complete preprocessing and prediction "
                "pipeline from model training."
            )

        else:
            missing = [
                c for c in feature_columns if c not in data.columns
            ]

            if missing:
                st.error("Model and dataset features do not match.")
                st.write("Missing model inputs:", missing)
                st.write("Model expects:", feature_columns)
                st.write("Dataset contains:", data.columns.tolist())

            else:
                section_title("Vehicle specifications")

                input_values = {}

                with st.form("prediction_form"):
                    col1, col2 = st.columns(2)

                    for i, feature in enumerate(feature_columns):
                        source = data[feature].dropna()

                        if source.empty:
                            st.warning(f"No values available for {feature}.")
                            continue

                        container = col1 if i % 2 == 0 else col2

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

                                value = st.selectbox(feature, options)

                            input_values[feature] = value

                    submitted = st.form_submit_button(
                        "Predict Vehicle Price",
                        use_container_width=True
                    )

                if submitted:
                    if len(input_values) != len(feature_columns):
                        st.error("Some model inputs are missing.")
                    else:
                        input_df = pd.DataFrame(
                            [input_values],
                            columns=feature_columns
                        )

                        try:
                            prediction = float(model.predict(input_df)[0])

                            if not np.isfinite(prediction):
                                st.error("Invalid model prediction.")
                            else:
                                section_title("Your vehicle valuation")

                                st.markdown(f"""
                                <div class="hero-panel"
                                     style="text-align:center;">
                                    <div class="hero-tag">
                                        ESTIMATED SELLING PRICE
                                    </div>
                                    <div style="
                                        font-size:44px;
                                        font-weight:850;
                                        color:#173A70;
                                        margin:20px 0;">
                                        ₹ {prediction:,.0f}
                                    </div>
                                    <div class="hero-description"
                                         style="margin:auto;">
                                        Machine learning based vehicle
                                        price estimate.
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

                                st.success("Prediction generated.")

                                st.caption(
                                    "This is an estimate, not a guaranteed "
                                    "selling price."
                                )

                        except Exception as e:
                            st.error(
                                "Prediction failed. The model may have "
                                "different training columns or preprocessing."
                            )
                            st.exception(e)


# =========================================================
# 15. INSIGHTS AND REPORTS
# =========================================================

elif page == "Insights & Reports":

    hero(
        "BUSINESS INTELLIGENCE",
        "Turn vehicle data into insights.",
        "Explore key market indicators and export the filtered "
        "dataset for additional analysis."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("AVERAGE PRICE", money(filtered[TARGET].mean()))

    with c2:
        metric_card("TOTAL VEHICLES", f"{len(filtered):,}")

    with c3:
        metric_card(
            "AVAILABLE BRANDS",
            str(filtered["make"].nunique()) if "make" in filtered.columns else "N/A"
        )

    if "make" in filtered.columns:
        section_title("Top brands")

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

        st.dataframe(ranking, use_container_width=True, hide_index=True)

    section_title("Export report")

    st.download_button(
        "Download Market Report",
        filtered.to_csv(index=False).encode("utf-8"),
        "AutoVision_Market_Report.csv",
        "text/csv"
    )


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:28px; color:#8793A3;">
    <div style="font-size:23px; font-weight:850;
                color:#173A70; margin-bottom:8px;">
        AutoVision
    </div>
    Intelligent Used Car Price Prediction Platform
    <br><br>
    Python &nbsp; | &nbsp; Streamlit &nbsp; | &nbsp;
    Machine Learning &nbsp; | &nbsp; Plotly
</div>
""", unsafe_allow_html=True)
