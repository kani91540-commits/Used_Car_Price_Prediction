
# ==========================================================
# AUTOVISION PRO - USED CAR PRICE PREDICTION
# ==========================================================

# 1. IMPORT LIBRARIES
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# 2. PAGE CONFIGURATION - MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="AutoVision | Automotive Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# 3. PREMIUM WHITE UI DESIGN
# ==========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F7FB;
    color: #182B45;
    font-family: 'Segoe UI', sans-serif;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E5EAF2;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #173A70;
}

/* Main container */
.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
.main-title {
    color: #173A70;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -1px;
}

.sub-title {
    color: #718096;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Section heading */
.section-heading {
    color: #173A70;
    font-size: 22px;
    font-weight: 750;
    margin-top: 20px;
    margin-bottom: 15px;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E6ECF4;
    border-radius: 17px;
    padding: 20px;
    min-height: 120px;
    box-shadow: 0 5px 18px rgba(30, 64, 110, 0.06);
}

.metric-label {
    color: #718096;
    font-size: 13px;
    font-weight: 650;
}

.metric-value {
    color: #173A70;
    font-size: 25px;
    font-weight: 800;
    margin-top: 12px;
    overflow-wrap: anywhere;
}

/* Charts */
div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E6ECF4;
    border-radius: 16px;
    padding: 10px;
    box-shadow: 0 4px 15px rgba(30, 64, 110, 0.05);
}

/* Data tables */
div[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 12px;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 42px;
    font-weight: 650;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #174EA6;
    color: white;
}

/* Input fields */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input {
    border-radius: 9px;
}

/* Divider */
hr {
    border-color: #E5EAF2;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 4. LOAD PROJECT FILES
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv("car_data.csv")


@st.cache_data
def load_results():
    return pd.read_csv("model_comparison.csv")


@st.cache_resource
def load_model():
    return joblib.load("used_car_price_model.pkl")


try:
    data = load_data()
    results = load_results()
    model = load_model()

except Exception as error:
    st.error("Unable to load project files.")
    st.exception(error)
    st.stop()


# ==========================================================
# 5. DATA VALIDATION
# ==========================================================

if "selling_price" not in data.columns:
    st.error("The selling_price column is missing.")
    st.stop()

if not hasattr(model, "feature_names_in_"):
    st.error("The saved model does not contain feature names.")
    st.stop()

feature_columns = list(model.feature_names_in_)

missing_features = [
    col for col in feature_columns
    if col not in data.columns
]

if missing_features:
    st.error(f"Missing model features: {missing_features}")
    st.stop()


# ==========================================================
# 6. HELPER FUNCTIONS
# ==========================================================

def money(value):
    return f"₹ {value:,.0f}"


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


def prepare_chart(fig, height=350):

    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="Segoe UI",
            color="#334155",
            size=12
        ),
        margin=dict(
            l=25,
            r=25,
            t=60,
            b=30
        ),
        title_font=dict(
            size=17,
            color="#173A70"
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=13
        )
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


def get_result_column(candidates):

    for column in candidates:
        if column in results.columns:
            return column

    return None


# ==========================================================
# 7. SIDEBAR
# ==========================================================

st.sidebar.markdown(
    """
    <div style="padding:10px 0 20px 0;">
        <h1 style="color:#173A70;font-size:27px;">
            🚘 AutoVision
        </h1>
        <p style="color:#8290A5;font-size:12px;">
            AUTOMOTIVE INTELLIGENCE PLATFORM
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Market Intelligence",
        "Vehicle Explorer",
        "AI Model Laboratory",
        "Smart Price Studio",
        "Insights & Reports"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### 🎛️ Market Filters")

fuel_options = ["All"] + sorted(
    data["fuel"].dropna().astype(str).unique().tolist()
)

trans_options = ["All"] + sorted(
    data["transmission"].dropna().astype(str).unique().tolist()
)

brand_options = ["All"] + sorted(
    data["make"].dropna().astype(str).unique().tolist()
)

selected_fuel = st.sidebar.selectbox(
    "Fuel Type",
    fuel_options
)

selected_trans = st.sidebar.selectbox(
    "Transmission",
    trans_options
)

selected_brand = st.sidebar.selectbox(
    "Brand",
    brand_options
)

filtered = data.copy()

if selected_fuel != "All":
    filtered = filtered[
        filtered["fuel"].astype(str) == selected_fuel
    ]

if selected_trans != "All":
    filtered = filtered[
        filtered["transmission"].astype(str) == selected_trans
    ]

if selected_brand != "All":
    filtered = filtered[
        filtered["make"].astype(str) == selected_brand
    ]


# ==========================================================
# 8. MAIN HEADER
# ==========================================================

st.markdown(
    "<div class='main-title'>Automotive Intelligence</div>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='sub-title'>
    Discover vehicle market trends, explore automotive data
    and estimate used car prices with machine learning.
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# 9. EXECUTIVE OVERVIEW
# ==========================================================

if page == "Executive Overview":

    st.markdown(
        "<div class='section-heading'>Market Overview</div>",
        unsafe_allow_html=True
    )

    if filtered.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    total = len(filtered)
    average = filtered["selling_price"].mean()
    median = filtered["selling_price"].median()
    highest = filtered["selling_price"].max()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("VEHICLES ANALYSED", f"{total:,}")

    with c2:
        metric_card("AVERAGE PRICE", money(average))

    with c3:
        metric_card("MEDIAN PRICE", money(median))

    with c4:
        metric_card("HIGHEST PRICE", money(highest))

    st.markdown(
        "<div class='section-heading'>Market Analytics</div>",
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered,
            x="selling_price",
            nbins=35,
            title="Vehicle Selling Price Distribution",
            color_discrete_sequence=["#2878E8"]
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    with right:

        brand_prices = (
            filtered.groupby("make")["selling_price"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            brand_prices,
            x="selling_price",
            y="make",
            orientation="h",
            title="Average Price by Car Brand",
            color="selling_price",
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed")
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            filtered,
            names="fuel",
            title="Vehicle Distribution by Fuel",
            hole=0.55,
            color_discrete_sequence=px.colors.qualitative.Set2
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    with right:

        fig = px.pie(
            filtered,
            names="transmission",
            title="Transmission Distribution",
            hole=0.55,
            color_discrete_sequence=["#2878E8", "#20A57A"]
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    st.markdown("### Recently Listed Vehicles")

    display_columns = [
        col for col in [
            "make", "model", "year",
            "km_driven", "fuel", "selling_price"
        ]
        if col in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns].head(10),
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# 10. MARKET INTELLIGENCE
# ==========================================================

elif page == "Market Intelligence":

    st.markdown(
        "<div class='section-heading'>Automotive Market Intelligence</div>",
        unsafe_allow_html=True
    )

    if filtered.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            filtered,
            x="km_driven",
            y="selling_price",
            color="fuel",
            hover_data=["make", "model", "year"],
            title="Kilometres Driven vs Selling Price"
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    with right:

        fig = px.scatter(
            filtered,
            x="year",
            y="selling_price",
            color="transmission",
            hover_data=["make", "model"],
            title="Vehicle Age vs Selling Price"
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        fig = px.box(
            filtered,
            x="fuel",
            y="selling_price",
            color="fuel",
            title="Price Variation by Fuel Type"
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    with right:

        fig = px.box(
            filtered,
            x="transmission",
            y="selling_price",
            color="transmission",
            title="Price Variation by Transmission"
        )

        st.plotly_chart(
            prepare_chart(fig),
            use_container_width=True
        )

    st.markdown("### Brand Performance")

    brand_summary = (
        filtered.groupby("make")
        .agg(
            Average_Price=("selling_price", "mean"),
            Vehicle_Count=("selling_price", "count"),
            Highest_Price=("selling_price", "max")
        )
        .reset_index()
        .sort_values("Average_Price", ascending=False)
    )

    st.dataframe(
        brand_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# 11. VEHICLE EXPLORER
# ==========================================================

elif page == "Vehicle Explorer":

    st.markdown(
        "<div class='section-heading'>Explore Available Vehicles</div>",
        unsafe_allow_html=True
    )

    search = st.text_input(
        "🔎 Search by car brand or model",
        placeholder="Example: Honda, Swift, BMW..."
    )

    vehicle_data = filtered.copy()

    if search:

        search_mask = (
            vehicle_data["make"].astype(str).str.contains(
                search, case=False, na=False
            )
            |
            vehicle_data["model"].astype(str).str.contains(
                search, case=False, na=False
            )
        )

        vehicle_data = vehicle_data[search_mask]

    st.write(f"**{len(vehicle_data):,} vehicles found**")

    st.dataframe(
        vehicle_data,
        use_container_width=True,
        hide_index=True
    )

    csv = vehicle_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Vehicle Data",
        data=csv,
        file_name="vehicle_analysis.csv",
        mime="text/csv"
    )


# ==========================================================
# 12. AI MODEL LABORATORY
# ==========================================================

elif page == "AI Model Laboratory":

    st.markdown(
        "<div class='section-heading'>Machine Learning Laboratory</div>",
        unsafe_allow_html=True
    )

    st.write("Compare the trained regression algorithms.")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    r2_col = get_result_column([
        "R2 Score", "R2", "R²", "R2_Score"
    ])

    mae_col = get_result_column([
        "MAE", "Mean Absolute Error"
    ])

    rmse_col = get_result_column([
        "RMSE", "Root Mean Squared Error"
    ])

    model_col = get_result_column([
        "Model", "Algorithm", "Model Name"
    ])

    if r2_col and model_col:

        numeric_r2 = pd.to_numeric(
            results[r2_col],
            errors="coerce"
        )

        valid = numeric_r2.dropna()

        if not valid.empty:

            best_index = valid.idxmax()
            best_name = results.loc[best_index, model_col]

            c1, c2 = st.columns(2)

            with c1:
                metric_card("BEST MODEL", str(best_name))

            with c2:
                metric_card(
                    "BEST R² SCORE",
                    f"{numeric_r2.loc[best_index]:.4f}"
                )

            chart_data = results.copy()
            chart_data[r2_col] = pd.to_numeric(
                chart_data[r2_col],
                errors="coerce"
            )

            fig = px.bar(
                chart_data,
                x=model_col,
                y=r2_col,
                color=model_col,
                title="Model R² Comparison"
            )

            st.plotly_chart(
                prepare_chart(fig),
                use_container_width=True
            )

    error_columns = [
        col for col in [mae_col, rmse_col]
        if col is not None
    ]

    if model_col and error_columns:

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
            prepare_chart(fig),
            use_container_width=True
        )

    st.info(
        "A higher R² and lower MAE/RMSE generally indicate better "
        "performance on the evaluated test data."
    )


# ==========================================================
# 13. SMART PRICE STUDIO
# ==========================================================

elif page == "Smart Price Studio":

    st.markdown(
        "<div class='section-heading'>Smart Vehicle Price Estimator</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Enter the vehicle specifications to estimate its selling price."
    )

    input_values = {}

    with st.form("car_prediction_form"):

        st.markdown("### 🚗 Vehicle Specifications")

        col1, col2 = st.columns(2)

        for index, feature in enumerate(feature_columns):

            source = data[feature].dropna()

            if source.empty:
                st.error(f"No available values for {feature}.")
                st.stop()

            with col1 if index % 2 == 0 else col2:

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
            "✨ ESTIMATE VEHICLE PRICE",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        try:

            prediction = float(model.predict(input_df)[0])

            st.divider()

            st.markdown("### Your Estimated Vehicle Value")

            metric_card(
                "MACHINE LEARNING PRICE ESTIMATE",
                money(prediction)
            )

            st.success(
                "Vehicle price estimation completed successfully."
            )

            st.caption(
                "This estimate is based on the trained machine learning "
                "model and historical vehicle data. It is not a guaranteed "
                "selling price."
            )

        except Exception as error:

            st.error("Unable to generate prediction.")
            st.exception(error)


# ==========================================================
# 14. INSIGHTS AND REPORTS
# ==========================================================

elif page == "Insights & Reports":

    st.markdown(
        "<div class='section-heading'>Business Insights & Reports</div>",
        unsafe_allow_html=True
    )

    if filtered.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "AVERAGE SELLING PRICE",
            money(filtered["selling_price"].mean())
        )

    with c2:
        metric_card(
            "MOST COMMON BRAND",
            str(filtered["make"].mode().iloc[0])
        )

    with c3:
        metric_card(
            "MOST COMMON FUEL",
            str(filtered["fuel"].mode().iloc[0])
        )

    st.markdown("### Brand Market Ranking")

    ranking = (
        filtered.groupby("make")
        .agg(
            Vehicles=("selling_price", "count"),
            Average_Price=("selling_price", "mean")
        )
        .reset_index()
        .sort_values("Vehicles", ascending=False)
        .head(10)
    )

    st.dataframe(
        ranking,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Market Report (CSV)",
        data=csv,
        file_name="autovision_market_report.csv",
        mime="text/csv"
    )


# ==========================================================
# 15. FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#8290A5;
        padding:15px;
        font-size:13px;
    ">
        <b style="color:#173A70;">AutoVision</b><br>
        Intelligent Used Car Price Prediction & Market Analytics<br>
        Built with Python • Streamlit • Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)
