
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AutoVision | Car Analytics",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #eaf2f0;
}

[data-testid="stSidebar"] {
    background-color: #102d59;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    color: #173e70;
    font-size: 32px;
    font-weight: 800;
    text-align: center;
}

.sub-title {
    color: #61758a;
    text-align: center;
    font-size: 14px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 14px rgba(20,50,70,0.10);
    border: 1px solid #e5eeee;
    min-height: 115px;
}

.metric-label {
    color: #657587;
    font-size: 14px;
    font-weight: 600;
}

.metric-value {
    color: #153b69;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.section-heading {
    color: #173e70;
    font-size: 21px;
    font-weight: 750;
    margin-top: 15px;
}

div[data-testid="stPlotlyChart"] {
    background: white;
    border-radius: 14px;
    padding: 8px;
    box-shadow: 0px 3px 12px rgba(20,50,70,0.08);
}

.stButton button {
    background-color: #1769d2;
    color: white;
    border-radius: 9px;
    border: none;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD DATA AND MODEL
# ==========================================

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

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()


if "selling_price" not in data.columns:
    st.error("The selling_price column is missing from the dataset.")
    st.stop()


feature_columns = list(model.feature_names_in_)

missing_columns = [
    col for col in feature_columns
    if col not in data.columns
]

if missing_columns:
    st.error(f"Missing model features: {missing_columns}")
    st.stop()


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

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


def chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        margin=dict(l=25, r=25, t=55, b=30),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="Arial",
            color="#334155"
        ),
        title_font=dict(
            size=17,
            color="#173e70"
        ),
        hoverlabel=dict(
            bgcolor="white",
            font_size=13
        )
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(
        gridcolor="#edf1f5",
        zeroline=False
    )

    return fig


# ==========================================
# 5. SIDEBAR NAVIGATION AND FILTERS
# ==========================================

st.sidebar.markdown(
    "<h2 style='text-align:center;'>🚘 AutoVision</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "<p style='text-align:center;'>Used Car Intelligence System</p>",
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "ANALYSIS PAGES",
    [
        "Overview",
        "Market Analysis",
        "Model Performance",
        "Price Prediction",
        "Key Insights"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### 🎛️ Dashboard Filters")

fuel_options = ["All"] + sorted(
    data["fuel"].dropna().astype(str).unique().tolist()
)

transmission_options = ["All"] + sorted(
    data["transmission"].dropna().astype(str).unique().tolist()
)

make_options = ["All"] + sorted(
    data["make"].dropna().astype(str).unique().tolist()
)

selected_fuel = st.sidebar.selectbox(
    "Fuel Type", fuel_options
)

selected_transmission = st.sidebar.selectbox(
    "Transmission", transmission_options
)

selected_make = st.sidebar.selectbox(
    "Car Brand", make_options
)

filtered_data = data.copy()

if selected_fuel != "All":
    filtered_data = filtered_data[
        filtered_data["fuel"].astype(str) == selected_fuel
    ]

if selected_transmission != "All":
    filtered_data = filtered_data[
        filtered_data["transmission"].astype(str)
        == selected_transmission
    ]

if selected_make != "All":
    filtered_data = filtered_data[
        filtered_data["make"].astype(str) == selected_make
    ]


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    "<div class='main-title'>🚘 USED CAR PRICE PREDICTION DASHBOARD</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Machine Learning • Automotive Analytics • Intelligent Price Estimation</div>",
    unsafe_allow_html=True
)


# ==========================================
# 7. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown(
        "<div class='section-heading'>Business Overview</div>",
        unsafe_allow_html=True
    )

    total_cars = len(filtered_data)

    avg_price = (
        filtered_data["selling_price"].mean()
        if total_cars else 0
    )

    median_price = (
        filtered_data["selling_price"].median()
        if total_cars else 0
    )

    highest_price = (
        filtered_data["selling_price"].max()
        if total_cars else 0
    )

    best_model_name = "Not available"

    if "R2 Score" in results.columns and not results.empty:
        best_model_name = results.loc[
            results["R2 Score"].idxmax(), "Model"
        ]

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL VEHICLES", f"{total_cars:,}")

    with c2:
        metric_card("AVERAGE PRICE", money(avg_price))

    with c3:
        metric_card("MEDIAN PRICE", money(median_price))

    with c4:
        metric_card("HIGHEST PRICE", money(highest_price))

    st.markdown("### 📊 Market Overview")

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered_data,
            x="selling_price",
            nbins=35,
            title="Used Car Price Distribution",
            labels={
                "selling_price": "Selling Price",
                "count": "Number of Cars"
            },
            color_discrete_sequence=["#2176d2"]
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        brand_data = (
            filtered_data.groupby("make")["selling_price"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            brand_data,
            x="selling_price",
            y="make",
            orientation="h",
            title="Average Selling Price by Brand",
            labels={
                "make": "Car Brand",
                "selling_price": "Average Price"
            },
            color="selling_price",
            color_continuous_scale="Blues"
        )

        fig.update_layout(yaxis=dict(autorange="reversed"))

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        fuel_data = (
            filtered_data.groupby("fuel")["selling_price"]
            .mean()
            .reset_index()
        )

        fig = px.pie(
            fuel_data,
            names="fuel",
            values="selling_price",
            hole=0.55,
            title="Average Price Contribution by Fuel Type"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        trans_data = (
            filtered_data["transmission"]
            .value_counts()
            .reset_index()
        )

        trans_data.columns = ["Transmission", "Count"]

        fig = px.bar(
            trans_data,
            x="Transmission",
            y="Count",
            title="Vehicles by Transmission",
            color="Transmission"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )


# ==========================================
# 8. MARKET ANALYSIS
# ==========================================

elif page == "Market Analysis":

    st.markdown(
        "<div class='section-heading'>Detailed Market Analysis</div>",
        unsafe_allow_html=True
    )

    if filtered_data.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    left, right = st.columns(2)

    with left:

        fig = px.box(
            filtered_data,
            x="fuel",
            y="selling_price",
            color="fuel",
            title="Price Variation by Fuel Type"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        fig = px.box(
            filtered_data,
            x="transmission",
            y="selling_price",
            color="transmission",
            title="Price Variation by Transmission"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        fig = px.scatter(
            filtered_data,
            x="km_driven",
            y="selling_price",
            color="fuel",
            hover_data=["make", "model", "year"],
            title="Kilometres Driven vs Selling Price"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        fig = px.scatter(
            filtered_data,
            x="year",
            y="selling_price",
            color="transmission",
            hover_data=["make", "model"],
            title="Manufacturing Year vs Selling Price"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    st.markdown("### Brand Comparison")

    brand_summary = (
        filtered_data.groupby("make")
        .agg(
            Average_Price=("selling_price", "mean"),
            Vehicle_Count=("selling_price", "count"),
            Maximum_Price=("selling_price", "max")
        )
        .sort_values("Average_Price", ascending=False)
        .reset_index()
    )

    st.dataframe(
        brand_summary,
        use_container_width=True
    )


# ==========================================
# 9. MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.markdown(
        "<div class='section-heading'>Machine Learning Performance</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Comparison of the regression algorithms trained for used car price prediction."
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    if "R2 Score" in results.columns:

        best_row = results.loc[results["R2 Score"].idxmax()]

        c1, c2 = st.columns(2)

        with c1:
            metric_card(
                "BEST PERFORMING MODEL",
                str(best_row["Model"])
            )

        with c2:
            metric_card(
                "BEST R² SCORE",
                f"{best_row['R2 Score']:.4f}"
            )

        fig = px.bar(
            results,
            x="Model",
            y="R2 Score",
            color="Model",
            title="R² Score Comparison"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    metric_columns = [
        col for col in ["MAE", "RMSE"]
        if col in results.columns
    ]

    if metric_columns:

        metric_data = results.melt(
            id_vars=["Model"],
            value_vars=metric_columns,
            var_name="Metric",
            value_name="Error"
        )

        fig = px.bar(
            metric_data,
            x="Model",
            y="Error",
            color="Metric",
            barmode="group",
            title="Regression Error Comparison"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    st.info(
        "MAE and RMSE measure prediction error; lower values are generally better. "
        "R² measures how much variation in the target is explained by the model."
    )


# ==========================================
# 10. PRICE PREDICTION
# ==========================================

elif page == "Price Prediction":

    st.markdown(
        "<div class='section-heading'>Intelligent Car Price Estimator</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Enter the vehicle specifications to estimate its selling price."
    )

    input_values = {}

    with st.form("prediction_form"):

        st.markdown("### 🚗 Vehicle Information")

        col1, col2 = st.columns(2)

        for i, feature in enumerate(feature_columns):

            source = data[feature].dropna()

            if source.empty:
                st.error(f"No training values found for {feature}.")
                st.stop()

            with col1 if i % 2 == 0 else col2:

                if pd.api.types.is_numeric_dtype(data[feature]):

                    minimum = float(source.min())
                    maximum = float(source.max())
                    default = float(source.median())

                    if minimum == maximum:
                        value = st.number_input(
                            feature,
                            value=default,
                            key=f"pred_{feature}"
                        )
                    else:
                        value = st.number_input(
                            feature,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            key=f"pred_{feature}"
                        )

                    if pd.api.types.is_integer_dtype(data[feature]):
                        value = int(value)

                else:

                    options = sorted(
                        source.astype(str).unique().tolist()
                    )

                    value = st.selectbox(
                        feature,
                        options,
                        key=f"pred_{feature}"
                    )

                input_values[feature] = value

        submitted = st.form_submit_button(
            "🔍 ESTIMATE CAR PRICE",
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

            st.markdown("### Prediction Result")

            metric_card(
                "ESTIMATED SELLING PRICE",
                money(prediction)
            )

            st.success(
                "Your car price prediction has been generated successfully!"
            )

            st.caption(
                "The predicted value is a machine-learning estimate "
                "based on the historical dataset. Actual market prices may vary."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ==========================================
# 11. KEY INSIGHTS
# ==========================================

elif page == "Key Insights":

    st.markdown(
        "<div class='section-heading'>Important Automotive Insights</div>",
        unsafe_allow_html=True
    )

    if filtered_data.empty:
        st.warning("No vehicles match the selected filters.")
        st.stop()

    average_price = filtered_data["selling_price"].mean()

    most_common_brand = (
        filtered_data["make"].mode().iloc[0]
    )

    most_common_fuel = (
        filtered_data["fuel"].mode().iloc[0]
    )

    most_common_transmission = (
        filtered_data["transmission"].mode().iloc[0]
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("MOST COMMON BRAND", str(most_common_brand))

    with c2:
        metric_card("POPULAR FUEL TYPE", str(most_common_fuel))

    with c3:
        metric_card(
            "POPULAR TRANSMISSION",
            str(most_common_transmission)
        )

    st.markdown("### Market Summary")

    st.write(
        f"""
        - Number of vehicles in current selection: **{len(filtered_data):,}**
        - Average selling price: **{money(average_price)}**
        - Highest selling price: **{money(filtered_data['selling_price'].max())}**
        - Lowest selling price: **{money(filtered_data['selling_price'].min())}**
        """
    )

    st.markdown("### Top 10 Car Brands")

    top_brands = filtered_data["make"].value_counts().head(10)

    fig = px.bar(
        x=top_brands.index,
        y=top_brands.values,
        labels={
            "x": "Brand",
            "y": "Number of Vehicles"
        },
        title="Most Frequently Listed Car Brands",
        color=top_brands.values,
        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        chart_layout(fig),
        use_container_width=True
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <p style="text-align:center;color:#718096;font-size:13px;">
    AutoVision | Used Car Price Prediction System<br>
    Developed using Python, Streamlit and Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)
