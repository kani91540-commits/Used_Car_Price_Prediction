

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="AutoVision Premium",
    page_icon="🚘",
    layout="wide"
)

# PREMIUM WHITE UI DESIGN

st.markdown("""
<style>
.stApp {
    background-color: #F5F7FB;
}
</style>
""", unsafe_allow_html=True)

# Continue with your dashboard code below

# ==========================================
# PREMIUM WHITE UI DESIGN
# ==========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #F5F7FB;
    color: #182B45;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

/* Hide Streamlit default header */
header[data-testid="stHeader"] {
    background: rgba(255,255,255,0);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E8EDF4;
}

[data-testid="stSidebar"] > div {
    padding-top: 25px;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #173A70;
}

/* Main titles */
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #173A70;
    letter-spacing: -1px;
}

.sub-title {
    color: #738197;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    font-size: 23px;
    font-weight: 750;
    color: #173A70;
    margin: 20px 0 15px 0;
}

/* KPI cards */
.metric-card {
    background: linear-gradient(
        145deg,
        #FFFFFF,
        #F9FBFF
    );
    border: 1px solid #E7EDF5;
    border-radius: 18px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(30, 64, 110, 0.055);
    transition: 0.2s ease;
}

.metric-card:hover {
    border-color: #A9C9F5;
    box-shadow: 0 9px 24px rgba(37, 99, 235, 0.10);
}

.metric-label {
    color: #718096;
    font-size: 13px;
    font-weight: 650;
    letter-spacing: 0.4px;
}

.metric-value {
    color: #173A70;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
    letter-spacing: -0.6px;
}

/* Charts */
div[data-testid="stPlotlyChart"] {
    background: #FFFFFF;
    border: 1px solid #E8EDF4;
    border-radius: 18px;
    padding: 12px;
    box-shadow: 0 5px 18px rgba(30, 64, 110, 0.045);
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 14px;
    border: 1px solid #E8EDF4;
    overflow: hidden;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(
        110deg,
        #2563EB,
        #174EA6
    );
    color: white;
    border: none;
    border-radius: 11px;
    min-height: 43px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #174EA6;
    color: white;
    border: none;
}

/* Input fields */
.stSelectbox, .stNumberInput, .stTextInput {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #E7EDF5;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Page content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

</style>
""", unsafe_allow_html=True)
