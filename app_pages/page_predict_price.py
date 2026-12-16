# Adapted from Code Institute Churnometer walkthrough (Prospect Churnometer page)

import streamlit as st
import pandas as pd
from src.data _management import (
    load_house_prices_data,
    load_inherited__houses_data,
    load_pkl_file,
)
from src.machine_learning.predictive_analysis_ui import predict_sale_price


def page_predict_price_body():

    # Load the saved pipeline, and the features it was trained on
    version = "v1"
    file_path = f"outputs/ml_pipeline/predict_price/{version}"
    pipeline = load_pkl_file(f"{file_path}/regression_pipeline.pkl")
    price_features = pd.read_csv(f"{file_path}/X_train.csv").columns.to_list()

    st.write("### Predict House Sale Price")
    st.info(
        "* **Business requirement 2:** the client is interested in predicting the sale price "
        "of her 4 inherited houses, and of any other house in Ames, Iowa."
    )

    # Section 1: Lydia's 4 inherited houses
    st.write("#### Lydia's 4 inherited houses")
    df_inherited = load_inherited_houses_data()
    X_inherited = df_inherited.filter(price_features)
    predictions = predict_sale_price(X_inherited, price_features, pipeline)
    X_inherited["Predicted SalePrice (USD)"] = predictions.round(0)

    # Number the houses 1 to 4 for the client, instead of python's 0 to 3
    X_inherited.index = X_inherited.index + 1

    st.write(X_inherited)
    total = round(predictions.sum())
    st.success(
        f"The total predicted sale price of the 4 houses is **{total:,} US dollars**.")

    st.write("---")

    # Section 2: any house in Ames, from the user's own inputs
    st.write("#### Predict the price of any house in Ames, Iowa")
    st.write("Enter the house's details, then click the button.")
    X_live = DrawInputsWidgets()

    if st.button("Predict Sale Price"):
        price_prediction = predict_sale_price(X_live, price_features, pipeline)
        price = round(price_prediction[0])
        st.success(
            f"The predicted sale price of this house is **{price:,} US dollars**.")


def DrawInputsWidgets():

    # The dataset gives each input box a sensible range and starting value
    df = load_house_prices_data()
    percentageMin, percentageMax = 0.4, 2.0

    # 6 input boxes, in 2 rows of 3
    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)

    # A table with one empty row, filled in by the input boxes
    X_live = pd.DataFrame([], index=[0])

    with col1:
        feature = "OverallQual"
        st_widget = st.number_input(
            label=feature,
            min_value=1,
            max_value=10,
            value=int(df[feature].median()),
            help="Overall quality, from 1 (very poor) to 10 (very excellent)",
        )
    X_live[feature] = st_widget

    with col2:
        feature = "GrLivArea"
        st_widget = st.number_input(
            label=feature,
            min_value=int(df[feature].min() * percentageMin),
            max_value=int(df[feature].max() * percentageMax),
            value=int(df[feature].median()),
            help="Above-ground living area, in square feet",
        )
    X_live[feature] = st_widget

    with col3:
        feature = "YearBuilt"
        st_widget = st.number_input(
            label=feature,
            min_value=int(df[feature].min()),
            max_value=int(df[feature].max()),
            value=int(df[feature].median()),
            help="Year the house was built",
        )
    X_live[feature] = st_widget

    with col4:
        feature = "TotalBsmtSF"
        st_widget = st.number_input(
            label=feature,
            min_value=int(df[feature].min() * percentageMin),
            max_value=int(df[feature].max() * percentageMax),
            value=int(df[feature].median()),
            help="Total basement area, in square feet",
        )
    X_live[feature] = st_widget

    with col5:
        feature = "GarageArea"
        st_widget = st.number_input(
            label=feature,
            min_value=int(df[feature].min() * percentageMin),
            max_value=int(df[feature].max() * percentageMax),
            value=int(df[feature].median()),
            help="Garage size, in square feet (0 if there is no garage)",
        )
    X_live[feature] = st_widget

    with col6:
        feature = "1stFlrSF"
        st_widget = st.number_input(
            label=feature,
            min_value=int(df[feature].min() * percentageMin),
            max_value=int(df[feature].max() * percentageMax),
            value=int(df[feature].median()),
            help="First floor area, in square feet",
        )
    X_live[feature] = st_widget

    return X_live
    
