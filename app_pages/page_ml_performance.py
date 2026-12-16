# Adapted from Code Institute Churnometer walkthrough (ML pipeline pages)
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.data_management import load_pkl_file
from src.machine_learning.evaluate_reg import (
    regression_performance,
    regression_evaluation_plots,
)


def page_ml_performance_body():

    # Load the files saved by Notebook 03
    version = "v1"
    file_path = f"outputs/ml_pipeline/predict_price/{version}"
    price_pipe = load_pkl_file(f"{file_path}/regression_pipeline.pkl")
    price_feat_importance = plt.imread(f"{file_path}/features_importance.png")
    X_train = pd.read_csv(f"{file_path}/X_train.csv")
    X_test = pd.read_csv(f"{file_path}/X_test.csv")
    y_train = pd.read_csv(f"{file_path}/y_train.csv")["SalePrice"]
    y_test = pd.read_csv(f"{file_path}/y_test.csv")["SalePrice"]

    st.write("### ML Pipeline: Predict Sale Price")

    # The R2 scores from Notebook 03, cell 11c
    st.success(
        "* The client asked for an R2 score of at least 0.75 on both the train and test sets.\n"
        "* The pipeline meets this requirement: R2 is **0.957** on the train set "
        "and **0.865** on the test set."
    )

    st.write("---")
    st.write("#### ML Pipeline")
    st.write("* The pipeline scales the numbers, then the model predicts the sale price:")
    st.write(price_pipe)

    st.write("---")
    st.write("#### Features the model uses, and their importance")
    st.write(X_train.columns.to_list())
    st.image(price_feat_importance)
    # Check this sentence matches your feature importance in Notebook 03, cell 11e
    st.write("* OverallQual is by far the most important feature, followed by GrLivArea.")

    st.write("---")
    st.write("#### Pipeline performance")
    regression_performance(X_train, y_train, X_test, y_test, price_pipe)
    regression_evaluation_plots(X_train, y_train, X_test, y_test, price_pipe)
    st.write(
        "* In the Actual vs Predicted plots, each dot is a house, and a perfect prediction sits on the red line.\n"
        "* Most dots lie close to the line on both sets, so the model also predicts well for houses it has never seen.\n"
        "* Errors are larger for the most expensive houses, where there is less data to learn from."
    )
    