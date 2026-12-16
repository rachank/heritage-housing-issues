# Adapted from Code Insistute Churnometer walkthrough, written with help from Claude (Anthropic)
import streamlit as st

def page_summary_body():
    st.write("### Quick Project Summary")

    st.info(
        "**Project Terms & Jargon**\n"
        "* **Sale price** is the price a house sold for, in US dollars (USD).\n"
        "* **Features** (or attributes) are a house's characteristics, such as its size, quality and age.\n"
        "* A **regression model** is an ML model that predicts a number, here the sale price.\n"
        "* A **pipeline** is a set of steps that clean the data and make a prediction in one go.\n"
        "* The **R2 score** measures how well the model predicts: 1 is perfect, and the client asked for at least 0.75.\n\n"
        "**Project Dataset**\n"
        "* The dataset holds 1,460 house sales in Ames, Iowa, USA, each with 23 house features and the sale price. "
        "It also includes the 4 houses Lydia inherited."
    )

    st.write(
        "* For more information, read the "
        "[Project README file](https://github.com/rachank/heritage-housing-issues/blob/main/README.md)."
    )

    st.success(
        "The project has 2 business requirements:\n"
        "* 1 - The client is interested in discovering how house attributes correlate with sale price. "
        "She expects data visualisations of the correlated variables against the sale price.\n"
        "* 2 - The client is interested in predicting the sale price of her 4 inherited houses, "
        "and of any other house in Ames, Iowa."
    )