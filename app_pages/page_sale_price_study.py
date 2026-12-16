# Adapted from Code Institute Churnometer walkthrough, written with help from Claude (Anthropic)
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_management import load_house_prices_data

sns.set_style("whitegrid")


def page_sale_price_study_body():

    df = load_house_prices_data()

    # The variables most correlated with SalePrice (Notebook 02, cell 5d)
    vars_to_study = ["1stFlrSF", "GarageArea", "GrLivArea",
                     "OverallQual", "TotalBsmtSF", "YearBuilt"]

    # What each plot shows, written underneath it
    plot_notes = {
        "1stFlrSF": "Houses with a larger first floor tend to sell for more.",
        "GarageArea": "Bigger garages go with higher prices. Houses with no garage (0) tend to sell for less.",
        "GrLivArea": "More above-ground living space means a higher price. A few very large houses sold for less than expected.",
        "OverallQual": "The typical price rises with every step up in quality, and the top ratings sell for far more.",
        "TotalBsmtSF": "Larger basements go with higher prices.",
        "YearBuilt": "Newer houses tend to sell for more, although older houses vary widely in price.",
    }

    st.write("### House Sale Price Study")
    st.info(
        "* **Business requirement 1:** the client is interested in discovering how house "
        "attributes correlate with sale price. She expects data visualisations of the "
        "correlated variables against the sale price."
    )

    # Let the user look at the data itself
    if st.checkbox("Inspect the house sales data"):
        st.write(
            f"* The dataset has {df.shape[0]} rows and {df.shape[1]} columns. "
            "These are the first 10 rows."
        )
        st.write(df.head(10))

    st.write("---")

    st.write(
        "A correlation study (Pearson and Spearman methods) found the variables most "
        f"correlated with SalePrice: **{', '.join(vars_to_study)}**."
    )
    st.success(
        "**Conclusions:**\n"
        "* Overall quality has the strongest link with sale price: better-quality houses sell for clearly more.\n"
        "* Size matters: more living space, and larger basements, first floors and garages, go with higher prices.\n"
        "* Newer houses tend to sell for more.\n"
        "* This answers business requirement 1."
    )

    # One plot per variable, each with its interpretation underneath
    if st.checkbox("Sale price per correlated variable"):
        for col in vars_to_study:
            plot_vs_saleprice(df, col)
            st.write(f"* {plot_notes[col]}")

    # Heatmap of the correlations, with its interpretation underneath
    if st.checkbox("Correlation heatmap"):
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            df[vars_to_study + ["SalePrice"]].corr(method="spearman"),
            annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax,
        )
        ax.set_title("Spearman correlation: top variables and SalePrice")
        st.pyplot(fig)
        st.write(
            "* All six variables rise with SalePrice, with correlations between 0.58 and 0.81. "
            "OverallQual is the strongest.\n"
            "* Some variables are also linked to each other, such as TotalBsmtSF and 1stFlrSF, "
            "because a basement is usually the same size as the first floor."
        )


# Box plot for ratings and categories, scatter plot for other numbers
def plot_vs_saleprice(df, col, target="SalePrice"):
    fig, ax = plt.subplots(figsize=(8, 4))
    if df[col].dtype == "object" or df[col].nunique() <= 10:
        sns.boxplot(data=df, x=col, y=target, ax=ax)
    else:
        sns.scatterplot(data=df, x=col, y=target, alpha=0.5, ax=ax)
    ax.set_title(f"{col} vs {target}", fontsize=14)
    st.pyplot(fig)

