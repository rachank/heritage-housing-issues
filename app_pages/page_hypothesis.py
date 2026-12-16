# Written with help for Claude (Anthropic)
import streamlit as st

def page_hypothesis_body():

    st.write("### Project Hypotheses and Validation")

    st.success(
        "**Hypothesis 1:** houses with a higher overall quality rating sell for more.\n"
        "* **Validated.** OverallQual has the strongest correlation with SalePrice "
        "(Pearson 0.79, Spearman 0.81). On the Sale Price Study page, the box plot shows "
        "the typical price rising with each step up in quality."
    )

    st.success(
        "**Hypothesis 3:** newer houses sell for more than older houses.\n"
        "* **Validated.** YearBuilt has a positive correlation with SalePrice "
        "(Pearson 0.52, Spearman 0.65). Newer houses tend to sell for more, "
        "although older houses vary widely in price."
    )

    