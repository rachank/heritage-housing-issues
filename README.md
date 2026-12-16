# Heritage Housing Issues

## Project Overview
- Client: Lydia Doe inherited 4 houses in Ames, Iowa, USA. She is from Belgium and has no knowledge of the local property market, so there is a risk of undervaluing or overvaluing the properties without further local information.
- This project creates a web dashboard that uses machine learning to predict house sale prices in Ames, Iowa.
- The Live App: https://heritage-housing-issues-rach-dc5416c22937.herokuapp.com/
- Repository: https://github.com/rachank/heritage-housing-issues
- This is a resubmission. Because the originally submitted repository must not be changed, the project was rebuilt in this new repository and deployed to a new Heroku app.


## Dataset Summary
- Source: [Code Institute on Kaggle](https://www.kaggle.com/codeinstitute/housing-prices-data)
- 1,460 house sale records from Ames, Iowa, USA
- Each record has 23 house features and the sale price (24 columns): 20 numeric and 4 text columns
- The target variable is SalePrice, in US dollars (USD), ranging from 34,900 to 755,000
- About 10% of all cells are missing; the ML pipeline fills or drops them
- The dataset also includes the 4 houses Lydia inherited, without a sale price

| Variable | Short form spelled out | Meaning | Units or values |
| --- | --- | --- | --- |
| 1stFlrSF | First Floor Square Feet | Area of the first floor | 334 to 4692 sq ft |
| 2ndFlrSF | Second Floor Square Feet | Area of the second floor (0 = no second floor) | 0 to 2065 sq ft |
| BedroomAbvGr | Bedrooms Above Grade | Bedrooms above ground, not counting basement bedrooms | 0 to 8 |
| BsmtExposure | Basement Exposure | Walkout or garden-level basement walls | Gd good, Av average, Mn minimum, No no exposure, None no basement |
| BsmtFinType1 | Basement Finished Type 1 | Rating of the basement's finished area | GLQ good living quarters, ALQ average living quarters, BLQ below-average living quarters, Rec average rec room, LwQ low quality, Unf unfinished, None no basement |
| BsmtFinSF1 | Basement Finished Square Feet 1 | Finished basement area | 0 to 5644 sq ft |
| BsmtUnfSF | Basement Unfinished Square Feet | Unfinished basement area | 0 to 2336 sq ft |
| TotalBsmtSF | Total Basement Square Feet | Total basement area | 0 to 6110 sq ft |
| GarageArea | Garage Area | Garage size | 0 to 1418 sq ft |
| GarageFinish | Garage Finish | Interior finish of the garage | Fin finished, RFn rough finished, Unf unfinished, None no garage |
| GarageYrBlt | Garage Year Built | Year the garage was built | 1900 to 2010 |
| GrLivArea | Ground Living Area | Above-ground living area | 334 to 5642 sq ft |
| KitchenQual | Kitchen Quality | Kitchen quality | Ex excellent, Gd good, TA typical/average, Fa fair, Po poor |
| LotArea | Lot Area | Lot size | 1300 to 215245 sq ft |
| LotFrontage | Lot Frontage | Length of street connected to the property | 21 to 313 ft |
| MasVnrArea | Masonry Veneer Area | Masonry veneer area | 0 to 1600 sq ft |
| EnclosedPorch | Enclosed Porch | Enclosed porch area | 0 to 286 sq ft |
| OpenPorchSF | Open Porch Square Feet | Open porch area | 0 to 547 sq ft |
| OverallCond | Overall Condition | Overall condition of the house | 1 very poor to 10 very excellent |
| OverallQual | Overall Quality | Overall material and finish quality | 1 very poor to 10 very excellent |
| WoodDeckSF | Wood Deck Square Feet | Wood deck area | 0 to 736 sq ft |
| YearBuilt | Year Built | Original construction year | 1872 to 2010 |
| YearRemodAdd | Year Remodelled or Added to | Year of the last remodel or addition (same as YearBuilt if none) | 1950 to 2010 |
| SalePrice | Sale Price | The price the house sold for (the target) | 34,900 to 755,000 US dollars |

## Business Requirements
- 2 requirements outlined:

**1 - Correlation Study**
- The client wants to know which house attributes correlate with the sale price
- Requires data visualisations of the correlated variables against the sale price

**2 - Price Prediction**
- The client requires predicted sale prices for her 4 inherited houses in Ames, Iowa
- The client wants to predict the price of any house in Ames, Iowa


**User Stories**

- As the client I want to understand what drives property value in Ames, Iowa, through the correlation between sale price and house features.
- As the client I want to predict the sale price of my 4 inherited houses, in order to make informed selling decisions.
- As the client I want to predict the price of any house in Ames, Iowa, in order to have a valuation tool for the future.


**Project Epics (CRISP-DM)**

- Information gathering and collection of data
- Data visualisation, cleaning and preparation
- Model training, optimisation and validation
- Dashboard planning, designing and development
- Dashboard deployment and release


## Hypothesis and Validation

**Hypothesis 1**

- Claim: A higher overall quality rating leads to a higher sale price
- Validation: Pearson and Spearman correlation of OverallQual with SalePrice. Confirmed if the Pearson correlation is 0.5 or more
- Conclusion: Confirmed. OverallQual has the strongest correlation with SalePrice (Pearson 0.79, Spearman 0.81). The box plot on the dashboard shows the typical price rising with each step up in quality

**Hypothesis 2**

- Claim: Above-ground living area (GrLivArea) is one of the top 3 predictors of price
- Validation: Pearson and Spearman correlation of GrLivArea with SalePrice, ranked against all other variables
- Conclusion: Confirmed. GrLivArea is the second most correlated variable (Pearson 0.71, Spearman 0.73)

**Hypothesis 3**

- Claim: Newer houses sell for more than older houses
- Validation: Pearson and Spearman correlation of YearBuilt with SalePrice, and a scatter plot. Confirmed if the correlation is positive
- Conclusion: Confirmed. YearBuilt has a positive correlation with SalePrice (Pearson 0.52, Spearman 0.65). Newer houses tend to sell for more, although older houses vary widely in price

**Further findings**

- The ML model agrees with all three hypotheses: its three most important features are OverallQual (0.43), GrLivArea (0.21) and YearBuilt (0.11), in that order.
- TotalBsmtSF and 1stFlrSF are strongly linked to each other (0.83), because a basement is usually the same size as the floor above.
- Kitchen quality also matters: a typical kitchen (KitchenQual_TA) goes with lower prices, and an excellent one with higher prices.

## Rationale

**BR1 maps to:**
- Conventional data analysis: no ML is needed for this requirement
- Pearson and Spearman correlation study on the full dataset
- Heatmap of the correlations between the key variables and SalePrice
- Scatter plots (and a box plot for OverallQual) of the top correlated features against SalePrice
- A written interpretation accompanying every visualisation

**BR2 maps to:**
- A supervised machine learning regression task
- A scikit-learn pipeline: data cleaning, encoding, scaling, feature selection and a regressor model, giving a predicted price in USD
- The pipeline is loaded in the dashboard for real-time predictions
- The `.filter` method is applied to live data to ensure the correct feature order and prevent silent prediction errors


## ML Business Case

**Business Objective**

The objective is to build a regression model that accurately predicts house sale prices in Ames, Iowa, based on individual house attributes. This addresses the client's need to price her four inherited properties accurately without local market knowledge.

**Learning Method**

This is a supervised machine learning task using regression. It is supervised because the model is trained on historical data where the actual sale prices are known. It is regression, not classification, because the output we want to predict, the sale price, is a continuous number rather than a category.

**Ideal Outcome**
- Provide the client with a reliable, data-driven tool to price the inherited properties and maximise their sale value.

**Model Output**
- A single predicted house price in USD, produced in real time.

**How Predictions Are Made**
- The client enters house attributes into the dashboard's input widgets and receives an instant predicted price.

**Success Metrics**
- An R2 score of at least 0.75 on both the train set and the test set, as agreed with the client.

**Failure Conditions**
- The model fails if the R2 score is below 0.75 on the train set or the test set.

**Training Data**
- 1,460 Ames, Iowa sale records from Kaggle
- Target: SalePrice
- Features: all variables except SalePrice. EnclosedPorch and WoodDeckSF are dropped, because about 90% of their values are missing
- Split: 80% train set, 20% test set

**Results**
- Six regression algorithms were compared with default settings. ExtraTreesRegressor gave the best R2, and was tuned with a grid search. The best settings were n_estimators=100 (the number of trees), max_depth=10 and min_samples_split=5.
- The pipeline's feature selection kept 6 features: OverallQual, GrLivArea, YearBuilt, TotalBsmtSF, GarageArea and 1stFlrSF. These are the same 6 variables the correlation study found most correlated with SalePrice. OverallQual alone accounts for almost half of the model's decisions (importance 0.43), followed by GrLivArea (0.21).
- R2 is 0.957 on the train set and 0.865 on the test set, so the success metric is met. On unseen houses, predictions are off by about 19,000 US dollars on average.
- The predicted prices of Lydia's 4 houses are 129,656, 152,664, 165,072 and 179,426 US dollars, a total of 626,818 US dollars.

## Dashboard Design

The dashboard is a Streamlit app with 5 pages, selected from the sidebar menu.

**Page 1: Project Summary**
- Project terms and jargon, a description of the dataset, a link to this README, and the two business requirements

**Page 2: Sale Price Study (BR1)**
- A checkbox to inspect the first 10 rows of the data
- The 6 variables most correlated with SalePrice, and the study's conclusions
- A checkbox to show a plot of each variable against SalePrice, with an interpretation under each plot
- A checkbox to show a correlation heatmap, with an interpretation

**Page 3: Predict Sale Price (BR2)**
- A table of Lydia's 4 inherited houses with each predicted price, and the total
- 6 input widgets (one per feature the model uses) and a button to predict the price of any house in Ames

**Page 4: Project Hypothesis and Validation**
- Each of the 3 hypotheses, how it was validated, and the result

**Page 5: ML: Predict Sale Price**
- A statement that the pipeline meets the R2 requirement, with its scores
- The pipeline steps
- The features the model uses, and the feature importance plot
- The performance on the train and test sets (R2, mean absolute error, mean squared error and its root), with Actual vs Predicted plots and their interpretation

## Fixed Bugs

| Problem | Cause | Fix |
| --- | --- | --- |
| `numpy==1.26.1` would not install | Python 3.13 is too new for some course packages | Rebuilt the virtual environment with Python 3.12 |
| `ppscore` failed to install (`pkg_resources` error) | The package is too old for current setuptools | Removed it from requirements.txt; the correlation study alone meets the requirement |
| Heroku: existing `venv/` directory found | The virtual environment had been committed to GitHub | Added `venv/` to `.gitignore` and ran `git rm --cached -r venv/` |
| Heroku: slug too large (over 500 MB) | Notebooks and the large xgboost package were included | Added notebooks to `.slugignore` and removed xgboost from requirements.txt |
| `No module named 'six'` when downloading from Kaggle | The Kaggle tool needs a helper package that was not installed | `pip install six` |
| `No module named 'pkg_resources'` when loading ydata-profiling | Python 3.12 no longer adds setuptools to a new virtual environment | `pip install "setuptools<81"` |
| `cannot import name 'display' from 'IPython.core.display'` | IPython 9 moved `display`, but ydata-profiling still looks in the old place | `pip install "ipython<9"` |
| `No module named 'ipywidgets'` when showing the profile report | ydata-profiling draws its report with ipywidgets but does not install it | `pip install ipywidgets` |
| No plots appeared after the profile report | The profile report switched matplotlib to a background mode | Added `%matplotlib inline` to the plotting cell |
| `FileNotFoundError` for HousePricesRecords.csv | A typo in the saved file name | Corrected the name and deleted the misspelled file |
| `'list' object has no attribute 'sort_values'` | A long instruction split across two lines | Wrapped it in round brackets so Python reads it as one instruction |
| `NameError: name 'corr_spearman' is not defined` | A typo created the variable as `corr_spearment` | Corrected the spelling |
| `IndentationError` after `try:` | A leftover template code box containing only comments | Deleted the unused template cell |
| `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.1` on the dashboard | Streamlit uses pyarrow to draw tables, and the newest pyarrow needs NumPy 2 | Installed `pyarrow==17.0.0` and added it to requirements.txt |
| The dashboard could not find the `src` folder | The folder had been created as `scr` | Renamed it to `src` |
| `SyntaxError` and `ImportError` on the Predict page | Typos in names (a space, a double underscore, a hyphen) | Corrected the names to match the code exactly |


## Unfixed Bugs

- VS Code's Flake8 checker flags notebook-only commands (lines starting with `!` or `%`, such as `%matplotlib inline`) as "invalid syntax" (E999). These lines are valid in Jupyter, and every notebook runs from top to bottom without errors.
- feature-engine 1.6.1 prints `FutureWarning: is_categorical_dtype is deprecated` many times during modelling, because it uses a pandas function due to be removed in a future version. It does not affect the results.

## Deployment

The app is live on Heroku: https://heritage-housing-issues-rach-dc5416c22937.herokuapp.com/

**Steps to deploy:**
1. Log in to Heroku and create a new app.
2. On the Deploy tab, select GitHub as the deployment method.
3. Search for the repository name and click Connect.
4. Select the main branch and click Deploy Branch.
5. When the build has finished, click Open App.

**Notes:**
- The Python version (3.12) is set in the `.python-version` file, which Heroku reads instead of a `runtime.txt` file.
- The `Procfile` runs `setup.sh` and then `streamlit run app.py`.
- The `.slugignore` file leaves out files the app does not need, such as the notebooks, to keep the app under Heroku's size limit.
- `pyarrow==17.0.0` is pinned in requirements.txt so that it works with `numpy==1.26.1`.


## Main Data Analysis and ML Libraries

- **pandas:** loading the CSV files, inspecting the data, one-hot encoding and correlations
- **NumPy:** maths behind the other libraries, such as the square root in the evaluation
- **matplotlib and seaborn:** scatter plots, box plots, the heatmap, the feature importance plot and the Actual vs Predicted plots
- **ydata-profiling:** the data profile report in the Sale Price Study notebook
- **feature-engine:** pipeline steps to drop columns, fill missing values and encode categories
- **scikit-learn:** the pipeline, scaling, feature selection, the regression models, the train and test split, the grid search and the R2 score
- **joblib:** saving the trained pipeline and loading it in the dashboard
- **Streamlit:** the dashboard
- **kaggle:** downloading the dataset from Kaggle


## Credits

- **Dataset:** Code Institute, via Kaggle (https://www.kaggle.com/codeinstitute/housing-prices-data)
- **Repository template:** Code Institute's Heritage Housing Issues template
- **Data Collection notebook:** adapted from the Churnometer Data Collection notebook (Kaggle download, loading, inspecting and saving the data)
- **Sale Price Study notebook:** adapted from the Churnometer Churned Customer Study notebook (one-hot encoding, Pearson and Spearman correlation, combining the top 5 of each, and a plotting function called in a loop)
- **Modelling notebook:** the pipeline structure, search, refit and saving of files are adapted from the Churnometer Predict Tenure notebook. CategoricalImputer and MeanMedianImputer were added for this dataset, which has missing values (the Churnometer data had almost none), using tools from the course's feature-engine lesson
- **Search and evaluation code:** the HyperparameterOptimizationSearch class and the regression evaluation functions come from Code Institute's Scikit-learn lesson, as used in the Churnometer
- **Dashboard:** the MultiPage class, the app.py structure and the input widgets are adapted from the Churnometer dashboard and its Prospect Churnometer page
- **AI assistance:** code and documentation were written and explained with the help of an AI assistant (Claude, by Anthropic). All conclusions and interpretations are my own


## Acknowledgements

- Code Institute, for the course content and the Churnometer walkthrough project
- Code Institute's Student Care team, for the extension to complete this resubmission, very much appreciated. 
