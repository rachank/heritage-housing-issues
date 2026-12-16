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
- Conventional data analysis - no ML needed for this requirement
- Pearson and Spearman correlation study on full dataset
- Heatmap of correleations between key variables and SalePrice
- Scatter plots of top correlated features vs SalePrice
- Written interpretation accompanying every visualisation 

**BR2 maps to:**
- the supervised machine learning regression tasks
- Scikit-learn pipeline: data cleaning to feature engineering
to scaling to regressor model to predicted price in USD
- Pipeline embedded in dashboard for real time predictions
- .filter method applied to live data to ensure correct feature order and prevent silent prediction errors


## ML Business Case

**Business Objective**

The objective is to build a regression model that accurately predicts house sale prices in Ames, Iowa based on individual house attribute data. This addresses the client's need to price the four inherited properties accurately while lacking the local market knowledge.

**Learning Method**

This ia a supervised machine learning task using regression. It is supervised because the model is being trained on historical data wher ehte actual sale prices are known. It is regression, not classification because the output we want to predict, the sale price, is a continuous numerical value rather than a category.

**Ideal Outcome**
- Provide the client with a reliable data driven tool to price the inherited properties and maximise sale value.

**Model Output**
- A single predicted house price value in USD, produced in real time.

**How Predictions Are Made**
- Client enters house attributes into the dashboard input widget and receives an instant predicted price.

**Success Metrics**
-

**Failure Condisitons**
-

**Training Data**
- 1,460 Ames Iowa sale recors from Kaggle
- Target: SalePrice
- Features: all variables except SalePrice
- Final features are selected based on correclation study - weakly correclated variables will be dropped during feature selection
-

## Dashboard Design


## Unfixed Bugs

- Will be updated during implementation if any are found.


## Deployment

- To be deployed to Heroku upon project completion and details added here upon completion

## Main Data analysis and ML Libraries


## Credits

- Dataset: Code Institute via Kaggle
  https://www.kaggle.com/codeinstitute/housing-prices-data
-

## Acknowledgements

- Project currently still in development

