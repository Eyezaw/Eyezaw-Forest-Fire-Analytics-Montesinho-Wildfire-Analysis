# Forest Fire Analytics and Prevention: A Data Science Project

## 1. Project Overview

Forest fires pose significant environmental, economic, and social challenges. Understanding the environmental and weather conditions associated with fire behaviour can help support forest monitoring, prevention planning, and resource allocation.

This project applies data analysis and machine learning techniques to historical forest fire data from Montesinho Natural Park, Portugal. It explores relationships between weather conditions, fire-weather indices, geographical factors, and burned area.

The project also develops regression and classification models to investigate whether historical environmental observations can help explain and identify higher-severity fire events.

**Project methodology:** CRISP-DM (Cross-Industry Standard Process for Data Mining).

## 2. Business Problem

Forest management teams need better insights into the environmental and weather conditions associated with larger forest fires.

The project investigates how historical fire data can be used to:

- Understand patterns in forest fire occurrences and burned areas.
- Identify environmental and weather-related factors associated with fire severity.
- Estimate burned area using regression models.
- Identify potentially higher-severity fire events through classification.
- Support evidence-based forest monitoring and resource planning.

## 3. Project Objectives

1. Explore and understand historical forest fire data.
2. Identify patterns and relationships between environmental conditions and burned area.
3. Clean and prepare the dataset for statistical analysis and machine learning.
4. Develop and compare regression models for predicting burned area.
5. Apply Ridge and Lasso regularization.
6. Develop a Logistic Regression classification model for higher-severity fire events.
7. Evaluate model performance and identify limitations.
8. Provide recommendations for forest fire prevention and resource management.

## 4. Dataset Description

The project uses the **Forest Fires dataset** from the UCI Machine Learning Repository.

The dataset contains 517 historical forest fire observations recorded in Montesinho Natural Park, Portugal, between 2000 and 2003.

It includes 13 variables covering geographical coordinates, seasonal information, weather conditions, fire-weather indices, and burned area.

### Dataset Variables

| Variable | Description |
|---|---|
| X, Y | Geographical grid coordinates |
| month | Month of the year |
| day | Day of the week |
| FFMC | Fine Fuel Moisture Code |
| DMC | Duff Moisture Code |
| DC | Drought Code |
| ISI | Initial Spread Index |
| temp | Temperature in Celsius |
| RH | Relative humidity |
| wind | Wind speed |
| rain | Rainfall |
| area | Burned area in hectares |

**Dataset source:** [UCI Machine Learning Repository – Forest Fires](https://archive.ics.uci.edu/dataset/162/forest%2Bfires)

## 5. Tools and Technologies

The following tools and Python libraries were used:

- **Python:** Main programming language.
- **Jupyter Notebook:** Data analysis and experimentation.
- **Pandas:** Data manipulation and cleaning.
- **NumPy:** Numerical operations.
- **Matplotlib:** Data visualization.
- **Seaborn:** Statistical visualization.
- **SciPy:** Statistical analysis.
- **Scikit-learn:** Regression, classification, preprocessing, and model evaluation.
- **Statsmodels:** Statistical modelling and regression diagnostics.
- **Git and GitHub:** Version control and project hosting.

## 6. Methodology: CRISP-DM

The project follows six phases of the CRISP-DM methodology.

### Phase 1: Business Understanding
- Defined the forest fire management problem.
- Established project objectives and business success criteria.
- Identified the analytical requirements.

### Phase 2: Data Understanding
- Examined dataset structure and variable descriptions.
- Investigated missing values and duplicate observations.
- Conducted exploratory data analysis.
- Examined distributions, correlations, and seasonal patterns.

### Phase 3: Data Preparation
- Identified and removed four duplicate observations.
- Confirmed that no missing values remained.
- Investigated outliers using boxplots and the Interquartile Range (IQR) method.
- Applied a logarithmic transformation using `log1p()` to reduce the skewness of burned area.
- Applied one-hot encoding to categorical variables.
- Created a binary classification target called `high_risk`.

### Phase 4: Modelling

**Regression models:**
- Simple Linear Regression.
- Multiple Linear Regression (OLS).
- Improved Multiple Linear Regression with polynomial and interaction features.
- Quadratic OLS Regression.
- Ridge Regression.
- Lasso Regression.

**Classification model:**
- Logistic Regression for identifying higher-severity burned-area observations.

The classification target was defined using a threshold of 15.34 hectares, based on the 75th percentile of positive burned-area observations.

The data was split into 80% training and 20% testing sets. Feature scaling was performed using StandardScaler, fitted on the training data to prevent data leakage.

### Phase 5: Evaluation

Regression models were evaluated using:
- Mean Absolute Error (MAE).
- Mean Squared Error (MSE).
- Root Mean Squared Error (RMSE).
- R-squared.

Classification was evaluated using:
- Confusion Matrix.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

Regression diagnostics included residual analysis, Q-Q plots, and Cook's Distance.

### Phase 6: Deployment

A proposed deployment strategy was developed to demonstrate how analytical findings could support forest fire monitoring, prevention planning, and resource allocation.

The models are considered exploratory decision-support tools rather than operational fire-warning systems.

## 7. Key Findings

### Exploratory Data Analysis

- The original dataset contained 517 observations and 13 variables.
- Four duplicate records were identified and removed, leaving 513 observations.
- No missing values were detected.
- The burned-area variable was strongly positively skewed.
- August and September accounted for approximately 68.9% of recorded observations.
- Temperature had the strongest positive correlation with burned area, although the relationship was weak (r = 0.10).
- Most individual numerical predictors demonstrated weak linear relationships with burned area.

### Data Transformation

The logarithmic transformation reduced the skewness of burned area from 12.8022 to 1.2194, improving its distribution for regression experiments.

### Regression Results

Lasso Regression achieved the best overall performance among the evaluated regression models on selected test metrics:

- RMSE: 1.2651
- R-squared: 0.0420

However, all regression models demonstrated limited predictive power.

### Classification Results

The Logistic Regression model was evaluated at two classification thresholds:

- At 0.5, precision was 13.89% and recall was 35.71%.
- At 0.2, precision was 15.05% and recall increased to 100%.

The adjusted threshold identified all 14 higher-severity observations in the test set but generated 79 false positives.

The ROC-AUC was approximately 0.576, indicating weak discriminatory ability.

## 8. Project Limitations

- The dataset contains a relatively small number of observations.
- The data represents one geographical location in Portugal.
- Several potentially important environmental variables are unavailable.
- Burned area is highly skewed and contains many zero values.
- Some predictors exhibit potential multicollinearity.
- Regression models have low explanatory power.
- The classification model generates numerous false positive predictions.
- The models have not been externally validated using independent geographical datasets.

Consequently, the models should not be used independently for operational fire-risk decisions.

## 9. Recommendations

1. Collect additional environmental data, including vegetation density, elevation, and fuel moisture.
2. Expand the dataset with observations from different geographical locations and fire seasons.
3. Investigate additional feature engineering and alternative modelling techniques.
4. Improve classification performance by addressing class imbalance and evaluating classification thresholds.
5. Monitor model performance as new observations become available.
6. Combine analytical findings with current weather information, field observations, and expert knowledge.
7. Conduct external validation before considering operational deployment.

## 10. Repository Structure

```text
Forest_Fires_Project/
│
├── Forest_Fires.ipynb
├── forestfires.csv
├── forestfires.names
└── README.md
```

## 11. How to Run the Project

### Prerequisites

Install Python and Jupyter Notebook.

### Step 1: Clone the repository

```bash
git clone https://github.com/Eyezaw/Eyezaw-Forest-Fire-Analytics-Montesinho-Wildfire-Analysis.git
```

### Step 2: Navigate to the project folder

```bash
cd Eyezaw-Forest-Fire-Analytics-Montesinho-Wildfire-Analysis
```

### Step 3: Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn statsmodels jupyter
```

### Step 4: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Open the notebook

Open `Forest_Fires.ipynb` and execute the notebook cells sequentially.

Ensure that `forestfires.csv` is in the same project directory as the notebook.

## 12. Future Improvements

- Explore more advanced regression and classification algorithms.
- Investigate methods suitable for zero-inflated and highly skewed target variables.
- Incorporate additional environmental and geographical predictors.
- Perform external model validation.
- Develop an interactive dashboard using Power BI or Tableau.
- Explore a future decision-support system for forest fire monitoring and resource planning.

## 13. Author

**Isaac Lemuel Obongo**

Data Analytics | Data Science | Renewable Energy | Environmental Analytics

GitHub: [@Eyezaw](https://github.com/Eyezaw)

---

*This project was developed as a summative data science lab exploring the application of data analysis and machine learning to historical forest fire data.*
