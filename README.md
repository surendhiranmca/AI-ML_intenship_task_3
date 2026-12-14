# Task 3: Linear Regression - House Price Prediction

## 📋 Project Overview

This project implements both **Simple** and **Multiple Linear Regression** models to predict house prices. It demonstrates comprehensive understanding of regression modeling, evaluation metrics, and model interpretation.

### 🎯 Objectives
- Implement simple linear regression (single feature)
- Implement multiple linear regression (multiple features)
- Evaluate models using MAE, MSE, RMSE, and R² metrics
- Visualize regression lines and analyze coefficients
- Interpret model results and understand their implications

### 🛠 Tools & Technologies
- **Python 3.x**
- **Scikit-learn**: Machine learning library for regression models
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Matplotlib & Seaborn**: Data visualization

---

## 📁 Project Structure

```
Task_3/
│
├── linear_regression.py      # Main implementation file
├── create_dataset.py          # Script to generate synthetic dataset
├── housing_data.csv           # Dataset (generated)
├── README.md                  # Project documentation
│
└── Generated Visualizations:
    ├── simple_regression_plot.png
    ├── multiple_regression_plot.png
    ├── residual_analysis.png
    ├── feature_importance.png
    └── correlation_heatmap.png
```

---

## 🚀 How to Run

### Step 1: Install Required Libraries
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Step 2: Generate Dataset
```bash
python create_dataset.py
```

### Step 3: Run Linear Regression Analysis
```bash
python linear_regression.py
```

---

## 📊 Dataset Description

The housing dataset contains 1000 samples with the following features:

| Feature | Description | Type |
|---------|-------------|------|
| **Area** | House area in square feet | Continuous |
| **Bedrooms** | Number of bedrooms | Discrete |
| **Bathrooms** | Number of bathrooms | Discrete |
| **Age** | Age of the house in years | Continuous |
| **Garage** | Number of garage spaces | Discrete |
| **Location_Score** | Location rating (1-10) | Discrete |
| **Price** | House price (target variable) | Continuous |

---

## 🔬 Implementation Details

### 1. Data Preprocessing
- Load and explore dataset
- Handle missing values (if any)
- Remove duplicates
- Check for outliers
- Analyze feature correlations

### 2. Simple Linear Regression
- Uses single feature with highest correlation to target
- Model equation: `Price = β₀ + β₁ × Feature`
- Visualizes regression line with scatter plot

### 3. Multiple Linear Regression
- Uses all available features
- Model equation: `Price = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ`
- Provides feature importance analysis

### 4. Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | `Σ\|yᵢ - ŷᵢ\| / n` | Average absolute difference between predicted and actual |
| **MSE** | `Σ(yᵢ - ŷᵢ)² / n` | Average squared difference (penalizes large errors) |
| **RMSE** | `√MSE` | Root mean squared error (same unit as target) |
| **R²** | `1 - (SS_res / SS_tot)` | Proportion of variance explained (0-1, higher is better) |

---

## 📈 Visualizations Generated

1. **Simple Regression Plot**: Shows relationship between single feature and price
2. **Multiple Regression Plot**: Actual vs Predicted prices
3. **Residual Analysis**: Checks for patterns in prediction errors
4. **Feature Importance**: Bar chart showing coefficient values
5. **Correlation Heatmap**: Shows relationships between all features

---

## 🎓 Interview Questions & Answers

### 1. What assumptions does linear regression make?

Linear regression makes several key assumptions:

- **Linearity**: The relationship between independent and dependent variables is linear
- **Independence**: Observations are independent of each other
- **Homoscedasticity**: Constant variance of residuals across all levels of independent variables
- **Normality**: Residuals (errors) are normally distributed
- **No Multicollinearity**: Independent variables are not highly correlated with each other
- **No Autocorrelation**: Residuals are not correlated with each other

**Practical Impact**: Violating these assumptions can lead to biased estimates, incorrect confidence intervals, and poor predictions.

---

### 2. How do you interpret the coefficients?

**Interpretation of coefficients**:

- **Intercept (β₀)**: The predicted value of Y when all X variables are zero
- **Slope (βᵢ)**: For every one-unit increase in Xᵢ, Y changes by βᵢ units (holding other variables constant)

**Example**:
```
Price = 50,000 + 100(Area) + 20,000(Bedrooms)
```

- **Intercept**: Base price is $50,000
- **Area coefficient (100)**: Each additional square foot increases price by $100
- **Bedrooms coefficient (20,000)**: Each additional bedroom increases price by $20,000

**Sign interpretation**:
- **Positive coefficient**: Variable has positive impact on target
- **Negative coefficient**: Variable has negative impact on target
- **Near-zero coefficient**: Variable has little impact

---

### 3. What is R² score and its significance?

**R² (R-squared) or Coefficient of Determination**:

**Definition**: Measures the proportion of variance in the dependent variable that is predictable from the independent variables.

**Formula**: `R² = 1 - (SS_residual / SS_total)`

**Range**: 0 to 1 (or 0% to 100%)

**Interpretation**:
- **R² = 0.70**: Model explains 70% of the variance in the data
- **R² = 1.00**: Perfect fit (rarely happens in real data)
- **R² = 0.00**: Model explains none of the variance

**Significance**:
- **High R² (>0.7)**: Strong predictive power
- **Medium R² (0.4-0.7)**: Moderate predictive power
- **Low R² (<0.4)**: Weak predictive power

**Limitations**:
- R² always increases when adding more features (even irrelevant ones)
- Use **Adjusted R²** for multiple regression to penalize unnecessary features
- High R² doesn't guarantee the model is good (could be overfitting)

---

### 4. When would you prefer MSE over MAE?

**When to use MSE (Mean Squared Error)**:
- When **large errors are particularly undesirable** (MSE penalizes them more)
- When you want to be **mathematically convenient** (differentiable everywhere)
- In **optimization algorithms** (gradient descent works better with MSE)
- When errors are **normally distributed**

**When to use MAE (Mean Absolute Error)**:
- When all errors should be **treated equally** regardless of magnitude
- When you have **outliers** in your data (MAE is more robust)
- When you want **easier interpretation** (same units as target variable)
- When errors are **not normally distributed**

**Example**:
- **Medical diagnosis**: Use MAE (all errors matter equally)
- **Financial forecasting**: Use MSE (large errors are very costly)

**Formula comparison**:
- MAE = `Σ|yᵢ - ŷᵢ| / n` → Linear penalty
- MSE = `Σ(yᵢ - ŷᵢ)² / n` → Quadratic penalty

---

### 5. How do you detect multicollinearity?

**Multicollinearity**: When independent variables are highly correlated with each other.

**Detection Methods**:

1. **Correlation Matrix**:
   - Calculate pairwise correlations between features
   - If |correlation| > 0.8 or 0.9, multicollinearity exists

2. **Variance Inflation Factor (VIF)**:
   - Formula: `VIF = 1 / (1 - R²ᵢ)`
   - **VIF < 5**: No multicollinearity
   - **VIF 5-10**: Moderate multicollinearity
   - **VIF > 10**: High multicollinearity (problematic)

3. **Condition Index**:
   - Based on eigenvalues of correlation matrix
   - **CI > 30**: Indicates multicollinearity

4. **Visual Inspection**:
   - Heatmap of correlations
   - Pair plots

**Solutions**:
- Remove one of the correlated variables
- Combine correlated variables (e.g., PCA)
- Use regularization (Ridge, Lasso)

**Code Example**:
```python
from statsmodels.stats.outliers_influence import variance_inflation_factor

vif_data = pd.DataFrame()
vif_data["Feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
```

---

### 6. What is the difference between simple and multiple regression?

| Aspect | Simple Linear Regression | Multiple Linear Regression |
|--------|-------------------------|---------------------------|
| **Features** | One independent variable | Two or more independent variables |
| **Equation** | `Y = β₀ + β₁X` | `Y = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ` |
| **Visualization** | 2D line plot | Multi-dimensional space (harder to visualize) |
| **Use Case** | Understanding single relationship | Modeling complex real-world scenarios |
| **Interpretation** | Direct and straightforward | Requires holding other variables constant |
| **Complexity** | Simple to implement | More complex, risk of multicollinearity |
| **Accuracy** | Usually lower (one feature) | Usually higher (more information) |

**Example**:
- **Simple**: `House Price = f(Area)` only
- **Multiple**: `House Price = f(Area, Bedrooms, Age, Location)` etc.

---

### 7. Can linear regression be used for classification?

**Short Answer**: Not recommended, but technically possible for binary classification.

**Why Not Ideal**:

1. **Output Range Problem**:
   - Regression outputs continuous values (-∞ to +∞)
   - Classification needs discrete classes (0 or 1)
   - Linear regression can predict values < 0 or > 1

2. **Distance Sensitivity**:
   - Linear regression treats distance between points equally
   - In classification, only the class boundary matters

3. **Assumption Violations**:
   - Assumes continuous target variable
   - Classification has categorical target

**Example Problem**:
```
Classes: 0 (No) and 1 (Yes)
Regression might predict: -0.3, 0.7, 1.5
Need: 0 or 1
```

**Better Alternatives**:
- **Logistic Regression**: For binary classification (outputs probabilities 0-1)
- **Softmax Regression**: For multi-class classification
- **Decision Trees, SVM, Neural Networks**: For complex classification

**When it might work**:
- Binary classification with well-separated classes
- Using threshold (e.g., if prediction > 0.5, class = 1)
- But still not recommended in practice

---

### 8. What happens if you violate regression assumptions?

**Impact of Assumption Violations**:

| Assumption Violated | Consequences | Solutions |
|---------------------|-------------|-----------|
| **Linearity** | Biased predictions, poor fit | Polynomial features, non-linear models |
| **Independence** | Underestimated standard errors | Time series models, mixed effects models |
| **Homoscedasticity** | Inefficient estimates, unreliable confidence intervals | Weighted least squares, transform target |
| **Normality of Residuals** | Invalid hypothesis tests (but estimates still unbiased) | Robust regression, transform variables |
| **No Multicollinearity** | Unstable coefficients, high standard errors | Remove correlated features, PCA, regularization |
| **No Autocorrelation** | Underestimated standard errors | Time series models, lag variables |

**Detection Methods**:
- **Linearity**: Residual plots (should show random pattern)
- **Homoscedasticity**: Residual vs fitted plot (should have constant spread)
- **Normality**: Q-Q plot, histogram of residuals
- **Multicollinearity**: VIF, correlation matrix
- **Autocorrelation**: Durbin-Watson test

**General Impact**:
- Model still produces predictions, but they may be **unreliable**
- Statistical tests (p-values, confidence intervals) become **invalid**
- **Coefficient estimates may be biased or inefficient**
- **Predictions may be inaccurate**

**Best Practice**:
Always check assumptions before trusting your model results!

---

## 📊 Expected Output

When you run the script, you'll see:

1. **Data exploration** statistics
2. **Model coefficients** and equations
3. **Evaluation metrics** (MAE, MSE, RMSE, R²) for both training and testing sets
4. **Model interpretation** and insights
5. **5 visualization plots** saved as PNG files

---

## 🎯 Key Learnings

1. ✅ Understanding the difference between simple and multiple regression
2. ✅ Implementing linear regression using scikit-learn
3. ✅ Evaluating model performance with multiple metrics
4. ✅ Interpreting coefficients and understanding feature importance
5. ✅ Visualizing regression results effectively
6. ✅ Recognizing when linear regression is appropriate
7. ✅ Understanding assumptions and their violations
8. ✅ Detecting and handling multicollinearity

---

## 🔗 Resources

- [Scikit-learn Linear Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Understanding R² Score](https://en.wikipedia.org/wiki/Coefficient_of_determination)
- [Linear Regression Assumptions](https://statisticsbyjim.com/regression/ols-linear-regression-assumptions/)

---

## 👨‍💻 Author

Created as part of AI & ML Internship - Task 3

---

## 📝 License

This project is for educational purposes as part of an internship assignment.
