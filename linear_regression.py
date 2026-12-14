"""
Task 3: Linear Regression Implementation
Implements both Simple and Multiple Linear Regression with comprehensive evaluation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

class HousePriceRegression:
    """
    A comprehensive class for performing linear regression on house price data
    """
    
    def __init__(self, data_path='housing_data.csv'):
        """Initialize the regression model"""
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.simple_model = None
        self.multiple_model = None
        self.scaler = StandardScaler()
        
    def load_and_explore_data(self):
        """Load and perform initial exploration of the dataset"""
        print("=" * 80)
        print("LOADING AND EXPLORING DATA")
        print("=" * 80)
        
        # Load the dataset
        self.df = pd.read_csv(self.data_path)
        
        print(f"\nDataset shape: {self.df.shape}")
        print(f"\nFirst 5 rows:")
        print(self.df.head())
        
        print(f"\nDataset info:")
        print(self.df.info())
        
        print(f"\nStatistical summary:")
        print(self.df.describe())
        
        print(f"\nMissing values:")
        print(self.df.isnull().sum())
        
        # Check for correlations
        print(f"\nCorrelation with Price:")
        correlations = self.df.corr()['Price'].sort_values(ascending=False)
        print(correlations)
        
        return self.df
    
    def preprocess_data(self):
        """Preprocess the data: handle missing values, outliers"""
        print("\n" + "=" * 80)
        print("PREPROCESSING DATA")
        print("=" * 80)
        
        # Handle missing values if any
        if self.df.isnull().sum().sum() > 0:
            print("Handling missing values...")
            self.df = self.df.fillna(self.df.mean(numeric_only=True))
        
        # Remove duplicates if any
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            print(f"Removing {duplicates} duplicate rows...")
            self.df = self.df.drop_duplicates()
        
        print("✓ Data preprocessing completed!")
        
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        print("\n" + "=" * 80)
        print("SPLITTING DATA")
        print("=" * 80)
        
        # Assuming 'Price' is the target variable
        X = self.df.drop('Price', axis=1)
        y = self.df['Price']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Training set size: {self.X_train.shape[0]} samples")
        print(f"Testing set size: {self.X_test.shape[0]} samples")
        print(f"Number of features: {self.X_train.shape[1]}")
        print(f"Test size: {test_size * 100}%")
        
    def simple_linear_regression(self, feature_name=None):
        """
        Perform Simple Linear Regression (one feature)
        """
        print("\n" + "=" * 80)
        print("SIMPLE LINEAR REGRESSION")
        print("=" * 80)
        
        # If no feature specified, use the one with highest correlation
        if feature_name is None:
            correlations = self.df.corr()['Price'].abs().sort_values(ascending=False)
            feature_name = correlations.index[1]  # Skip 'Price' itself
        
        print(f"Using feature: {feature_name}")
        
        # Prepare data for simple regression
        X_train_simple = self.X_train[[feature_name]].values
        X_test_simple = self.X_test[[feature_name]].values
        
        # Create and train the model
        self.simple_model = LinearRegression()
        self.simple_model.fit(X_train_simple, self.y_train)
        
        # Make predictions
        y_train_pred = self.simple_model.predict(X_train_simple)
        y_test_pred = self.simple_model.predict(X_test_simple)
        
        # Print model parameters
        print(f"\nModel Coefficients:")
        print(f"  Intercept (β₀): {self.simple_model.intercept_:.4f}")
        print(f"  Slope (β₁): {self.simple_model.coef_[0]:.4f}")
        print(f"\nRegression Equation:")
        print(f"  Price = {self.simple_model.intercept_:.4f} + {self.simple_model.coef_[0]:.4f} * {feature_name}")
        
        # Evaluate the model
        self._evaluate_model(self.y_train, y_train_pred, self.y_test, y_test_pred, "Simple")
        
        # Visualize
        self._plot_simple_regression(X_test_simple, self.y_test, y_test_pred, feature_name)
        
        return self.simple_model, feature_name
    
    def multiple_linear_regression(self):
        """
        Perform Multiple Linear Regression (all features)
        """
        print("\n" + "=" * 80)
        print("MULTIPLE LINEAR REGRESSION")
        print("=" * 80)
        
        print(f"Using all {self.X_train.shape[1]} features")
        
        # Create and train the model
        self.multiple_model = LinearRegression()
        self.multiple_model.fit(self.X_train, self.y_train)
        
        # Make predictions
        y_train_pred = self.multiple_model.predict(self.X_train)
        y_test_pred = self.multiple_model.predict(self.X_test)
        
        # Print model parameters
        print(f"\nModel Coefficients:")
        print(f"  Intercept (β₀): {self.multiple_model.intercept_:.4f}")
        print(f"\nFeature Coefficients:")
        for feature, coef in zip(self.X_train.columns, self.multiple_model.coef_):
            print(f"  {feature:20s}: {coef:10.4f}")
        
        # Evaluate the model
        self._evaluate_model(self.y_train, y_train_pred, self.y_test, y_test_pred, "Multiple")
        
        # Visualize
        self._plot_multiple_regression(self.y_test, y_test_pred)
        self._plot_residuals(self.y_test, y_test_pred)
        self._plot_feature_importance(self.X_train.columns, self.multiple_model.coef_)
        
        return self.multiple_model
    
    def _evaluate_model(self, y_train, y_train_pred, y_test, y_test_pred, model_type):
        """
        Evaluate model performance using MAE, MSE, RMSE, and R²
        """
        print(f"\n{'=' * 40}")
        print(f"{model_type} Linear Regression - EVALUATION METRICS")
        print(f"{'=' * 40}")
        
        # Training metrics
        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_mse = mean_squared_error(y_train, y_train_pred)
        train_rmse = np.sqrt(train_mse)
        train_r2 = r2_score(y_train, y_train_pred)
        
        # Testing metrics
        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_mse = mean_squared_error(y_test, y_test_pred)
        test_rmse = np.sqrt(test_mse)
        test_r2 = r2_score(y_test, y_test_pred)
        
        print("\nTraining Set Performance:")
        print(f"  MAE (Mean Absolute Error):     {train_mae:,.2f}")
        print(f"  MSE (Mean Squared Error):      {train_mse:,.2f}")
        print(f"  RMSE (Root Mean Squared Error): {train_rmse:,.2f}")
        print(f"  R² Score:                       {train_r2:.4f}")
        
        print("\nTesting Set Performance:")
        print(f"  MAE (Mean Absolute Error):     {test_mae:,.2f}")
        print(f"  MSE (Mean Squared Error):      {test_mse:,.2f}")
        print(f"  RMSE (Root Mean Squared Error): {test_rmse:,.2f}")
        print(f"  R² Score:                       {test_r2:.4f}")
        
        # Interpretation
        print(f"\nInterpretation:")
        print(f"  • The model explains {test_r2*100:.2f}% of the variance in house prices")
        print(f"  • On average, predictions are off by ${test_mae:,.2f}")
        print(f"  • RMSE penalizes larger errors more than MAE: ${test_rmse:,.2f}")
        
        if abs(train_r2 - test_r2) > 0.1:
            print(f"  ⚠ Warning: Potential overfitting detected (R² difference: {abs(train_r2 - test_r2):.4f})")
        else:
            print(f"  ✓ Model generalizes well (R² difference: {abs(train_r2 - test_r2):.4f})")
    
    def _plot_simple_regression(self, X_test, y_test, y_pred, feature_name):
        """Plot the regression line for simple linear regression"""
        plt.figure(figsize=(10, 6))
        
        # Scatter plot of actual data
        plt.scatter(X_test, y_test, color='blue', alpha=0.6, label='Actual Prices', s=50)
        
        # Sort for proper line plotting
        sorted_indices = X_test.flatten().argsort()
        X_test_sorted = X_test[sorted_indices]
        y_pred_sorted = y_pred[sorted_indices]
        
        # Plot regression line
        plt.plot(X_test_sorted, y_pred_sorted, color='red', linewidth=2, label='Regression Line')
        
        plt.xlabel(feature_name, fontsize=12)
        plt.ylabel('Price', fontsize=12)
        plt.title(f'Simple Linear Regression: Price vs {feature_name}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('simple_regression_plot.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Plot saved as 'simple_regression_plot.png'")
        plt.close()
    
    def _plot_multiple_regression(self, y_test, y_pred):
        """Plot actual vs predicted values for multiple regression"""
        plt.figure(figsize=(10, 6))
        
        # Scatter plot
        plt.scatter(y_test, y_pred, color='blue', alpha=0.6, s=50)
        
        # Perfect prediction line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Price', fontsize=12)
        plt.ylabel('Predicted Price', fontsize=12)
        plt.title('Multiple Linear Regression: Actual vs Predicted Prices', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('multiple_regression_plot.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved as 'multiple_regression_plot.png'")
        plt.close()
    
    def _plot_residuals(self, y_test, y_pred):
        """Plot residuals to check for patterns"""
        residuals = y_test - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residual plot
        axes[0].scatter(y_pred, residuals, color='purple', alpha=0.6, s=50)
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Predicted Price', fontsize=12)
        axes[0].set_ylabel('Residuals', fontsize=12)
        axes[0].set_title('Residual Plot', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Histogram of residuals
        axes[1].hist(residuals, bins=30, color='green', alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Residuals', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Distribution of Residuals', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('residual_analysis.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved as 'residual_analysis.png'")
        plt.close()
    
    def _plot_feature_importance(self, features, coefficients):
        """Plot feature importance based on coefficients"""
        # Create dataframe for sorting
        importance_df = pd.DataFrame({
            'Feature': features,
            'Coefficient': coefficients,
            'Abs_Coefficient': np.abs(coefficients)
        }).sort_values('Abs_Coefficient', ascending=True)
        
        plt.figure(figsize=(10, max(6, len(features) * 0.4)))
        
        # Create horizontal bar plot
        colors = ['green' if x > 0 else 'red' for x in importance_df['Coefficient']]
        plt.barh(importance_df['Feature'], importance_df['Coefficient'], color=colors, alpha=0.7)
        
        plt.xlabel('Coefficient Value', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        plt.title('Feature Importance (Coefficient Values)', fontsize=14, fontweight='bold')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved as 'feature_importance.png'")
        plt.close()
    
    def create_correlation_heatmap(self):
        """Create a correlation heatmap"""
        plt.figure(figsize=(12, 10))
        
        correlation_matrix = self.df.corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        
        plt.title('Correlation Heatmap of Features', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved as 'correlation_heatmap.png'")
        plt.close()


def main():
    """Main function to run the complete linear regression pipeline"""
    print("\n" + "=" * 80)
    print("LINEAR REGRESSION PROJECT - HOUSE PRICE PREDICTION")
    print("=" * 80)
    
    # Initialize the model
    model = HousePriceRegression('housing_data.csv')
    
    # Step 1: Load and explore data
    model.load_and_explore_data()
    
    # Step 2: Preprocess data
    model.preprocess_data()
    
    # Step 3: Create correlation heatmap
    model.create_correlation_heatmap()
    
    # Step 4: Split data
    model.split_data(test_size=0.2, random_state=42)
    
    # Step 5: Simple Linear Regression
    simple_model, feature_used = model.simple_linear_regression()
    
    # Step 6: Multiple Linear Regression
    multiple_model = model.multiple_linear_regression()
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  1. simple_regression_plot.png")
    print("  2. multiple_regression_plot.png")
    print("  3. residual_analysis.png")
    print("  4. feature_importance.png")
    print("  5. correlation_heatmap.png")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
