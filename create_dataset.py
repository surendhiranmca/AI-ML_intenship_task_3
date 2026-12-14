"""
Create a synthetic house price dataset for linear regression
"""

import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 1000

# Generate features
area = np.random.randint(500, 5000, n_samples)  # Square feet
bedrooms = np.random.randint(1, 6, n_samples)  # Number of bedrooms
bathrooms = np.random.randint(1, 4, n_samples)  # Number of bathrooms
age = np.random.randint(0, 50, n_samples)  # Age of house in years
garage = np.random.randint(0, 3, n_samples)  # Number of garage spaces
location_score = np.random.randint(1, 11, n_samples)  # Location rating (1-10)

# Generate price with some realistic relationships and noise
base_price = 50000
price = (
    base_price +
    area * 100 +  # $100 per sq ft
    bedrooms * 20000 +  # $20k per bedroom
    bathrooms * 15000 +  # $15k per bathroom
    -age * 1000 +  # -$1k per year of age
    garage * 10000 +  # $10k per garage space
    location_score * 25000 +  # $25k per location point
    np.random.normal(0, 50000, n_samples)  # Add random noise
)

# Ensure no negative prices
price = np.maximum(price, 50000)

# Create DataFrame
df = pd.DataFrame({
    'Area': area,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Age': age,
    'Garage': garage,
    'Location_Score': location_score,
    'Price': price
})

# Save to CSV
df.to_csv('housing_data.csv', index=False)

print("Dataset created successfully!")
print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nStatistical Summary:")
print(df.describe())
print(f"\nDataset saved as 'housing_data.csv'")
