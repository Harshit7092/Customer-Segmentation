
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/customers.csv")

# Display first five records
print("\nFirst 5 Customers:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())
