import pandas as pd
import os

print("SALES DATA CLEANING")

# Load original dataset
data = pd.read_csv("dataset/sales_data.csv")

os.makedirs("output", exist_ok=True)

print("\nBEFORE CLEANING")
print("Records:", len(data))
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicate records
data = data.drop_duplicates()

# Convert date into date format
data["Order Date"] = pd.to_datetime(
    data["Date"],
    dayfirst=True,
    errors="coerce"
)

# Convert price and quantity into numbers
data["Price"] = pd.to_numeric(
    data["Price"], errors="coerce"
)

data["Quantity"] = pd.to_numeric(
    data["Quantity"], errors="coerce"
)

# Calculate total sales
data["Sales"] = data["Price"] * data["Quantity"]

# Remove invalid dates and missing sales
data = data.dropna(
    subset=["Order Date", "Sales", "Quantity"]
)

# Save cleaned dataset
data.to_csv(
    "output/cleaned_sales.csv",
    index=False
)

print("\nAFTER CLEANING")
print("Records:", len(data))
print("\nMissing Values:")
print(data.isnull().sum())

print("\nCleaned dataset saved successfully!")
print("Location: output/cleaned_sales.csv")