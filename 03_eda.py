import pandas as pd
import os

print("SALES EXPLORATORY DATA ANALYSIS")

# Load cleaned dataset
data = pd.read_csv("output/cleaned_sales.csv")

data["Order Date"] = pd.to_datetime(data["Order Date"])

os.makedirs("output", exist_ok=True)

# Business summary
print("\nBUSINESS SUMMARY")

print("Total Revenue:", round(data["Sales"].sum(), 2))
print("Total Orders:", data["Order ID"].nunique())
print("Total Quantity:", data["Quantity"].sum())

# Product-wise sales
print("\nPRODUCT-WISE SALES")

product_sales = data.groupby("Product")["Sales"].sum()
print(product_sales)

# City-wise sales
print("\nCITY-WISE SALES")

city_sales = data.groupby("City")["Sales"].sum()
print(city_sales)

# Purchase type analysis
print("\nPURCHASE TYPE SALES")

purchase_sales = data.groupby("Purchase Type")["Sales"].sum()
print(purchase_sales)

# Manager-wise sales
print("\nMANAGER-WISE SALES")

manager_sales = data.groupby("Manager")["Sales"].sum()
print(manager_sales)

# Daily sales
daily_sales = data.groupby(
    data["Order Date"].dt.normalize()
)["Sales"].sum().reset_index()

daily_sales.columns = ["Order Date", "Sales"]

# Fill missing dates with zero sales
all_dates = pd.date_range(
    daily_sales["Order Date"].min(),
    daily_sales["Order Date"].max(),
    freq="D"
)

daily_sales = (
    daily_sales.set_index("Order Date")
    .reindex(all_dates, fill_value=0)
    .rename_axis("Order Date")
    .reset_index()
)

# Monthly sales
monthly_sales = daily_sales.copy()

monthly_sales["Month"] = (
    monthly_sales["Order Date"]
    .dt.to_period("M").astype(str)
)

monthly_sales = monthly_sales.groupby(
    "Month"
)["Sales"].sum().reset_index()

# Save analysis files
product_sales.to_csv("output/product_sales.csv")
city_sales.to_csv("output/city_sales.csv")
purchase_sales.to_csv("output/purchase_sales.csv")
manager_sales.to_csv("output/manager_sales.csv")

daily_sales.to_csv(
    "output/daily_sales.csv", index=False
)

monthly_sales.to_csv(
    "output/monthly_sales.csv", index=False
)

print("\nDAILY SALES")
print(daily_sales.head())

print("\nMONTHLY SALES")
print(monthly_sales)

print("\nEDA COMPLETED SUCCESSFULLY!")