import pandas as pd
import matplotlib.pyplot as plt
import os

print("SALES DATA VISUALIZATION")

# Load cleaned data
data = pd.read_csv("output/cleaned_sales.csv")

data["Order Date"] = pd.to_datetime(data["Order Date"])

os.makedirs("graphs", exist_ok=True)

# Graph 1: Product-wise Sales
product_sales = data.groupby("Product")["Sales"].sum()

plt.figure(figsize=(10, 5))
product_sales.plot(kind="bar")
plt.title("Product-wise Sales")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/product_sales.png")
plt.show()

# Graph 2: City-wise Sales
city_sales = data.groupby("City")["Sales"].sum()

plt.figure(figsize=(10, 5))
city_sales.plot(kind="bar")
plt.title("City-wise Sales")
plt.xlabel("City")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/city_sales.png")
plt.show()

# Graph 3: Daily Sales Trend
daily_sales = data.groupby(
    data["Order Date"].dt.date
)["Sales"].sum()

plt.figure(figsize=(12, 5))
daily_sales.plot(kind="line", marker="o")
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/daily_sales.png")
plt.show()

print("ALL GRAPHS CREATED SUCCESSFULLY!")