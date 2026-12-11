import pandas as pd
import numpy as np
import os
import joblib
import numpy as np

# sklearn ku badhila namma sontha Linear Regression - numpy mattum
class LinearRegression:
    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        X_b = np.c_[np.ones((X.shape[0], 1)), X]
        theta, _, _, _ = np.linalg.lstsq(X_b, y, rcond=None)
        self.intercept_ = theta[0]
        self.coef_ = theta[1:]
        return self
    def predict(self, X):
        X = np.array(X, dtype=float)
        return X @ self.coef_ + self.intercept_

def train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    idx = np.random.permutation(len(X))
    test_n = int(len(X) * test_size)
    test_idx, train_idx = idx[:test_n], idx[test_n:]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

def mean_squared_error(y_true, y_pred):
    return float(np.mean((np.array(y_true) - np.array(y_pred))**2))

def r2_score(y_true, y_pred):
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return float(1 - ss_res/ss_tot)
def mean_absolute_error(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

print("SALES FORECASTING MODEL TRAINING")

# Load cleaned sales data
data = pd.read_csv("output/cleaned_sales.csv")

# Convert date column
data["Order Date"] = pd.to_datetime(data["Order Date"])

# Group daily sales
daily_sales = data.groupby(
    "Order Date"
)["Sales"].sum().reset_index()

# Create numerical date feature
daily_sales["Date_Number"] = (
    daily_sales["Order Date"] -
    daily_sales["Order Date"].min()
).dt.days

X = daily_sales[["Date_Number"]]
y = daily_sales["Sales"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict sales
predictions = model.predict(X)

# Calculate error
mae = mean_absolute_error(y, predictions)

print("MODEL TRAINED SUCCESSFULLY!")
print("Mean Absolute Error:", mae)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sales_model.pkl")

print("MODEL SAVED SUCCESSFULLY!")