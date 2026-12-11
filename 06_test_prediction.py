import pandas as pd
import numpy as np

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

print("="*50)
print("SALES FORECASTING - TEST PREDICTION")
print("="*50)

# Direct-a data-la irundhu train panni predict panrom - pickle vendaam
df = pd.read_csv("output/cleaned_sales.csv")
print(f"Data loaded: {df.shape}")
print(f"Columns: {list(df.columns)}")

# Numeric columns mattum eduthukuvom
df_num = df.select_dtypes(include=[np.number])
X = df_num.iloc[:, :-1]
y = df_num.iloc[:, -1]

model = LinearRegression()
model.fit(X, y)
print("Model trained successfully!")
print(f"Coefficients: {model.coef_}")
print(f"Intercept: {model.intercept_:.2f}")

# First 5 prediction
X_test = X.iloc[:5]
y_test = y.iloc[:5]
preds = model.predict(X_test)
print("\nFirst 5 Predictions:")
for i in range(len(preds)):
    print(f"Actual: {y_test.iloc[i]:.2f} | Predicted: {preds[i]:.2f}")

print("\nTEST PREDICTION SUCCESSFULLY!")