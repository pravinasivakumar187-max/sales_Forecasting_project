import pandas as pd
import numpy as np
import streamlit as st

# sklearn vendaam - numpy model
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

st.title("📈 Sales Forecasting App")
st.write("Unga sales-a predict pannalam!")

# Data load + train
@st.cache_resource
def load_model():
    df = pd.read_csv("output/cleaned_sales.csv")
    df_num = df.select_dtypes(include=[np.number])
    X = df_num.iloc[:, :-1]
    y = df_num.iloc[:, -1]
    model = LinearRegression()
    model.fit(X, y)
    return model, list(X.columns), list(df.columns)

model, feature_cols, all_cols = load_model()
st.success(f"Model ready! Features: {feature_cols}")

st.subheader("Values kudunga:")
inputs = []
for col in feature_cols:
    val = st.number_input(f"{col}", value=1.0)
    inputs.append(val)

if st.button("Predict Sales"):
    pred = model.predict([inputs])[0]
    st.success(f"Predicted Sales: ₹ {pred:.2f}")

st.subheader("Sample Data")
df_show = pd.read_csv("output/cleaned_sales.csv")
st.dataframe(df_show.head())