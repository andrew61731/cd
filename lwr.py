import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler

st.title("Locally Weighted Regression Visualization")

# Sample data (replace with your dataset if needed)
data = load_diabetes()
X = data.data[:, 2]   # using one feature for visualization
y = data.target

X = X.reshape(-1, 1)

# Bandwidth input (interactive)
tau = st.slider("Select Bandwidth (tau)", 0.1, 2.0, 0.5)

scaler = StandardScaler()
X = scaler.fit_transform(X)

# Locally Weighted Regression Function
def lwlr(X, y, tau):
    X_range = np.linspace(X.min(), X.max(), 100)
    y_pred = []

    for x in X_range:
        weights = np.exp(-(X - x)**2 / (2 * tau**2))
        W = np.diag(weights.flatten())

        X_mat = np.c_[np.ones(len(X)), X]
        theta = np.linalg.pinv(X_mat.T @ W @ X_mat) @ X_mat.T @ W @ y

        x_vec = np.array([1, x])
        y_pred.append(x_vec @ theta)

    return X_range, y_pred

# Run model
X_range, y_smooth = lwlr(X, y, tau)

# Plot
fig, ax = plt.subplots()
ax.scatter(X, y, label="Data")
ax.plot(X_range, y_smooth, label="LWLR Curve")
ax.legend()

st.pyplot(fig)


def predict_lwlr(X, y, tau):
    y_pred = []

    for x in X:
        weights = np.exp(-(X - x)**2 / (2 * tau**2))
        W = np.diag(weights.flatten())

        X_mat = np.c_[np.ones(len(X)), X]
        theta = np.linalg.pinv(X_mat.T @ W @ X_mat) @ X_mat.T @ W @ y

        x_vec = np.array([1, x[0]])
        y_pred.append(x_vec @ theta)

    return np.array(y_pred)

y_pred = predict_lwlr(X, y, tau)

mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)


st.subheader("Model Evaluation Metrics")

st.write(f"Mean Squared Error (MSE): {mse:.4f}")
st.write(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
st.write(f"R² Score: {r2:.4f}")