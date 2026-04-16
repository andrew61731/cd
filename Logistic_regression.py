import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Title
st.title("Logistic Regression Visualization (Iris Dataset)")

# Load dataset
data = load_iris()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

st.subheader("Dataset Preview")
st.write(X.head())

# Select two features for visualization
features = st.multiselect("Select 2 Features", X.columns, default=X.columns[:2])

if len(features) != 2:
    st.warning("Please select exactly 2 features for visualization")
else:
    X_selected = X[features]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Accuracy
    st.subheader("Model Performance")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    st.write(confusion_matrix(y_test, y_pred))

    # Classification Report
    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

    # Decision Boundary Visualization
    st.subheader("Decision Boundary")

    x_min, x_max = X_selected.iloc[:, 0].min() - 1, X_selected.iloc[:, 0].max() + 1
    y_min, y_max = X_selected.iloc[:, 1].min() - 1, X_selected.iloc[:, 1].max() + 1

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                         np.linspace(y_min, y_max, 100))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots()
    ax.contourf(xx, yy, Z, alpha=0.3)

    scatter = ax.scatter(
        X_selected.iloc[:, 0],
        X_selected.iloc[:, 1],
        c=y,
        edgecolor='k'
    )

    ax.set_xlabel(features[0])
    ax.set_ylabel(features[1])
    ax.set_title("Decision Boundary")

    st.pyplot(fig)

    # Prediction UI
    st.subheader("Make a Prediction")

    input_data = []
    for feature in features:
        val = st.number_input(f"Enter {feature}", float(X[feature].min()), float(X[feature].max()))
        input_data.append(val)

    if st.button("Predict"):
        prediction = model.predict([input_data])
        st.success(f"Predicted Class: {data.target_names[prediction][0]}")