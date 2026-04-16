import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.title("Naive Bayes on Iris Dataset")

# -------------------------------
# 1. Load Dataset
# -------------------------------
data = load_iris()
X = data.data
y = data.target

df = pd.DataFrame(X, columns=data.feature_names)
df['target'] = y

st.subheader("Dataset")
st.dataframe(df.head())

# -------------------------------
# 2. Train-Test Split
# -------------------------------
test_size = st.slider("Test Size", 0.1, 0.5, 0.2)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# -------------------------------
# 3. Train Model
# -------------------------------
model = GaussianNB()
model.fit(X_train, y_train)

# -------------------------------
# 4. Predictions
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# 5. Evaluation Metrics
# -------------------------------
st.subheader("Evaluation Metrics")

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

st.metric("Accuracy", f"{accuracy:.4f}")

st.subheader("Confusion Matrix")
st.write(cm)

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# -------------------------------
# 6. Confusion Matrix Visualization
# -------------------------------
fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_title("Confusion Matrix")

st.pyplot(fig)

