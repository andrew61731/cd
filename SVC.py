import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc

st.title("SVC with Iris Dataset + Decision Boundary + ROC")

iris = load_iris()
X = iris.data
y = iris.target

y_binary = (y == 0).astype(int)

df = pd.DataFrame(X, columns=iris.feature_names)
df['target'] = y

st.subheader("Dataset Preview")
st.dataframe(df.head())

test_size = st.slider("Test Size", 0.1, 0.5, 0.2)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=test_size, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

kernel = st.selectbox("Select Kernel", ["linear", "rbf", "poly", "sigmoid"])

model = SVC(kernel=kernel)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Performance")
st.write("Accuracy:", accuracy)

st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig1, ax1 = plt.subplots()
ax1.imshow(cm)

for i in range(len(cm)):
    for j in range(len(cm)):
        ax1.text(j, i, cm[i, j], ha='center', va='center')

ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")

st.pyplot(fig1)

st.subheader("Make Prediction")

sepal_length = st.number_input("Sepal Length", value=5.0)
sepal_width = st.number_input("Sepal Width", value=3.0)
petal_length = st.number_input("Petal Length", value=4.0)
petal_width = st.number_input("Petal Width", value=1.0)

if st.button("Predict"):
    input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
    input_data = scaler.transform(input_data)
    prediction = model.predict(input_data)
    st.success(f"Predicted Class: {prediction[0]} (1 = Setosa, 0 = Others)")

st.subheader("ROC Curve")

y_score = model.decision_function(X_test)

fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

fig2, ax2 = plt.subplots()
ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
ax2.plot([0, 1], [0, 1])

ax2.set_xlabel("False Positive Rate")
ax2.set_ylabel("True Positive Rate")
ax2.set_title("ROC Curve")

ax2.legend()

st.pyplot(fig2)

st.subheader("Decision Boundary (2D Visualization)")

X_vis = X[:, :2]

X_train_vis, X_test_vis, y_train_vis, y_test_vis = train_test_split(
    X_vis, y_binary, test_size=test_size, random_state=42
)

scaler_vis = StandardScaler()
X_train_vis = scaler_vis.fit_transform(X_train_vis)

model_vis = SVC(kernel=kernel)
model_vis.fit(X_train_vis, y_train_vis)

h = 0.02
x_min, x_max = X_train_vis[:, 0].min() - 1, X_train_vis[:, 0].max() + 1
y_min, y_max = X_train_vis[:, 1].min() - 1, X_train_vis[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h)
)

grid = np.c_[xx.ravel(), yy.ravel()]
Z = model_vis.predict(grid)
Z = Z.reshape(xx.shape)

fig3, ax3 = plt.subplots()
ax3.contourf(xx, yy, Z, alpha=0.3)

ax3.scatter(X_train_vis[:, 0], X_train_vis[:, 1], c=y_train_vis)

ax3.set_xlabel("Sepal Length")
ax3.set_ylabel("Sepal Width")
ax3.set_title("Decision Boundary")

st.pyplot(fig3)