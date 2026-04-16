import streamlit as st
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.title("Decision Tree Overfitting Demo")

data = load_iris()
X = data.data
y = data.target

max_depth = st.slider("Max Depth (Control Overfitting)", 1, 10, 5)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3
)

model = DecisionTreeClassifier(max_depth=max_depth)
model.fit(X_train, y_train)

train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))

st.write("Training Accuracy:", train_acc)
st.write("Testing Accuracy:", test_acc)