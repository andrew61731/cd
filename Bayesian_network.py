import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination

import networkx as nx

st.title("Bayesian Network on Iris Dataset")

# -------------------------------
# 1. Load Dataset
# -------------------------------
data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# -------------------------------
# 2. Discretization
# -------------------------------
discretizer = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform')
df_discrete = pd.DataFrame(discretizer.fit_transform(df), columns=df.columns)
df_discrete = df_discrete.astype(int)

# -------------------------------
# 3. Define Model
# -------------------------------
model = DiscreteBayesianNetwork([
    ('sepal length (cm)', 'target'),
    ('sepal width (cm)', 'target'),
    ('petal length (cm)', 'target'),
    ('petal width (cm)', 'target')
])

model.fit(df_discrete, estimator=MaximumLikelihoodEstimator)

inference = VariableElimination(model)

# -------------------------------
# 4. Network Visualization
# -------------------------------
st.subheader("Bayesian Network Structure")

G = nx.DiGraph()
G.add_edges_from(model.edges())

fig, ax = plt.subplots()
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=2000, ax=ax)

st.pyplot(fig)

# -------------------------------
# 5. Predictions for Evaluation
# -------------------------------
st.subheader("Model Evaluation")

y_true = df_discrete['target']
y_pred = []

for _, row in df_discrete.iterrows():
    evidence = {
        'sepal length (cm)': row['sepal length (cm)'],
        'sepal width (cm)': row['sepal width (cm)'],
        'petal length (cm)': row['petal length (cm)'],
        'petal width (cm)': row['petal width (cm)']
    }

    result = inference.query(variables=['target'], evidence=evidence)
    pred = np.argmax(result.values)
    y_pred.append(pred)

# -------------------------------
# 6. Metrics
# -------------------------------
accuracy = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

st.metric("Accuracy", f"{accuracy:.4f}")

st.subheader("Confusion Matrix")
st.write(cm)

st.subheader("Classification Report")
st.text(classification_report(y_true, y_pred))

# -------------------------------
# 7. Confusion Matrix Plot
# -------------------------------
fig2, ax2 = plt.subplots()
ax2.imshow(cm)
ax2.set_title("Confusion Matrix")

st.pyplot(fig2)