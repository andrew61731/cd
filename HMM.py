import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from hmmlearn import hmm
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler

st.title("HMM on Diabetes Dataset (Fixed Dataset)")

# ---------------------------
# Load Diabetes Dataset
# ---------------------------
diabetes = load_diabetes()
data = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)

st.subheader("Diabetes Dataset Preview")
st.dataframe(data.head())

# ---------------------------
# Column Selection
# ---------------------------
column = st.selectbox("Select feature column for sequence:", data.columns)

sequence = data[column].values.reshape(-1, 1)

# Normalize data
scaler = StandardScaler()
sequence = scaler.fit_transform(sequence)

# ---------------------------
# HMM Parameters
# ---------------------------
n_states = st.slider("Number of Hidden States", 2, 10, 3)

model = hmm.GaussianHMM(n_components=n_states, covariance_type="diag", n_iter=200)
model.fit(sequence)

st.success("HMM Model Trained Successfully!")

# ---------------------------
# Predict Hidden States
# ---------------------------
hidden_states = model.predict(sequence)

st.subheader("Hidden States Sequence")
st.write(hidden_states)

# ---------------------------
# Generate New Sequence
# ---------------------------
n_samples = st.slider("Generate Sequence Length", 10, 200, 50)
generated_data, generated_states = model.sample(n_samples)

st.subheader("Generated Sequence")
st.write(generated_data.flatten())

# ---------------------------
# Plot Sequence
# ---------------------------
st.subheader("Generated Sequence Plot")
fig, ax = plt.subplots()
ax.plot(generated_data)
st.pyplot(fig)

# ---------------------------
# State Transition Diagram
# ---------------------------
st.subheader("State Transition Diagram")

trans_matrix = model.transmat_

G = nx.DiGraph()

# Add nodes
for i in range(n_states):
    G.add_node(f"S{i}")

# Add edges
for i in range(n_states):
    for j in range(n_states):
        if trans_matrix[i][j] > 0.01:
            G.add_edge(f"S{i}", f"S{j}", weight=round(trans_matrix[i][j], 2))

pos = nx.spring_layout(G)

fig2, ax2 = plt.subplots()

nx.draw(G, pos, with_labels=True,
        node_size=2000,
        font_size=10,
        ax=ax2)

edge_labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax2)

st.pyplot(fig2)