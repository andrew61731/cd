
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


st.title("K-Means Clustering - Iris Dataset")


data = load_iris()
X = data.data
df = pd.DataFrame(X, columns=data.feature_names)

st.subheader("Dataset Preview")
st.write(df.head())


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


k = st.slider("Select number of clusters (K)", 2, 10, 3)


model = KMeans(n_clusters=k, random_state=42)
model.fit(X_scaled)


labels = model.labels_


score = silhouette_score(X_scaled, labels)
st.write("Silhouette Score:", score)


centers = model.cluster_centers_
st.write("Cluster Centers:", centers)


st.subheader("Cluster Visualization")

X_plot = X_scaled[:, :2]

fig, ax = plt.subplots()
ax.scatter(X_plot[:, 0], X_plot[:, 1], c=labels)
ax.scatter(centers[:, 0], centers[:, 1], marker='X', s=200)

ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")

st.pyplot(fig)