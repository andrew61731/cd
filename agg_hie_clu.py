import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

st.title("Agglomerative Hierarchical Clustering")

n_samples = st.slider("Number of Samples", 50, 500, 150)
n_clusters = st.slider("Number of Clusters", 2, 10, 3)
linkage_method = st.selectbox("Linkage Method", ["ward", "complete", "average", "single"])

X, _ = make_blobs(n_samples=n_samples, centers=n_clusters, random_state=42)

model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
labels = model.fit_predict(X)

st.subheader("Cluster Visualization")

fig1, ax1 = plt.subplots()
ax1.scatter(X[:, 0], X[:, 1], c=labels)
ax1.set_title("Clusters")
st.pyplot(fig1)

st.subheader("Dendrogram")

Z = linkage(X, method=linkage_method)

fig2, ax2 = plt.subplots(figsize=(8, 4))
dendrogram(Z, ax=ax2)
ax2.set_title("Dendrogram")
st.pyplot(fig2)