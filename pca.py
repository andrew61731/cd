# ============================================
# PCA - STREAMLIT APP (IRIS DATASET)
# ============================================

# 1. Import Libraries
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 2. Title
st.title("PCA - Dimensionality Reduction (Iris Dataset)")

# 3. Load Dataset
data = load_iris()
X = data.data
df = pd.DataFrame(X, columns=data.feature_names)

st.subheader("Dataset Preview")
st.write(df.head())

# 4. Preprocessing (Scaling)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. User Input (Number of Components)
k = st.slider("Select number of components (k)", 1, 4, 2)

# 6. PCA Model
pca = PCA(n_components=k)
X_pca = pca.fit_transform(X_scaled)

# 7. Output Shapes
st.write("Original Shape:", X_scaled.shape)
st.write("Reduced Shape:", X_pca.shape)

# 8. Explained Variance
st.subheader("Explained Variance Ratio")
st.write(pca.explained_variance_ratio_)

# 9. Eigenvalues & Components
st.subheader("Eigenvalues")
st.write(pca.explained_variance_)

st.subheader("Eigenvectors (Components)")
st.write(pca.components_)

# 10. Visualization (Only if k >= 2)
if k >= 2:
    st.subheader("PCA Visualization (2D)")
    
    fig, ax = plt.subplots()
    ax.scatter(X_pca[:, 0], X_pca[:, 1])
    
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("PCA Projection")
    
    st.pyplot(fig)
else:
    st.info("Select at least 2 components to see visualization.")