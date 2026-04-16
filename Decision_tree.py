import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn import tree 
import matplotlib.pyplot as plt


st.title("Decision Tree Visualization")

data = load_iris()
X = data.data
y = data.target

model = DecisionTreeClassifier()
model.fit(X , y)

st.write("Feature Names : " , data.feature_names)
st.write("Target Names: " , data.target_names)

fig = plt.figure(figsize = (10 , 6))
tree.plot_tree(model , feature_names = data.feature_names
               ,class_names = data.target_names , filled = True)

st.pyplot(fig)


st.header("Predict Iris Species")
st.write("Enter the measurements to predict the iris species:")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider("Sepal Length (cm)", min_value=4.0, max_value=8.0, value=5.5, step=0.1)
    sepal_width = st.slider("Sepal Width (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)

with col2:
    petal_length = st.slider("Petal Length (cm)", min_value=1.0, max_value=7.0, value=3.5, step=0.1)
    petal_width = st.slider("Petal Width (cm)", min_value=0.1, max_value=2.5, value=1.2, step=0.1)


if st.button("Predict Species"):
    new_sample = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(new_sample)
    prediction_proba = model.predict_proba(new_sample)
    
    predicted_species = data.target_names[prediction[0]]
    
    st.success(f"**Predicted Species: {predicted_species}**")
    
    
    st.write("**Prediction Confidence:**")
    for i, species in enumerate(data.target_names):
        st.write(f"- {species}: {prediction_proba[0][i]:.2%}")