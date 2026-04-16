
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree 
from sklearn import tree 


st.title("Random Forest Iris Classifier")

# Load and train model
data = load_iris()
X = data.data
y = data.target 

X_train , X_test , y_train , y_test = train_test_split(X , y , test_size = 0.2 , random_state = 1)

model = RandomForestClassifier(n_estimators = 100)

model.fit(X_train , y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test , y_pred)
st.write(f"**Model Accuracy: {accuracy:.2%}**")


st.subheader("First Decision Tree in Forest")
fig = plt.figure(figsize=(12, 8))
plot_tree(model.estimators_[0], feature_names=data.feature_names, 
          class_names=data.target_names, filled=True)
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