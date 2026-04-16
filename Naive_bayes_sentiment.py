import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

st.title("Sentiment Analysis using Naive Bayes")

data = {
    "text": [
        "I love this product",
        "This is amazing",
        "Very happy with the service",
        "I hate this",
        "Worst experience ever",
        "Not good at all",
        "Absolutely fantastic",
        "Really bad quality",
        "I am satisfied",
        "Terrible and disappointing"
    ],
    "label": [
        "positive", "positive", "positive",
        "negative", "negative", "negative",
        "positive", "negative", "positive", "negative"
    ]
}

df = pd.DataFrame(data)

st.subheader("Dataset")
st.dataframe(df)

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Model Performance")
st.write("Accuracy:", accuracy)

st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

st.subheader("Enter Text for Sentiment Prediction")

user_input = st.text_area("Enter a sentence:")

if st.button("Predict"):
    input_vec = vectorizer.transform([user_input])
    prediction = model.predict(input_vec)
    st.success(f"Sentiment: {prediction[0]}")