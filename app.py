import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load model & vectorizer (we will save them next)
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

st.title("Fake Review Detector")

review = st.text_area("Enter a review:")

if st.button("Predict"):
    # Feature creation
    exclamation_count = review.count('!')
    uppercase_count = sum(1 for c in review if c.isupper())
    word_count = len(review.split())

    # TF-IDF transform
    text_vector = tfidf.transform([review])

    from scipy.sparse import hstack
    features = np.array([[exclamation_count, uppercase_count, word_count]])
    final_input = hstack([text_vector, features])

    prediction = model.predict(final_input)[0]

    if prediction == 1:
        st.error("🚨 Fake Review")
    else:
        st.success("✅ Real Review")