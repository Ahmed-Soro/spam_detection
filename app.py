
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="Spam Detector",
    page_icon="📩",
    layout="centered"
)

# Application title
st.title("📩 Spam Message Detector")
st.write(
    "Enter a message below and let Machine Learning "
    "determine whether it is Spam or Ham."
)

# User input
message = st.text_area(
    "Enter your message:",
    placeholder="Example: Congratulations! You won a free prize!"
)

# Prediction
if st.button("Predict", type="primary"):

    if message.strip():

        # Transform text using fitted TF-IDF
        message_vector = vectorizer.transform([message])

        # Predict
        prediction = model.predict(message_vector)[0]

        # Display result
        if prediction == 1:
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is HAM (Legitimate)")

    else:
        st.warning("Please enter a message first.")
