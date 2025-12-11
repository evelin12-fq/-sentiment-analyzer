import streamlit as st
from model_utils import load_sentiment_model, analyze_sentiment

st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("📝 Sentiment Analyzer (AI Powered)")
st.write("Enter any text and the AI model will classify the sentiment.")

model, tokenizer = load_sentiment_model()

user_input = st.text_area("Enter text here:", height=200)

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        label, score = analyze_sentiment(model, tokenizer, user_input)
        st.success(f"Prediction: **{label}** (Confidence: {score:.2f})")
