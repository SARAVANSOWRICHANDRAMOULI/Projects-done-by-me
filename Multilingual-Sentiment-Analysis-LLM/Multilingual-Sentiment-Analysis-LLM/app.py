import streamlit as st
from transformers import pipeline

# Load Hugging Face LLM
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment"
    )

classifier = load_model()

# Label Mapping
label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

# Page Configuration
st.set_page_config(
    page_title="Multi-Language Sentiment Analysis",
    page_icon="🌍",
    layout="centered"
)

# Title
st.title("🌍 Multi-Language Sentiment Analysis with LLM")

st.write("""
This application analyzes sentiment in:
- English
- Hindi
- Spanish
- French
""")

# Text Input
text = st.text_area(
    "Enter Text",
    height=150,
    placeholder="Type text here..."
)

# File Upload
uploaded_file = st.file_uploader(
    "Upload a Text File",
    type=["txt"]
)

if uploaded_file is not None:
    text = uploaded_file.read().decode("utf-8")

# Analyze Button
if st.button("Analyze Sentiment"):

    if text.strip() == "":
        st.warning("Please enter text or upload a file.")

    else:

        with st.spinner("Analyzing sentiment..."):

            result = classifier(text[:512])[0]

        sentiment = label_map.get(
            result["label"],
            result["label"]
        )

        confidence = result["score"]

        st.subheader("Prediction Result")

        # Color-coded sentiment display
        if sentiment == "Positive":
            st.success(f"😊 Sentiment: {sentiment}")

        elif sentiment == "Negative":
            st.error(f"😞 Sentiment: {sentiment}")

        else:
            st.warning(f"😐 Sentiment: {sentiment}")

        # Confidence Score
        st.metric(
            label="Confidence Score",
            value=f"{confidence:.2%}"
        )

        # Progress Bar
        st.progress(float(confidence))

        # Raw Output
        st.write("### Model Output")
        st.json(result)
