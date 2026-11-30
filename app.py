"""Streamlit app: upload an image, get REAL vs AI-generated with a confidence score.

Run with:  streamlit run app.py
"""
from pathlib import Path

import streamlit as st
from PIL import Image

from model import load_model, predict

WEIGHTS = Path(__file__).parent / "models" / "classifier.pt"

st.set_page_config(page_title="Deepfake Image Classifier", page_icon="🔍", layout="centered")
st.title("Deepfake Image Classifier")
st.write("Upload an image to check whether it looks like a real photo or an AI-generated one.")


@st.cache_resource
def get_model():
    return load_model(WEIGHTS)


if not WEIGHTS.exists():
    st.error(
        "No trained model found at `models/classifier.pt`. "
        "Run `train.ipynb` (e.g. on Google Colab) and copy the saved weights there."
    )
    st.stop()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Analysing..."):
        label, confidence = predict(get_model(), image)

    if label == "REAL":
        st.success(f"Real photo ({confidence:.1%} confidence)")
    else:
        st.error(f"AI-generated ({confidence:.1%} confidence)")
    st.progress(confidence)

    st.caption(
        "Results are probabilistic. The model was trained on CIFAKE (32x32 images), "
        "so it is most reliable on small, low-detail images similar to that dataset."
    )
