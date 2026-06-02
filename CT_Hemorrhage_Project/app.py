import streamlit as st
from PIL import Image
from model.classifier import predict_and_gradcam

st.set_page_config(page_title="Brain Hemorrhage Detection", page_icon="🧠", layout="centered")

st.title("🧠 Brain Hemorrhage Detection using Deep Learning")
st.write("Upload a CT scan image to detect intracranial hemorrhage and visualize affected regions.")

uploaded = st.file_uploader("Upload CT Scan Image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded CT Scan", use_container_width=True)

    with st.spinner("Analyzing the scan..."):
        heatmap, pred_class, confidence = predict_and_gradcam(img)

    st.subheader("Diagnosis Result")
    st.write(f"**Prediction:** {pred_class}")
    st.write(f"**Confidence:** {confidence*100:.2f}%")

    st.subheader("Highlighted Region (Grad-CAM Heatmap)")
    st.image(heatmap, use_container_width=True)
else:
    st.info("Please upload a CT scan image to begin.")
