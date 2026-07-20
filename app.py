import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile

st.title("📷 Object Detection using YOLO")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        image.save(tmp.name)

        model = YOLO("yolov8n.pt")
        results = model(tmp.name)

        result_image = results[0].plot()

        st.image(result_image, caption="Detected Objects", use_container_width=True)