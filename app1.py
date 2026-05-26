import streamlit as st
import numpy as np
import cv2
from PIL import Image

# Import your existing modules
from displayTumor import DisplayTumor
from predictTumor import predictTumor

st.set_page_config(page_title="Brain Tumor Detection", layout="centered")

st.title("🧠 Brain Tumor Detection App")

st.write("Upload an MRI image to detect tumor and visualize the tumor region.")

# Upload image
uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    image = Image.open(uploaded_file)
    img = np.array(image)

    # Convert RGB → BGR (for OpenCV compatibility)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    st.subheader("Uploaded Image")
    st.image(image, use_column_width=True)

    # Predict tumor
    if st.button("Detect Tumor"):
        result = predictTumor(img)

        if result > 0.5:
            st.error("Tumor Detected ❗")
        else:
            st.success("No Tumor ✅")

    # Show tumor region
    if st.button("Show Tumor Region"):
        display = DisplayTumor()

        display.readImage(img)
        display.removeNoise()
        tumor_img = display.displayTumor()

        if tumor_img is not None and tumor_img.size > 0:
            # Convert BGR → RGB for display
            tumor_img = cv2.cvtColor(tumor_img, cv2.COLOR_BGR2RGB)

            st.subheader("Tumor Region")
            st.image(tumor_img, use_column_width=True)
        else:
            st.warning("Could not detect tumor region.")