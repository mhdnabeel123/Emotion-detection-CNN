import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("📷 Camera Test - Working Version")

# Method 1: Streamlit's built-in camera (This WILL work)
st.header("1. Streamlit Camera Input (Recommended)")

camera_image = st.camera_input("Take a picture with Streamlit's camera")

if camera_image is not None:
    st.success("✅ Streamlit camera is working!")
    
    # Convert to numpy array for OpenCV processing
    bytes_data = camera_image.getvalue()
    cv_image = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
    
    # Display the image
    st.image(camera_image, caption="Photo taken with Streamlit camera", use_column_width=True)
    
    # You can now process this image with OpenCV
    st.write(f"Image shape: {cv_image.shape}")
    st.success("🎉 You can now use this image for emotion detection!")
else:
    st.info("👆 Click above to activate your camera")

# Method 2: Check if camera exists
st.header("2. Camera Availability Check")

# This checks if camera would be available without actually opening it
try:
    # Just check if we can create a VideoCapture object
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        st.success("✅ Camera device is detected by OpenCV")
        # Don't try to read frames in Streamlit - just check availability
        cap.release()
    else:
        st.warning("⚠️ Camera device exists but cannot be opened in this environment")
except Exception as e:
    st.error(f"❌ Camera check error: {e}")

# Method 3: File uploader as alternative
st.header("3. Alternative: Upload Image")
uploaded_file = st.file_uploader("Or upload an image file", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.success("✅ Image uploaded successfully!")