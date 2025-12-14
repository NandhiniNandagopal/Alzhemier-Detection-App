# app.py
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import gdown
import os

# -----------------------------
# Step 1: Download model if not exists
# -----------------------------
model_path = 'Alzhemier.h5'
if not os.path.exists(model_path):
    # Replace this link with your Google Drive shareable link
    url = 'https://drive.google.com/file/d/1mEaFxH5n5Bgx0UCpPKOVzBoLqjJEhO1T/view?usp=drive_link'
    st.write("Downloading model, please wait...")
    gdown.download(url, model_path, quiet=False)
    st.write("Model downloaded!")

# -----------------------------
# Step 2: Load the model
# -----------------------------
model = load_model(model_path)

# -----------------------------
# Step 3: Class names
# -----------------------------
class_names = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']

# -----------------------------
# Step 4: Streamlit UI
# -----------------------------
st.title("Alzheimer's Disease Detection")
st.write("Upload a brain image to predict the stage of Alzheimer.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    # -----------------------------
    # Step 5: Preprocess image
    # -----------------------------
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # -----------------------------
    # Step 6: Make prediction
    # -----------------------------
    prediction = model.predict(img_array)
    ind = np.argmax(prediction[0])
    st.write(f"Predicted Class: **{class_names[ind]}**")
