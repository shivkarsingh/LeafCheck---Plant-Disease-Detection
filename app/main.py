import os
import json
from io import BytesIO
from PIL import Image
import numpy as np
import tensorflow as tf
import streamlit as st


working_dir = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(working_dir, "trained_model", "plant_disease_prediction_model.h5")
CLASS_JSON_PATH = os.path.join(working_dir, "class_indices.json")


@st.cache_resource(show_spinner=False)
def load_model(path):

    return tf.keras.models.load_model(path)


@st.cache_data
def load_class_indices(path):
    with open(path, "r") as f:
        return json.load(f)


model = load_model(MODEL_PATH)
class_indices = load_class_indices(CLASS_JSON_PATH)


def load_and_preprocess_image(file_like, target_size=(224, 224)):
    """
    Accepts a file path string or a file-like object (BytesIO / UploadedFile),
    returns a numpy array shaped (1, H, W, 3) scaled to [0,1].
    """

    img = Image.open(file_like)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(target_size)


    img_array = np.array(img).astype("float32") / 255.0


    if img_array.ndim == 2:

        img_array = np.stack([img_array] * 3, axis=-1)


    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_image_class(model, file_like, class_indices):
    preprocessed = load_and_preprocess_image(file_like)
    preds = model.predict(preprocessed)
    predicted_index = int(np.argmax(preds, axis=1)[0])

    if str(predicted_index) in class_indices:
        name = class_indices[str(predicted_index)]
    elif predicted_index in class_indices:
        name = class_indices[predicted_index]
    else:
        name = f"Unknown ({predicted_index})"
    return name



st.set_page_config(page_title="Plant Disease Classifier", layout="centered")
st.title("🌿 Plant Disease Classifier")

st.write("Upload a leaf image (jpg, png). Model will attempt to classify disease.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded image", use_container_width=False, width=300)
    except Exception as e:
        st.error("Could not open image. Make sure the file is a valid image.")
        st.stop()

    if st.button("Classify"):
        with st.spinner("Classifying..."):

            uploaded_bytes = uploaded_file.getvalue()
            prediction = predict_image_class(model, BytesIO(uploaded_bytes), class_indices)
        st.success(f"Prediction: **{prediction}**")
