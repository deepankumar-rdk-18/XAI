# app_forearm.py

import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import io
import matplotlib.pyplot as plt
from PIL import Image

from tf_keras_vis.utils.model_modifiers import ReplaceToLinear
from tf_keras_vis.utils.scores import BinaryScore
from tf_keras_vis.scorecam import Scorecam

def create_final_visualization(original_img, superimposed_img, prediction, confidence):
    """Combines images into a single graphic with a standardized width."""
    TARGET_WIDTH_PER_IMAGE = 500
    
    h, w, _ = original_img.shape
    aspect_ratio = h / w
    TARGET_HEIGHT = int(TARGET_WIDTH_PER_IMAGE * aspect_ratio)
    
    new_dims = (TARGET_WIDTH_PER_IMAGE, TARGET_HEIGHT)
    img1 = cv2.resize(original_img, new_dims)
    img2 = cv2.resize(superimposed_img, new_dims)

    combined_images = cv2.hconcat([img1, img2])

    BANNER_HEIGHT = 60
    banner_color = (192, 57, 43) if prediction == "Fracture Detected" else (39, 174, 96) # Red or Green
    banner = np.zeros((BANNER_HEIGHT, combined_images.shape[1], 3), dtype=np.uint8)
    banner[:] = banner_color

    text = f"Prediction: {prediction} (Confidence: {confidence:.2f}%)"
    (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    text_x = (banner.shape[1] - text_width) // 2
    text_y = (banner.shape[0] + text_height) // 2
    cv2.putText(banner, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    final_image = cv2.vconcat([combined_images, banner])
    
    return final_image

@st.cache_resource
def load_app_model(model_path):
    try:
        return load_model(model_path)
    except Exception as e:
        st.error(f"Error loading model: {e}. Make sure the model has been trained.")
        return None

# --- Main App Interface ---
st.set_page_config(layout="wide")
st.title("🔬 AI-Powered Forearm Fracture Analysis") # <-- CHANGED
st.write("This tool generates a complete visual report and an explanation of the AI's findings.")

MODEL_PATH = 'forearm_fracture_model.h5' # <-- CHANGED
model = load_app_model(MODEL_PATH)

uploaded_file = st.file_uploader("Choose a forearm X-ray image...", type=["png", "jpg", "jpeg"]) # <-- CHANGED

if uploaded_file and model:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_image_bgr = cv2.imdecode(file_bytes, 1)

    resized_image_for_model = cv2.resize(original_image_bgr, (224, 224))
    img_array_rgb = cv2.cvtColor(resized_image_for_model, cv2.COLOR_BGR2RGB)
    img_array_processed = np.expand_dims(img_array_rgb, axis=0).astype(np.float32)

    score = BinaryScore([1])
    replace2linear = ReplaceToLinear()
    scorecam = Scorecam(model, model_modifier=replace2linear)
    saliency_map = scorecam(score, img_array_processed, penultimate_layer=-1)
    heatmap_raw = saliency_map[0]

    heatmap = cv2.GaussianBlur(heatmap_raw, (15, 15), 0)
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    
    original_image_rgb = cv2.cvtColor(original_image_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(frameon=False)
    ax.imshow(original_image_rgb)
    ax.imshow(cv2.resize(heatmap, (original_image_rgb.shape[1], original_image_rgb.shape[0])), cmap='inferno', alpha=0.6)
    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    buf.seek(0)
    superimposed_image_pil = Image.open(buf)
    superimposed_image_pil = superimposed_image_pil.convert('RGB')
    superimposed_image_rgb = np.array(superimposed_image_pil)
    plt.close(fig)

    prediction_score = model.predict(img_array_processed / 255.0)[0][0]

    if prediction_score > 0.5:
        prediction_text = "Fracture Detected"
        confidence = prediction_score * 100
    else:
        prediction_text = "No Fracture Detected"
        confidence = (1 - prediction_score) * 100

    final_output_image = create_final_visualization(original_image_rgb, superimposed_image_rgb, prediction_text, confidence)
    
    _, col2, _ = st.columns([1, 4, 1])
    with col2:
        st.image(final_output_image, caption="AI Generated Diagnostic Report", use_container_width=True)

    st.subheader("Explanation of AI Findings")
    if prediction_text == "Fracture Detected":
        st.warning(f"""
        Based on its analysis, the AI has identified features highly indicative of a fracture with a confidence of **{confidence:.2f}%**.

        The visual report highlights the area of concern. The AI's attention was primarily focused on **a specific region within the forearm anatomy**. This is represented by the bright, intense glow on the heatmap overlay. Such a concentrated area of activation suggests the model identified anomalies, like potential bone discontinuities or misalignments, which are key signs of a fracture. While this tool provides a powerful preliminary analysis and pinpoints the likely injury site, this finding requires definitive confirmation by a qualified radiologist.
        """)
    else:
        st.success(f"""
        The AI did not find sufficient evidence of a fracture, predicting 'No Fracture' with **{confidence:.2f}%** confidence.

        The heatmap shows minimal areas of high activation, indicating the model did not identify a specific region of concern that would typically be associated with a break. While the AI's analysis is negative, a radiologist's review is still recommended for a conclusive diagnosis and to ensure no subtle injuries were missed.
        """)
