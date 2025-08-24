# streamlit run app.py
import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from tensorflow.keras.models import Model
import json

st.set_page_config(page_title="CNN Brain Tumor Detection", layout="wide")

def load_css():
    css_path = "templates\\style.css"
    try:
        if not os.path.exists(css_path):
            st.warning(f"{css_path} not found. Using default styling.")
            return
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"Error loading {css_path}: {str(e)}. Using default styling.")

load_css()

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('model\\cnn_brain_tumor_improved.h5')
        grad_model = Model(inputs=model.inputs, outputs=[model.get_layer('last_conv').output, model.output])
        return model, grad_model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None

model, grad_model = load_model()

if 'uploaded_images' not in st.session_state:
    st.session_state.uploaded_images = []
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []
if 'image_results' not in st.session_state:
    st.session_state.image_results = {}

def preprocess_image(image, dim=(64, 64)):
    img = np.array(image.convert('L'))
    img = cv2.resize(img, dim)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    img = np.expand_dims(img, axis=-1)
    return img

def generate_gradcam_heatmap(img_array, model, grad_model):
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]
    
    grads = tape.gradient(loss, conv_outputs)[0]
    weights = tf.reduce_mean(grads, axis=(0, 1))
    heatmap = tf.reduce_sum(tf.multiply(conv_outputs[0], weights), axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-10
    
    return heatmap.numpy(), conv_outputs

def generate_activation_map(conv_outputs):
    activation_map = tf.reduce_sum(tf.square(conv_outputs), axis=-1).numpy()[0]
    activation_map = cv2.resize(activation_map, (64, 64))
    activation_map = np.maximum(activation_map, 0)
    activation_map /= np.max(activation_map) + 1e-10
    return activation_map

def overlay_heatmap(image, heatmap, dim=(64, 64), colormap=cv2.COLORMAP_JET):
    img = np.array(image.convert('RGB'))
    img = cv2.resize(img, dim)
    heatmap = cv2.resize(heatmap, dim)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, colormap)
    superimposed_img = heatmap * 0.4 + img
    return Image.fromarray(np.clip(superimposed_img, 0, 255).astype(np.uint8))

def plot_confidence_distribution(confidence):
    data = {
        'Category': ['Tumor', 'No Tumor'],
        'Confidence': [confidence, 100 - confidence]
    }
    return {
        "type": "bar",
        "data": {
            "labels": data['Category'],
            "datasets": [{
                "label": "Confidence",
                "data": data['Confidence'],
                "backgroundColor": ["#ff4d4f", "#2f9e44"],
                "borderColor": ["#cc0000", "#237804"],
                "borderWidth": 1
            }]
        },
        "options": {
            "scales": {
                "y": {"beginAtZero": True, "title": {"display": True, "text": "Confidence (%)"}},
                "x": {"title": {"display": True, "text": "Prediction"}}
            },
            "plugins": {
                "legend": {"display": False},
                "title": {"display": True, "text": "Prediction Confidence Distribution"}
            }
        }
    }

def plot_prediction_trend(history):
    if len(history) < 2:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(1, len(history) + 1)),
        y=history,
        mode='lines+markers',
        line=dict(color='#2563eb'),
        marker=dict(size=8)
    ))
    fig.update_layout(
        title="Prediction Confidence Trend",
        xaxis_title="Prediction Number",
        yaxis_title="Confidence (%)",
        yaxis=dict(range=[0, 100]),
        template="plotly_white"
    )
    return fig

def plot_feature_importance(conv_outputs):
    channel_norms = np.linalg.norm(conv_outputs[0], axis=(0, 1))
    top_channels = np.argsort(channel_norms)[-5:][::-1]
    importance = channel_norms[top_channels]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"Channel {i+1}" for i in top_channels],
        y=importance,
        marker_color='#2563eb'
    ))
    fig.update_layout(
        title="Top Feature Channel Importance",
        xaxis_title="Channel",
        yaxis_title="Activation Norm",
        template="plotly_white"
    )
    return fig

def validate_image(file):
    if file.size > 5 * 1024 * 1024:
        return False, "File size exceeds 5MB limit"
    if file.type not in ['image/png', 'image/jpeg', 'image/jpg']:
        return False, "Invalid file type. Please upload PNG, JPG, or JPEG"
    return True, ""

def main():
    st.title("CNN Brain Tumor Detection")
    st.markdown("""
        Upload one or more MRI images (PNG/JPG, max 5MB each) to detect brain tumors using an improved CNN. 
        View detailed visualizations including Grad-CAM heatmaps, activation maps, confidence distributions, 
        prediction trends, and feature importance. Click 'Clear All Uploads' to reset.
        *Note: This is a demo. Consult a medical professional for accurate diagnosis.*
    """)

    if st.button("Clear All Uploads"):
        st.session_state.uploaded_images = []
        st.session_state.prediction_history = []
        st.session_state.image_results = {}
        st.rerun()

    uploaded_files = st.file_uploader("Upload MRI Images", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)

    if uploaded_files:
        for file in uploaded_files:
            is_valid, error_msg = validate_image(file)
            if not is_valid:
                st.error(f"Error with {file.name}: {error_msg}")
                continue
            
            image = Image.open(file)
            image_id = file.name
            if image_id not in [img['id'] for img in st.session_state.uploaded_images]:
                st.session_state.uploaded_images.append({'id': image_id, 'image': image})

    if st.session_state.uploaded_images:
        st.subheader("Uploaded Images")
        cols = st.columns(3)
        for idx, img_data in enumerate(st.session_state.uploaded_images):
            with cols[idx % 3]:
                st.image(img_data['image'], caption=img_data['id'], width=150)
                if st.button("Analyze", key=f"analyze_{img_data['id']}"):
                    with st.spinner(f"Processing {img_data['id']}..."):
                        try:
                            img_array = preprocess_image(img_data['image'])
                            if model is None:
                                st.error("Model not loaded. Please ensure the model file is available.")
                                return
                            
                            conv_outputs, prediction = grad_model.predict(img_array)
                            result = 'Tumor Detected' if prediction[0][0] > 0.6 else 'No Tumor Detected'
                            confidence = float(prediction[0][0]) * 100 if result == 'Tumor Detected' else (1 - float(prediction[0][0])) * 100
                            
                            st.session_state.image_results[img_data['id']] = {
                                'result': result,
                                'confidence': confidence,
                                'conv_outputs': conv_outputs
                            }
                            st.session_state.prediction_history.append(confidence)

                            st.subheader(f"Results for {img_data['id']}")
                            st.write(f"**Prediction**: {result}")
                            st.write(f"**Confidence**: {confidence:.2f}%")

                            heatmap, conv_outputs = generate_gradcam_heatmap(img_array, model, grad_model)
                            heatmap_image = overlay_heatmap(img_data['image'], heatmap)
                            st.image(heatmap_image, caption="Tumor Localization Heatmap (Red: High Probability)", use_container_width=True)

                            activation_map = generate_activation_map(conv_outputs)
                            activation_image = overlay_heatmap(img_data['image'], activation_map, colormap=cv2.COLORMAP_VIRIDIS)
                            st.image(activation_image, caption="Activation Map (Green: High Activation)", use_container_width=True)

                            st.subheader("Confidence Distribution")
                            confidence_chart = plot_confidence_distribution(confidence)
                            st.write(f'<div id="confidence-chart-{img_data["id"]}"></div>', unsafe_allow_html=True)
                            st.components.v1.html(f"""
                                <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
                                <canvas id="confidenceCanvas-{img_data['id']}"></canvas>
                                <script>
                                    const ctx = document.getElementById('confidenceCanvas-{img_data['id']}').getContext('2d');
                                    new Chart(ctx, {json.dumps(confidence_chart, ensure_ascii=False)});
                                </script>
                            """, height=300)

                            importance_fig = plot_feature_importance(conv_outputs)
                            st.plotly_chart(importance_fig, use_container_width=True)

                        except Exception as e:
                            st.error(f"Error processing {img_data['id']}: {str(e)}")
                
                if st.button("Remove", key=f"remove_{img_data['id']}"):
                    st.session_state.uploaded_images = [img for img in st.session_state.uploaded_images if img['id'] != img_data['id']]
                    st.session_state.image_results.pop(img_data['id'], None)
                    st.rerun()

    if len(st.session_state.prediction_history) >= 2:
        st.subheader("Prediction Confidence Trend")
        trend_fig = plot_prediction_trend(st.session_state.prediction_history)
        st.plotly_chart(trend_fig, use_container_width=True)

if __name__ == "__main__":
    os.makedirs('static\\uploads', exist_ok=True)
    main()