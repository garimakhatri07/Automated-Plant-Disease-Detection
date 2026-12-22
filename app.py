
import json
from pathlib import Path

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import pandas as pd
from PIL import Image


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).parent

MODEL_PATH = PROJECT_DIR / "final_plant_disease_resnet50.keras"
CLASS_NAMES_PATH = PROJECT_DIR / "class_names.json"

IMG_SIZE = (224, 224)


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PlantCare AI | Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1712;
    color: #f1f5f2;
}

[data-testid="stSidebar"] {
    background-color: #10251b;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #63d69a;
}

.subtitle {
    font-size: 17px;
    color: #b5c9bb;
}

.section-title {
    color: #63d69a;
    font-size: 25px;
    font-weight: 700;
}

.metric-card {
    background-color: #173426;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #28583d;
    text-align: center;
}

.metric-value {
    color: #63d69a;
    font-size: 30px;
    font-weight: bold;
}

.metric-label {
    color: #d1e4d7;
    font-size: 14px;
}

.info-card {
    background-color: #173426;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #28583d;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #91aa99;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MODEL AND CLASS NAMES
# ==========================================

@st.cache_resource
def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r") as file:
        return json.load(file)


try:
    model = load_trained_model()
    class_names = load_class_names()

except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()


# ==========================================
# 5. DISEASE INFORMATION
# ==========================================

disease_info = {

    "Pepper__bell___Bacterial_spot": {
        "description": "Bacterial spot causes small, dark, water-soaked lesions on pepper leaves.",
        "recommendation": "Remove severely affected leaves, avoid overhead watering, and maintain proper plant spacing."
    },

    "Pepper__bell___healthy": {
        "description": "The pepper leaf appears healthy with no visible signs of disease.",
        "recommendation": "Continue regular watering, balanced fertilization, and routine plant monitoring."
    },

    "Potato___Early_blight": {
        "description": "Early blight is a fungal disease that produces brown spots with concentric rings.",
        "recommendation": "Remove infected leaves, avoid wetting foliage, and maintain good field sanitation."
    },

    "Potato___Late_blight": {
        "description": "Late blight can cause dark lesions and rapid deterioration of potato leaves.",
        "recommendation": "Remove infected plant material and seek locally approved disease-management guidance."
    },

    "Potato___healthy": {
        "description": "The potato leaf appears healthy with no visible disease symptoms.",
        "recommendation": "Maintain proper irrigation, nutrition, and regular crop inspection."
    },

    "Tomato_Bacterial_spot": {
        "description": "Bacterial spot produces dark, small lesions on tomato leaves.",
        "recommendation": "Remove affected foliage, avoid overhead irrigation, and disinfect gardening tools."
    },

    "Tomato_Early_blight": {
        "description": "Early blight produces brown circular spots, often with a target-like pattern.",
        "recommendation": "Remove infected leaves, improve air circulation, and avoid excessive leaf moisture."
    },

    "Tomato_Late_blight": {
        "description": "Late blight causes dark, water-soaked lesions that can spread rapidly.",
        "recommendation": "Remove affected plants or foliage where appropriate and obtain local agricultural guidance."
    },

    "Tomato_Leaf_Mold": {
        "description": "Leaf mold commonly produces yellow patches and mold growth on the underside of leaves.",
        "recommendation": "Improve ventilation, reduce humidity, and avoid excessive watering."
    },

    "Tomato_Septoria_leaf_spot": {
        "description": "Septoria leaf spot produces small circular spots with dark borders.",
        "recommendation": "Remove infected lower leaves and avoid splashing water onto foliage."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": "Spider mite damage can cause tiny yellow or pale spots on leaves.",
        "recommendation": "Inspect leaf undersides, monitor mite activity, and use appropriate integrated pest management."
    },

    "Tomato__Target_Spot": {
        "description": "Target spot causes circular brown lesions with concentric rings.",
        "recommendation": "Remove infected foliage and improve air circulation around plants."
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "This viral disease can cause yellowing, upward leaf curling, and stunted growth.",
        "recommendation": "Monitor whitefly populations, remove severely affected plants where appropriate, and control insect vectors."
    },

    "Tomato__Tomato_mosaic_virus": {
        "description": "Tomato mosaic virus can cause mottled leaf patterns and distorted plant growth.",
        "recommendation": "Remove infected plants where appropriate and sanitize tools and hands before handling healthy plants."
    },

    "Tomato_healthy": {
        "description": "The tomato leaf appears healthy with no visible signs of disease.",
        "recommendation": "Continue regular crop monitoring, proper watering, and balanced plant nutrition."
    }
}


# ==========================================
# 6. IMAGE PREPROCESSING
# ==========================================

def preprocess_uploaded_image(image):

    img_array = np.array(
        image.resize(IMG_SIZE)
    ).astype(np.float32)

    img_array = tf.keras.applications.resnet50.preprocess_input(
        img_array
    )

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    return img_array


# ==========================================
# 7. GRAD-CAM FUNCTION
# ==========================================

def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name,
    pred_index=None
):

    backbone = model.get_layer("resnet50")

    conv_layer = backbone.get_layer(
        last_conv_layer_name
    )

    grad_model = tf.keras.Model(
        inputs=backbone.input,
        outputs=[
            conv_layer.output,
            backbone.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, features = grad_model(
            img_array,
            training=False
        )

        x = features

        backbone_index = model.layers.index(
            backbone
        )

        for layer in model.layers[backbone_index + 1:]:

            x = layer(
                x,
                training=False
            )

        predictions = x

        if pred_index is None:
            pred_index = tf.argmax(
                predictions[0]
            )

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(
        class_channel,
        conv_outputs
    )

    if grads is None:
        raise ValueError(
            "Unable to calculate Grad-CAM gradients."
        )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / tf.maximum(
        tf.reduce_max(heatmap),
        1e-10
    )

    return heatmap.numpy()


# ==========================================
# 8. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    "<h1 style='color:#63d69a;'>🌿 PlantCare AI</h1>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    "### Plant Disease Detection System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Disease Detection",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Powered by Deep Learning**"
)

st.sidebar.caption(
    "ResNet50 Transfer Learning Model"
)


# ==========================================
# 9. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">🌱 PlantCare AI Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Intelligent Plant Disease Detection Using Deep Learning</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">97.67%</div>
            <div class="metric-label">Test Accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">15</div>
            <div class="metric-label">Disease Classes</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">20,638</div>
            <div class="metric-label">Dataset Images</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">ResNet50</div>
            <div class="metric-label">Deep Learning Model</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-title">What This System Offers</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h3>🔍 Disease Detection</h3>
            <p>Identify possible plant diseases from uploaded leaf images.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>📊 Top 3 Predictions</h3>
            <p>View the three most likely predicted disease classes and their scores.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h3>🔥 Grad-CAM Visualization</h3>
            <p>Visualize image regions that influenced the model prediction.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>🌿 Recommendations</h3>
            <p>Explore basic information and suggested next steps for each predicted class.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown(
        '<div class="section-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Fine-tuned ResNet50 achieved 97.67% accuracy on the held-out test dataset."
    )

    st.progress(0.9767)

    st.caption(
        "Evaluation result: 97.67% test accuracy on 3,096 test images."
    )


# ==========================================
# 10. DISEASE DETECTION PAGE
# ==========================================

elif page == "Disease Detection":

    st.markdown(
        '<div class="main-title">🔬 Plant Disease Detection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Upload a plant leaf image to analyse its predicted condition.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    uploaded_file = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.markdown(
            "### Uploaded Leaf Image"
        )

        col1, col2 = st.columns([1, 1])

        with col1:

            st.image(
                image,
                caption="Selected Plant Leaf",
                use_container_width=True
            )

        with col2:

            st.markdown("### Image Details")

            st.write(
                "**File name:**",
                uploaded_file.name
            )

            st.write(
                "**Image dimensions:**",
                f"{image.width} × {image.height}"
            )

            st.write(
                "**Image format:**",
                image.format or "RGB"
            )

        st.write("")

        if st.button(
            "🔍 Analyse Plant Leaf",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Analysing plant leaf..."
            ):

                try:

                    img_array = preprocess_uploaded_image(
                        image
                    )

                    predictions = model.predict(
                        img_array,
                        verbose=0
                    )

                    predicted_index = int(
                        np.argmax(predictions[0])
                    )

                    predicted_class = class_names[
                        predicted_index
                    ]

                    confidence = float(
                        predictions[0][predicted_index]
                    ) * 100

                    top_3_indices = np.argsort(
                        predictions[0]
                    )[-3:][::-1]

                    st.session_state.analysis_result = {
                        "predictions": predictions,
                        "predicted_class": predicted_class,
                        "confidence": confidence,
                        "top_3_indices": top_3_indices,
                        "img_array": img_array,
                        "image": image.copy()
                    }

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

        # Display results only after analysis

        if "analysis_result" in st.session_state:

            result = st.session_state.analysis_result

            st.divider()

            st.markdown(
                '<div class="section-title">Prediction Result</div>',
                unsafe_allow_html=True
            )

            predicted_class = result["predicted_class"]

            confidence = result["confidence"]

            clean_name = predicted_class.replace(
                "_",
                " "
            )

            st.success(
                f"Predicted Class: {clean_name}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(confidence / 100, 1.0)
            )

            st.divider()

            # TOP 3 PREDICTIONS

            st.markdown(
                '<div class="section-title">Top 3 Predictions</div>',
                unsafe_allow_html=True
            )

            predictions = result["predictions"]

            top_3_indices = result["top_3_indices"]

            chart_data = []

            for index in top_3_indices:

                class_name = class_names[index].replace(
                    "_",
                    " "
                )

                score = float(
                    predictions[0][index]
                ) * 100

                st.write(
                    f"**{class_name}** — {score:.2f}%"
                )

                st.progress(
                    min(score / 100, 1.0)
                )

                chart_data.append({
                    "Disease Class": class_name,
                    "Confidence (%)": score
                })

            chart_df = pd.DataFrame(
                chart_data
            )

            st.bar_chart(
                chart_df.set_index("Disease Class"),
                horizontal=True
            )

            st.divider()

            # GRAD-CAM

            st.markdown(
                '<div class="section-title">Grad-CAM Visualization</div>',
                unsafe_allow_html=True
            )

            st.write(
                "The heatmap highlights image regions that contributed to the model's prediction."
            )

            try:

                last_conv_layer_name = "conv5_block3_3_conv"

                heatmap = make_gradcam_heatmap(
                    result["img_array"],
                    model,
                    last_conv_layer_name,
                    pred_index=int(
                        np.argmax(predictions[0])
                    )
                )

                original_img = np.array(
                    result["image"].resize(IMG_SIZE)
                ).astype("uint8")

                heatmap_resized = cv2.resize(
                    heatmap,
                    IMG_SIZE
                )

                heatmap_uint8 = np.uint8(
                    255 * heatmap_resized
                )

                heatmap_colored = cv2.applyColorMap(
                    heatmap_uint8,
                    cv2.COLORMAP_JET
                )

                heatmap_colored = cv2.cvtColor(
                    heatmap_colored,
                    cv2.COLOR_BGR2RGB
                )

                superimposed_img = np.clip(
                    0.4 * heatmap_colored +
                    0.6 * original_img,
                    0,
                    255
                ).astype("uint8")

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.image(
                        original_img,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:

                    st.image(
                        heatmap_colored,
                        caption="Grad-CAM Heatmap",
                        use_container_width=True
                    )

                with col3:

                    st.image(
                        superimposed_img,
                        caption="Grad-CAM Overlay",
                        use_container_width=True
                    )

            except Exception as error:

                st.warning(
                    f"Grad-CAM visualization unavailable: {error}"
                )

            st.divider()

            # DISEASE INFORMATION

            st.markdown(
                '<div class="section-title">Disease Information & Recommendations</div>',
                unsafe_allow_html=True
            )

            info = disease_info.get(
                predicted_class,
                {
                    "description": "No additional information available.",
                    "recommendation": "Consult an agricultural expert."
                }
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### 📋 Description")

                st.info(
                    info["description"]
                )

            with col2:

                st.markdown("### 🌱 Recommendation")

                st.success(
                    info["recommendation"]
                )

# ==========================================
# 11. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">📘 About The Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Automated Plant Disease Detection Using Deep Learning and Cloud Deployment</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown(
        "### Project Overview"
    )

    st.write("""
    This project uses deep learning and transfer learning to classify
    plant leaf images into 15 disease and healthy categories.

    The application uses a fine-tuned ResNet50 model to analyse
    uploaded leaf images and display predictions, confidence scores,
    and Grad-CAM visualizations.
    """)

    st.divider()

    st.markdown(
        "### Dataset Information"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Images",
        "20,638"
    )

    col2.metric(
        "Total Classes",
        "15"
    )

    col3.metric(
        "Test Accuracy",
        "97.67%"
    )

    st.info(
        "This project uses a 15-class subset of the PlantVillage dataset, containing 20,638 images. It does not represent the complete PlantVillage dataset."
    )

    st.divider()

    st.markdown(
        "### Technology Stack"
    )

    technologies = {
        "Programming Language": "Python",
        "Deep Learning": "TensorFlow and Keras",
        "Model Architecture": "ResNet50",
        "Image Processing": "OpenCV and Pillow",
        "Data Analysis": "NumPy and Pandas",
        "Visualization": "Matplotlib and Streamlit",
        "Explainable AI": "Grad-CAM",
        "Application": "Streamlit"
    }

    tech_df = pd.DataFrame(
        list(technologies.items()),
        columns=["Technology", "Tools Used"]
    )

    st.dataframe(
        tech_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown(
        "### Project Workflow"
    )

    workflow = [
        "Dataset Collection",
        "Image Preprocessing",
        "Exploratory Data Analysis",
        "Baseline CNN Model",
        "ResNet50 Transfer Learning",
        "Model Fine-Tuning",
        "Model Evaluation",
        "Grad-CAM Explainability",
        "Streamlit Application"
    ]

    for i, step in enumerate(workflow, start=1):

        st.write(
            f"**{i}.** {step}"
        )

    st.divider()

    st.markdown(
        "### Final Model Performance"
    )

    st.metric(
        "Fine-Tuned ResNet50 Test Accuracy",
        "97.67%"
    )

    st.write(
        "The model was evaluated on a held-out test set of 3,096 images."
    )

    st.caption(
        "Performance on controlled dataset images does not guarantee the same accuracy on real-world field images."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        🌿 PlantCare AI | Automated Plant Disease Detection
        <br>
        Deep Learning • ResNet50 • Grad-CAM • Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
