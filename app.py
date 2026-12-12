
import hashlib
import json
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.prediction import load_trained_model, predict_image, CLASS_NAMES
from src.gradcam import generate_gradcam
from src.disease_info import get_disease_info


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AgroVision | Tomato Health AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "mobilenet"
    / "mobilenetv2_best.keras"
)


# ==========================================
# 2. SESSION STATE
# ==========================================

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

if "image_signature" not in st.session_state:
    st.session_state.image_signature = None
if "gradcam_overlay" not in st.session_state:
    st.session_state.gradcam_overlay = None


# ==========================================
# 3. MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():
    return load_trained_model(MODEL_PATH)


# ==========================================
# 4. CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #071b13;
    background-image: url("/app/static/agrovision_background.png");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    color: #f5f3e9;
}
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: transparent;
}
.block-container {
    max-width: 1250px;
    padding: 1.8rem 2rem 3rem 2rem;
}
.top-brand {
    color: #70d6a0 !important;
    font-size: 31px;
    font-weight: 800;
}
.top-tag {
    color: #b1cdbb !important;
    font-size: 11px;
    letter-spacing: 2px;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}


/* Prediction result panels */
.healthy-card,
.diseased-card {
    padding: 25px;
    border-radius: 16px;
    margin: 15px 0;
    backdrop-filter: blur(12px);
}

.healthy-card {
    background: rgba(8, 48, 30, 0.94);
    border: 1px solid #55bd83;
    box-shadow: 0 5px 22px rgba(0, 0, 0, 0.25);
}

.diseased-card {
    background: rgba(61, 39, 24, 0.96);
    border: 1px solid #d69a55;
    box-shadow: 0 5px 22px rgba(0, 0, 0, 0.25);
}

.status-label {
    color: #c4dfce;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.result-name {
    color: #ffffff;
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
    letter-spacing: 1px;
}

.result-description {
    color: #e3eee6;
    font-size: 15px;
    line-height: 1.6;
}

/* Model confidence panel */
[data-testid="stMetric"] {
    background: rgba(9, 39, 27, 0.94);
    border: 1px solid rgba(112, 214, 160, 0.45);
    border-radius: 14px;
    padding: 17px 20px;
}

[data-testid="stMetricLabel"] {
    color: #c6dfcf !important;
}

[data-testid="stMetricValue"] {
    color: #83e0a9 !important;
    font-weight: 800;
}

</style>
""", unsafe_allow_html=True)




# ==========================================
# 5. HEADER
# ==========================================

header_left, header_right = st.columns([2, 1])

with header_left:
    st.markdown(
        '<p class="top-brand">🌿 AgroVision</p>',
        unsafe_allow_html=True,
    )

with header_right:
    st.markdown(
        '<p class="top-tag">TOMATO HEALTH INTELLIGENCE</p>',
        unsafe_allow_html=True,
    )

st.divider()


# ==========================================
# 6. HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">
    <h1>Discover Your Leaf's <span>Health</span></h1>
    <p>
        Upload a tomato leaf image and let artificial intelligence
        analyze its condition and identify possible diseases.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. MAIN APPLICATION PANEL
# ==========================================

with st.container(border=True):

    st.markdown("""
    <div class="model-status">
        ● &nbsp; AI MODEL:
        <span>MobileNetV2 Connected</span>
        &nbsp; | &nbsp; 10 Tomato Categories
    </div>
    """, unsafe_allow_html=True)

    left_column, right_column = st.columns(
        [1, 1],
        gap="large",
    )

    # LEFT: IMAGE UPLOAD

    with left_column:

        st.markdown(
            '<p class="section-heading">Upload Leaf Image</p>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<p class="section-description">'
            'Choose a clear image of a tomato leaf to begin analysis.'
            '</p>',
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Choose or drag a tomato leaf image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG and PNG.",
        )

        image = None

        if uploaded_file is None:
            if st.session_state.image_signature is not None:
                st.session_state.image_signature = None
                st.session_state.analysis_result = None
                st.session_state.gradcam_overlay = None


        if uploaded_file is not None:

            try:
                image = Image.open(uploaded_file).convert("RGB")

                signature = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                if st.session_state.image_signature != signature:
                    st.session_state.image_signature = signature
                    st.session_state.analysis_result = None
                    st.session_state.gradcam_overlay = None

                st.image(
                    image,
                    caption="Selected tomato leaf",
                    width="stretch",
                )

                if st.button(
                    "🌿 Analyze Tomato Leaf",
                    type="primary",
                ):

                    try:
                        with st.spinner("Analyzing leaf image..."):

                            model = load_model()

                            predicted_class, confidence = predict_image(
                                model,
                                image,
                            )

                            st.session_state.analysis_result = (
                                predicted_class,
                                confidence,
                            )
                            try:
                                class_index = CLASS_NAMES.index(predicted_class)
                                st.session_state.gradcam_overlay, _ = generate_gradcam(
                                    model, image, class_index
                                )
                            except Exception as gradcam_error:
                                st.session_state.gradcam_overlay = None
                                st.warning(
                                    f"Visual explanation unavailable: {gradcam_error}"
                                )

                    except Exception as error:
                        st.error(
                            f"Analysis failed: {error}"
                        )

            except (UnidentifiedImageError, OSError):
                st.error(
                    "The uploaded file could not be opened as an image."
                )

        else:

            st.markdown("""
            <div style="
                background:rgba(7,31,20,0.55);
                border:1px dashed #39815b;
                border-radius:13px;
                padding:48px 15px;
                text-align:center;
                margin-top:8px;
            ">
                <div style="font-size:46px;">🍃</div>
                <div style="
                    color:#e8eee7;
                    font-size:17px;
                    font-weight:600;
                    margin-top:12px;
                ">
                    Your leaf image goes here
                </div>
                <div style="
                    color:#a2bba9;
                    font-size:13px;
                    margin-top:8px;
                ">
                    JPG or PNG · Tomato leaves only
                </div>
            </div>
            """, unsafe_allow_html=True)


    # RIGHT: DETECTION RESULTS

    with right_column:

        st.markdown(
            '<p class="section-heading">Detection Results</p>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<p class="section-description">'
            'Your AI-powered analysis will appear here.'
            '</p>',
            unsafe_allow_html=True,
        )

        result = st.session_state.analysis_result

        if result is None:

            st.markdown("""
            <div class="result-placeholder">
                <div class="placeholder-icon">🔬</div>
                <div class="placeholder-title">
                    Waiting for analysis
                </div>
                <div class="placeholder-text">
                    Upload a tomato leaf image and click Analyze.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            predicted_class, confidence = result

            readable_name = (
                predicted_class
                .replace("Tomato___", "")
                .replace("_", " ")
            )

            if predicted_class == "Tomato___healthy":

                st.markdown("""
                <div class="healthy-card">
                    <div class="status-label">
                        ✓ HEALTH STATUS
                    </div>
                    <div class="result-name">
                        HEALTHY
                    </div>
                    <div class="result-description">
                        The model classified this tomato leaf as healthy.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div class="diseased-card">
                    <div class="status-label">
                        ⚠ HEALTH STATUS
                    </div>
                    <div class="result-name">
                        DISEASED
                    </div>
                    <div class="result-description">
                        Predicted category: {readable_name}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.metric(
                "Model score",
                f"{confidence * 100:.2f}%",
            )

            st.caption(
                "The model score is not a calibrated probability "
                "and does not guarantee a correct prediction."
            )

            if image is not None and st.session_state.gradcam_overlay is not None:
                with st.expander("🔍 AI Visual Explanation (Grad-CAM)"):
                    original_column, explanation_column = st.columns(2)
                    with original_column:
                        st.image(image, caption="Original leaf image", width="stretch")
                    with explanation_column:
                        st.image(
                            st.session_state.gradcam_overlay,
                            caption="Grad-CAM heatmap overlay",
                            width="stretch"
                        )
                    st.caption(
                        "Brighter yellow regions indicate stronger activation "
                        "associated with the predicted class. This is a "
                        "qualitative model explanation, not proof of disease."
                    )

            info = get_disease_info(predicted_class)

            if info:
                st.divider()
                st.subheader("Plant Health Information")
                st.markdown(f"**{info['name']}** — {info['type']}")

                st.markdown("**Symptoms**")
                for item in info["symptoms"]:
                    st.write(f"- {item}")

                st.markdown("**Cause**")
                st.write(info["cause"])

                st.markdown("**Treatment and Management**")
                for item in info["treatment"]:
                    st.write(f"- {item}")

                st.markdown("**Prevention**")
                for item in info["prevention"]:
                    st.write(f"- {item}")

                st.markdown("**Reference source**")
                st.markdown(info["source"])

                st.caption(
                    "This is general educational guidance. "
                    "For field diagnosis and locally approved treatments, "
                    "consult an agricultural specialist."
                )


# ==========================================

# ==========================================
# AGROVISION_EVALUATION_DASHBOARD
# ==========================================

st.divider()

st.header("📊 Model Evaluation Dashboard")

st.caption(
    "Performance comparison of Baseline CNN and MobileNetV2 "
    "on the same independent test dataset."
)

results_dir = Path(__file__).parent / "results"

with open(results_dir / "baseline_metrics.json", "r") as file:
    baseline_metrics = json.load(file)

with open(results_dir / "mobilenet_metrics.json", "r") as file:
    mobilenet_metrics = json.load(file)

baseline_column, mobile_column = st.columns(2)

for column, metrics, model_name in [
    (baseline_column, baseline_metrics, "Baseline CNN"),
    (mobile_column, mobilenet_metrics, "MobileNetV2"),
]:
    with column:
        st.subheader(model_name)
        st.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        st.metric(
            "Macro Precision",
            f"{metrics['macro_precision'] * 100:.2f}%"
        )
        st.metric(
            "Macro Recall",
            f"{metrics['macro_recall'] * 100:.2f}%"
        )
        st.metric(
            "Macro F1-score",
            f"{metrics['macro_f1_score'] * 100:.2f}%"
        )

st.subheader("Confusion Matrix Comparison")

baseline_image, mobile_image = st.columns(2)

with baseline_image:
    st.markdown("**Baseline CNN**")
    st.image(
        str(results_dir / "figures" / "baseline_test_confusion_matrix.png"),
        width="stretch"
    )

with mobile_image:
    st.markdown("**MobileNetV2**")
    st.image(
        str(results_dir / "figures" / "mobilenetv2_test_confusion_matrix.png"),
        width="stretch"
    )

improvement = (
    mobilenet_metrics["accuracy"] - baseline_metrics["accuracy"]
) * 100

st.success(
    f"MobileNetV2 achieved a {improvement:.2f} percentage-point "
    "improvement in accuracy compared with the Baseline CNN."
)

st.caption(
    f"Evaluation dataset: {baseline_metrics['test_images']:,} images "
    "per model. Results are based on the recorded test evaluation."
)


# 8. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; padding:20px 0 5px 0;">
    <p class="footer">
        AGROVISION · AI-BASED TOMATO LEAF HEALTH ANALYSIS
    </p>
    <p class="footer">
        Educational research prototype. Predictions may be incorrect
        and should not replace professional agricultural diagnosis.
    </p>
</div>
""", unsafe_allow_html=True)
