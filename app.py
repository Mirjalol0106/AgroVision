
import hashlib
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.prediction import load_trained_model, predict_image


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
    background:
        radial-gradient(ellipse at 10% 10%,
            rgba(48,143,91,0.22), transparent 38%),
        radial-gradient(ellipse at 90% 30%,
            rgba(30,112,77,0.20), transparent 38%),
        radial-gradient(ellipse at 50% 100%,
            rgba(62,135,82,0.14), transparent 42%),
        linear-gradient(135deg,
            #081a12 0%, #102b1e 48%, #091e15 100%);
    background-attachment: fixed;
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

#MainMenu,
footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.top-brand {
    color: #70d6a0 !important;
    font-size: 31px;
    font-weight: 800;
    letter-spacing: -1.2px;
    margin: 0;
}

.top-tag {
    color: #b1cdbb !important;
    font-size: 11px;
    letter-spacing: 2px;
    text-align: right;
    margin-top: 12px;
}

.hero {
    text-align: center;
    padding: 48px 0 40px 0;
}

.hero h1 {
    color: #f5f1e5 !important;
    font-family: Georgia, serif;
    font-size: clamp(36px, 5vw, 58px);
    font-weight: 400;
    margin-bottom: 14px;
    letter-spacing: -1.5px;
}

.hero h1 span {
    color: #70d6a0;
}

.hero p {
    color: #b3cbbb !important;
    font-size: 16px;
    line-height: 1.7;
    max-width: 650px;
    margin: auto;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(
        145deg,
        rgba(25,59,41,0.97),
        rgba(13,40,27,0.98)
    );
    border: 1px solid rgba(94,173,121,0.30) !important;
    border-radius: 22px;
    padding: 22px;
    box-shadow: 0 18px 55px rgba(0,0,0,0.24);
}

.section-heading {
    color: #f5f1e5 !important;
    font-family: Georgia, serif;
    font-size: 23px;
    margin: 8px 0 18px 0;
}

.section-description {
    color: #b1cbbb !important;
    font-size: 14px;
    margin-bottom: 18px;
}

.model-status {
    background: rgba(5,27,17,0.55);
    border: 1px solid rgba(90,164,112,0.27);
    border-radius: 11px;
    padding: 14px 17px;
    color: #b6d2bf;
    font-size: 13px;
    margin-bottom: 25px;
}

.model-status span {
    color: #70d6a0;
    font-weight: 700;
}

[data-testid="stFileUploader"] {
    background: rgba(7,31,20,0.65);
    border: 1px dashed #4b9b6c;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(13,43,28,0.75);
    border: none;
}

[data-testid="stFileUploader"] * {
    color: #e4eee5 !important;
}

div.stButton > button {
    background: linear-gradient(110deg,#318d65,#43a977);
    color: white !important;
    border: 1px solid #62bd8b;
    border-radius: 10px;
    height: 49px;
    font-size: 15px;
    font-weight: 700;
    width: 100%;
    box-shadow: 0 5px 18px rgba(37,140,88,0.20);
}

div.stButton > button:hover {
    background: linear-gradient(110deg,#267650,#359967);
    border-color: #82d6a5;
    color: white !important;
}

[data-testid="stImage"] img {
    border-radius: 13px;
    object-fit: contain;
}

.result-placeholder {
    min-height: 330px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    color: #b1cbbb;
}

.placeholder-icon {
    font-size: 50px;
    margin-bottom: 15px;
}

.placeholder-title {
    color: #e8eee7;
    font-size: 19px;
    font-weight: 600;
    margin-bottom: 7px;
}

.placeholder-text {
    color: #a2bba9;
    font-size: 13px;
}

.healthy-card {
    background: linear-gradient(135deg,#16452e,#123b29);
    border: 1px solid #4ba978;
    border-radius: 14px;
    padding: 22px;
    margin-top: 12px;
}

.diseased-card {
    background: linear-gradient(135deg,#493126,#34251f);
    border: 1px solid #bd8054;
    border-radius: 14px;
    padding: 22px;
    margin-top: 12px;
}

.status-label {
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
    margin-bottom: 10px;
}

.healthy-card .status-label,
.healthy-card .result-name {
    color: #80e1a8;
}

.diseased-card .status-label {
    color: #f0ae80;
}

.result-name {
    color: #f5f1e5;
    font-size: 25px;
    font-family: Georgia, serif;
    margin-bottom: 8px;
}

.result-description {
    color: #d0dfd2;
    font-size: 13px;
}

[data-testid="stMetric"] {
    background: rgba(6,29,18,0.65);
    border: 1px solid rgba(90,164,112,0.28);
    border-radius: 12px;
    padding: 15px;
    margin-top: 17px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #f5f1e5 !important;
}

.footer {
    color: #91ac99 !important;
    text-align: center;
    font-size: 12px;
    padding-top: 12px;
}

@media (max-width: 700px) {
    .block-container {
        padding: 1rem 1rem 2rem 1rem;
    }

    .hero {
        padding: 25px 0;
    }

    .top-brand {
        font-size: 25px;
    }

    .top-tag {
        font-size: 9px;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        padding: 13px;
    }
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

        if uploaded_file is not None:

            try:
                image = Image.open(uploaded_file).convert("RGB")

                signature = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                if st.session_state.image_signature != signature:
                    st.session_state.image_signature = signature
                    st.session_state.analysis_result = None

                st.image(
                    image,
                    caption="Selected tomato leaf",
                    use_container_width=True,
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


# ==========================================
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
