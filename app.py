import streamlit as st
import pandas as pd
import joblib
import base64
# ----------------------------------
# Page Configuration
# ----------------------------------
st.set_page_config(
    page_title="Dry Bean Classification",
    layout="wide"
)
def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

img_base64 = get_base64_image("bean_logo.jpg")

st.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:15px;">
        <img src="data:image/jpeg;base64,{img_base64}"
             style="width:80px; height:80px;
                    border-radius:50%;
                    object-fit:cover;
                    box-shadow:0 4px 10px rgba(0,0,0,0.15);">
        <h1 style="margin:0;">🌱 Dry Bean Classification System</h1>
    </div>
    """,
    unsafe_allow_html=True
)

# ----------------------------------
# Load Saved Artifacts
# ----------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_bean_classificat_model.pkl")
    scaler = joblib.load("bean_classification_scaler.pkl")
    label_encoder = joblib.load("bean_classification_label_encoder.pkl")
    return model, scaler, label_encoder

model, scaler, label_encoder = load_artifacts()

# ==================================
# SIDEBAR
# ==================================
st.sidebar.header("🔧 User Options")

user_name = st.sidebar.text_input("Enter your name")
confidence_level = st.sidebar.selectbox(
    "Prediction confidence display",
    ["Low", "Medium", "High"]
)

# ==================================
# MAIN INPUT UI
# ==================================
st.subheader("🧾 Enter Feature Values")

col1, col2, col3 = st.columns(3)

with col1:
    area = st.number_input("Area", value=15000.0)
    perimeter = st.number_input("Perimeter", value=500.0)

with col2:
    major_axis = st.number_input("MajorAxisLength", value=200.0)
    minor_axis = st.number_input("MinorAxisLength", value=120.0)

with col3:
    eccentricity = st.slider("Eccentricity", 0.0, 1.0, 0.7)
    solidity = st.slider("Solidity", 0.0, 1.0, 0.95)

# ----------------------------------
# Additional Features
# ----------------------------------
with st.expander("➕ Additional Shape Features"):
    extent = st.number_input("Extent", value=0.75)
    roundness = st.number_input("Roundness", value=0.8)
    compactness = st.number_input("Compactness", value=0.85)
    shape1 = st.number_input("ShapeFactor1", value=0.01)
    shape2 = st.number_input("ShapeFactor2", value=0.002)
    shape3 = st.number_input("ShapeFactor3", value=0.0005)
    shape4 = st.number_input("ShapeFactor4", value=0.0001)

# ----------------------------------
# Build Input DataFrame
# ----------------------------------
input_data = pd.DataFrame([{
    "Area": area,
    "Perimeter": perimeter,
    "MajorAxisLength": major_axis,
    "MinorAxisLength": minor_axis,
    "AspectRation": major_axis / minor_axis,
    "Eccentricity": eccentricity,
    "ConvexArea": area * 1.02,
    "EquivDiameter": (4 * area / 3.14) ** 0.5,
    "Extent": extent,
    "Solidity": solidity,
    "roundness": roundness,
    "Compactness": compactness,
    "ShapeFactor1": shape1,
    "ShapeFactor2": shape2,
    "ShapeFactor3": shape3,
    "ShapeFactor4": shape4
}])

# ----------------------------------
# Prediction
# ----------------------------------
st.markdown("---")

if st.button("🔍 Predict Bean Class"):
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    predicted_class = label_encoder.inverse_transform(prediction)

    if user_name:
        st.success(f"👋 {user_name}, Predicted Bean Class: **{predicted_class[0]}**")
    else:
        st.success(f"✅ Predicted Bean Class: **{predicted_class[0]}**")

    proba = model.predict_proba(input_scaled)
    max_confidence = proba.max() * 100
    if confidence_level == "Medium":
        st.success(f"({max_confidence:.2f}% confidence)")

    elif confidence_level == "High":

        st.write("### Class Probabilities")
        proba_df = pd.DataFrame(
            proba,
            columns=label_encoder.classes_
        )
        st.dataframe(proba_df)

# ----------------------------------
# Footer
# ----------------------------------
st.markdown("---")
st.info(
    "Inference-only Streamlit app | "
    "Pre-trained model & scaler loaded | "
    "No dataset dependency"
)
