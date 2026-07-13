import streamlit as st
import pickle
import numpy as np

# Page Configuration
st.set_page_config(
    page_title="Fruit Quality Classifier",
    page_icon="🍏",
    layout="centered"
)

# Premium Emerald Green & Dark Theme CSS
st.markdown("""
    <style>
    /* Main Background and Text */
    .stApp {
        background-color: #0A0F0D;
        color: #E2E8F0;
    }
    
    /* Header Container */
    .main-header {
        text-align: center;
        padding: 30px 10px;
        margin-bottom: 20px;
    }
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        color: #10B981; /* Premium Emerald Green */
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
    }
    .main-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
    }
    
    /* Container Card Style */
    .fruit-card {
        background-color: #111827;
        padding: 32px;
        border-radius: 16px;
        border-top: 4px solid #10B981;
        box-shadow: 0 10px 25px rgba(16, 185, 129, 0.05);
        margin-bottom: 25px;
    }
    
    .card-title {
        font-size: 1.3rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 22px;
        letter-spacing: 0.5px;
        border-bottom: 1px solid #1F2937;
        padding-bottom: 10px;
    }
    
    /* Input Labels */
    label {
        color: #CBD5E1 !important;
        font-weight: 500 !important;
    }
    
    /* Predict Button Styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: #FFFFFF !important;
        font-weight: 700 !important;
        font-size: 1.15rem !important;
        padding: 14px 0px !important;
        border-radius: 10px !important;
        border: none !important;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.2);
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #34D399 0%, #10B981 100%) !important;
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #475569;
        font-size: 0.85rem;
        margin-top: 60px;
    }
    </style>
""", unsafe_allow_html=True)

# App Header
st.markdown('<div class="main-header"><div class="main-title">Fruit Quality Classifier</div><div class="main-subtitle">Analyze physicochemical attributes to detect and classify fruit types instantly.</div></div>', unsafe_allow_html=True)

# Load SVC Model
@st.cache_resource
def load_fruit_model():
    try:
        with open("Fruits_model.pkl", "rb") as f:
            return pickle.load(f)
    except Exception as e:
        return None

model = load_fruit_model()

# Form Layout Card
st.markdown('<div class="fruit-card"><div class="card-title">PHYSICOCHEMICAL METRICS</div>', unsafe_allow_html=True)

# Input Widgets matching the model features
weight = st.number_input("Weight (grams)", min_value=0.0, max_value=2000.0, value=150.0, step=1.0)

col1, col2 = st.columns(2)
with col1:
    sweetness = st.slider("Sweetness Index", min_value=-10.0, max_value=10.0, value=0.0, step=0.1)
    size = st.slider("Size (cm)", min_value=0.0, max_value=50.0, value=7.0, step=0.1)
with col2:
    acidity = st.slider("Acidity Index", min_value=-10.0, max_value=10.0, value=0.0, step=0.1)
    water_content = st.slider("Water Content Index", min_value=-10.0, max_value=10.0, value=0.0, step=0.1)

st.markdown('</div>', unsafe_allow_html=True)

# Prediction execution
if st.button("Classify Fruit Type"):
    if model is not None:
        # Features ordering: Weight_g, Sweetness, Acidity, Size_cm, Water_Content
        input_data = np.array([[weight, sweetness, acidity, size, water_content]])
        
        prediction = model.predict(input_data)[0]
        
        st.markdown("<br>", unsafe_allow_html=True)
        # Display styled output based on predicted class
        st.success(f"🎯 **Prediction Result:** The model classifies this fruit as an **{prediction}**.")
    else:
        st.error("Error: 'Fruits_model.pkl' file could not be loaded. Please ensure it is in the same directory.")

# Footer
st.markdown('<div class="footer">Building AI, one concept at a time</div>', unsafe_allow_html=True)