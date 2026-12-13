"""
Smart Crop & Fertilizer Recommendation System
Interactive Streamlit Web Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="🌾 Smart Crop Recommendation",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #558B2F;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #E8F5E9;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .recommendation-box {
        background-color: #C8E6C9;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2E7D32;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load trained models"""
    try:
        model_path = Path(__file__).parent.parent / 'models'
        model = joblib.load(model_path / 'crop_classifier.pkl')
        label_encoder = joblib.load(model_path / 'label_encoder.pkl')
        return model, label_encoder
    except FileNotFoundError:
        return None, None


@st.cache_data
def load_data():
    """Load dataset for visualization"""
    data_path = Path(__file__).parent.parent / 'data' / 'crop_data.csv'
    return pd.read_csv(data_path)


# Fertilizer data
FERTILIZER_DATA = {
    'rice': {'N': 80, 'P': 40, 'K': 40, 'soil_moisture': 30},
    'maize': {'N': 80, 'P': 40, 'K': 20, 'soil_moisture': 50},
    'chickpea': {'N': 40, 'P': 60, 'K': 80, 'soil_moisture': 60},
    'kidneybeans': {'N': 20, 'P': 60, 'K': 20, 'soil_moisture': 45},
    'pigeonpeas': {'N': 20, 'P': 60, 'K': 20, 'soil_moisture': 40},
    'mothbeans': {'N': 20, 'P': 40, 'K': 20, 'soil_moisture': 35},
    'mungbean': {'N': 20, 'P': 40, 'K': 20, 'soil_moisture': 40},
    'blackgram': {'N': 40, 'P': 60, 'K': 20, 'soil_moisture': 45},
    'lentil': {'N': 20, 'P': 60, 'K': 20, 'soil_moisture': 35},
    'pomegranate': {'N': 20, 'P': 10, 'K': 40, 'soil_moisture': 50},
    'banana': {'N': 100, 'P': 75, 'K': 50, 'soil_moisture': 60},
    'mango': {'N': 20, 'P': 20, 'K': 30, 'soil_moisture': 45},
    'grapes': {'N': 20, 'P': 125, 'K': 200, 'soil_moisture': 50},
    'watermelon': {'N': 100, 'P': 10, 'K': 50, 'soil_moisture': 65},
    'muskmelon': {'N': 100, 'P': 10, 'K': 50, 'soil_moisture': 60},
    'apple': {'N': 20, 'P': 125, 'K': 200, 'soil_moisture': 45},
    'orange': {'N': 20, 'P': 10, 'K': 10, 'soil_moisture': 50},
    'papaya': {'N': 50, 'P': 50, 'K': 50, 'soil_moisture': 55},
    'coconut': {'N': 20, 'P': 10, 'K': 30, 'soil_moisture': 60},
    'cotton': {'N': 120, 'P': 40, 'K': 20, 'soil_moisture': 50},
    'jute': {'N': 80, 'P': 40, 'K': 40, 'soil_moisture': 70},
    'coffee': {'N': 100, 'P': 20, 'K': 30, 'soil_moisture': 55},
}


def main():
    # Header
    st.markdown('<h1 class="main-header">🌾 Smart Crop & Fertilizer Recommendation System</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered recommendations for optimal farming decisions</p>', 
                unsafe_allow_html=True)
    
    # Load models
    model, label_encoder = load_models()
    
    # Sidebar navigation
    st.sidebar.title("🧭 Navigation")
    page = st.sidebar.radio("Select Page", 
                            ["🌱 Crop Prediction", "💧 Fertilizer Recommendation", 
                             "📊 Data Insights", "ℹ️ About"])
    
    if page == "🌱 Crop Prediction":
        crop_prediction_page(model, label_encoder)
    elif page == "💧 Fertilizer Recommendation":
        fertilizer_page()
    elif page == "📊 Data Insights":
        data_insights_page()
    else:
        about_page()


def crop_prediction_page(model, label_encoder):
    st.header("🌱 Crop Recommendation")
    st.write("Enter your soil and environmental parameters to get the best crop recommendation.")
    
    if model is None:
        st.error("⚠️ Model not loaded. Please run the training notebook first to generate the model files.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🧪 Soil Nutrients")
        nitrogen = st.slider("Nitrogen (N) - kg/ha", 0, 150, 50, help="Nitrogen content in soil")
        phosphorus = st.slider("Phosphorus (P) - kg/ha", 0, 150, 50, help="Phosphorus content in soil")
        potassium = st.slider("Potassium (K) - kg/ha", 0, 210, 50, help="Potassium content in soil")
        ph = st.slider("Soil pH", 3.5, 10.0, 6.5, 0.1, help="Soil acidity/alkalinity")
    
    with col2:
        st.subheader("🌤️ Environmental Conditions")
        temperature = st.slider("Temperature (°C)", 5.0, 50.0, 25.0, 0.5, help="Average temperature")
        humidity = st.slider("Humidity (%)", 10.0, 100.0, 70.0, 1.0, help="Relative humidity")
        rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, 100.0, 5.0, help="Annual rainfall")
    
    # Predict button
    if st.button("🔮 Get Recommendation", type="primary", use_container_width=True):
        # Prepare input
        features = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]])
        
        # Make prediction
        prediction = model.predict(features)
        crop_name = label_encoder.inverse_transform(prediction)[0]
        
        # Get probabilities
        probabilities = model.predict_proba(features)[0]
        top_5_idx = np.argsort(probabilities)[-5:][::-1]
        
        # Display result
        st.markdown("---")
        st.success(f"### 🎯 Recommended Crop: **{crop_name.upper()}**")
        
        # Display confidence
        confidence = probabilities[prediction[0]] * 100
        st.metric("Confidence", f"{confidence:.1f}%")
        
        # Top 5 recommendations
        st.subheader("📊 Top 5 Recommendations")
        
        top_crops = []
        top_probs = []
        for idx in top_5_idx:
            crop = label_encoder.inverse_transform([idx])[0]
            prob = probabilities[idx] * 100
            top_crops.append(crop.title())
            top_probs.append(prob)
        
        # Create bar chart
        fig = go.Figure(go.Bar(
            x=top_probs,
            y=top_crops,
            orientation='h',
            marker_color=['#2E7D32' if i == 0 else '#81C784' for i in range(5)]
        ))
        fig.update_layout(
            title="Prediction Confidence",
            xaxis_title="Confidence (%)",
            yaxis_title="Crop",
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Soil moisture recommendation
        if crop_name.lower() in FERTILIZER_DATA:
            soil_moisture = FERTILIZER_DATA[crop_name.lower()]['soil_moisture']
            st.info(f"💧 **Recommended Soil Moisture:** {soil_moisture}%")


def fertilizer_page():
    st.header("💧 Fertilizer Recommendation")
    st.write("Get personalized fertilizer suggestions based on your soil nutrients and target crop.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🌿 Select Target Crop")
        crop = st.selectbox("Crop", list(FERTILIZER_DATA.keys()), format_func=str.title)
        
        st.subheader("🧪 Current Soil Nutrients")
        current_n = st.number_input("Current Nitrogen (N)", 0, 200, 50)
        current_p = st.number_input("Current Phosphorus (P)", 0, 200, 50)
        current_k = st.number_input("Current Potassium (K)", 0, 250, 50)
    
    with col2:
        st.subheader("📋 Crop Requirements")
        req = FERTILIZER_DATA[crop]
        
        st.metric("Required Nitrogen", f"{req['N']} kg/ha")
        st.metric("Required Phosphorus", f"{req['P']} kg/ha")
        st.metric("Required Potassium", f"{req['K']} kg/ha")
        st.metric("Optimal Soil Moisture", f"{req['soil_moisture']}%")
    
    if st.button("📝 Get Fertilizer Advice", type="primary", use_container_width=True):
        st.markdown("---")
        
        # Calculate deficits
        n_diff = req['N'] - current_n
        p_diff = req['P'] - current_p
        k_diff = req['K'] - current_k
        
        # Create comparison chart
        fig = go.Figure()
        
        nutrients = ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)']
        current = [current_n, current_p, current_k]
        required = [req['N'], req['P'], req['K']]
        
        fig.add_trace(go.Bar(name='Current', x=nutrients, y=current, marker_color='#FF7043'))
        fig.add_trace(go.Bar(name='Required', x=nutrients, y=required, marker_color='#66BB6A'))
        
        fig.update_layout(
            title=f"Nutrient Comparison for {crop.title()}",
            barmode='group',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Recommendations
        st.subheader("💡 Recommendations")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if n_diff > 0:
                st.warning(f"⬆️ **Add Nitrogen:** +{n_diff} kg/ha")
                st.write("• Use urea or ammonium nitrate")
                st.write("• Add composted manure")
            elif n_diff < 0:
                st.error(f"⬇️ **Reduce Nitrogen:** {n_diff} kg/ha")
                st.write("• Add sawdust to absorb excess")
            else:
                st.success("✅ Nitrogen level is optimal")
        
        with col2:
            if p_diff > 0:
                st.warning(f"⬆️ **Add Phosphorus:** +{p_diff} kg/ha")
                st.write("• Use bone meal")
                st.write("• Apply rock phosphate")
            elif p_diff < 0:
                st.error(f"⬇️ **Reduce Phosphorus:** {p_diff} kg/ha")
                st.write("• Use phosphorus-free fertilizers")
            else:
                st.success("✅ Phosphorus level is optimal")
        
        with col3:
            if k_diff > 0:
                st.warning(f"⬆️ **Add Potassium:** +{k_diff} kg/ha")
                st.write("• Use potash fertilizers")
                st.write("• Add kelp meal or seaweed")
            elif k_diff < 0:
                st.error(f"⬇️ **Reduce Potassium:** {k_diff} kg/ha")
                st.write("• Water deeply to leach")
            else:
                st.success("✅ Potassium level is optimal")


def data_insights_page():
    st.header("📊 Data Insights")
    
    try:
        df = load_data()
    except FileNotFoundError:
        st.error("Dataset not found!")
        return
    
    st.subheader("📈 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(df))
    col2.metric("Features", len(df.columns) - 1)
    col3.metric("Crop Types", df['label'].nunique())
    
    # Feature distributions
    st.subheader("📉 Feature Distributions")
    feature = st.selectbox("Select Feature", ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
    
    fig = px.histogram(df, x=feature, color='label', marginal='box',
                       title=f'Distribution of {feature}')
    st.plotly_chart(fig, use_container_width=True)
    
    # Crop-wise average
    st.subheader("🌾 Crop-wise Average Requirements")
    crop_means = df.groupby('label')[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].mean()
    
    fig = px.imshow(crop_means, 
                    labels=dict(x="Feature", y="Crop", color="Value"),
                    aspect="auto",
                    color_continuous_scale='Viridis',
                    title="Average Feature Values by Crop")
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Correlation
    st.subheader("🔗 Feature Correlation")
    corr = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].corr()
    fig = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r',
                    title="Correlation Heatmap")
    fig.update_traces(texttemplate='%{z:.2f}')
    st.plotly_chart(fig, use_container_width=True)


def about_page():
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ### 🌾 Smart Crop & Fertilizer Recommendation System
    
    This project uses **Machine Learning** to help farmers make data-driven decisions about:
    
    1. **🌱 Crop Selection** - Recommends the optimal crop based on soil and environmental parameters
    2. **💧 Fertilizer Management** - Provides personalized fertilizer recommendations
    
    ---
    
    ### 🔬 Technical Details
    
    **Features Used:**
    - Nitrogen (N), Phosphorus (P), Potassium (K) - Soil nutrients
    - Temperature, Humidity - Environmental factors
    - pH - Soil acidity/alkalinity
    - Rainfall - Annual precipitation
    
    **ML Models Evaluated:**
    - Naive Bayes
    - Random Forest ⭐ (Best performer)
    - XGBoost
    - Support Vector Machine
    - K-Nearest Neighbors
    
    **Accuracy:** ~99% on test data
    
    ---
    
    ### 👨‍💻 Project Maintainer
    
    **Sara Mishra**
    
    ---
    
    ### 🛠️ Tech Stack
    
    - Python, Pandas, NumPy
    - Scikit-learn, XGBoost
    - Streamlit, Plotly
    - Flask (REST API)
    """)


if __name__ == "__main__":
    main()
