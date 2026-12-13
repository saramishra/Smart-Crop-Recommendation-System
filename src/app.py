"""
Smart Crop & Fertilizer Recommendation API
Flask REST API for serving crop and fertilizer predictions
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import logging
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(
    filename='api.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Load model artifacts
try:
    model = joblib.load('../models/crop_classifier.pkl')
    label_encoder = joblib.load('../models/label_encoder.pkl')
    logging.info("Models loaded successfully")
except FileNotFoundError:
    logging.warning("Model files not found. Please run the training notebook first.")
    model = None
    label_encoder = None

# Fertilizer recommendation data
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

# Fertilizer recommendations
FERTILIZER_RECOMMENDATIONS = {
    'NHigh': """
    <b>Nitrogen level is HIGH</b><br/>
    Suggestions to reduce nitrogen:
    <ul>
        <li>Add sawdust or wood chips to absorb excess nitrogen</li>
        <li>Plant nitrogen-heavy feeders (tomatoes, corn, cabbage)</li>
        <li>Water deeply to leach nitrogen</li>
        <li>Avoid adding more nitrogen-rich fertilizers</li>
    </ul>
    """,
    'NLow': """
    <b>Nitrogen level is LOW</b><br/>
    Suggestions to increase nitrogen:
    <ul>
        <li>Add composted manure</li>
        <li>Use nitrogen-rich fertilizers (urea, ammonium nitrate)</li>
        <li>Plant nitrogen-fixing crops (beans, peas, clover)</li>
        <li>Add coffee grounds or blood meal</li>
    </ul>
    """,
    'PHigh': """
    <b>Phosphorus level is HIGH</b><br/>
    Suggestions to manage phosphorus:
    <ul>
        <li>Avoid adding manure (high in phosphorus)</li>
        <li>Use phosphorus-free fertilizers</li>
        <li>Plant phosphorus-heavy feeders</li>
        <li>Allow natural depletion over time</li>
    </ul>
    """,
    'PLow': """
    <b>Phosphorus level is LOW</b><br/>
    Suggestions to increase phosphorus:
    <ul>
        <li>Add bone meal (fast-acting)</li>
        <li>Use rock phosphite (slow-release)</li>
        <li>Apply phosphorus-rich fertilizers</li>
        <li>Add organic compost</li>
    </ul>
    """,
    'KHigh': """
    <b>Potassium level is HIGH</b><br/>
    Suggestions to manage potassium:
    <ul>
        <li>Water soil deeply to leach potassium</li>
        <li>Remove rocks (source of potassium minerals)</li>
        <li>Stop using potassium-rich fertilizers</li>
        <li>Add calcium to balance nutrients</li>
    </ul>
    """,
    'KLow': """
    <b>Potassium level is LOW</b><br/>
    Suggestions to increase potassium:
    <ul>
        <li>Add muriate of potash or sulfate of potash</li>
        <li>Use kelp meal or seaweed</li>
        <li>Add wood ash (use sparingly)</li>
        <li>Apply potassium-rich fertilizers</li>
    </ul>
    """
}


@app.route('/')
def home():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'message': 'Smart Crop Recommendation API',
        'version': '2.0',
        'endpoints': {
            '/predict/crop': 'POST - Get crop recommendation',
            '/predict/fertilizer': 'POST - Get fertilizer recommendation',
            '/crops': 'GET - List all supported crops'
        }
    })


@app.route('/crops', methods=['GET'])
def list_crops():
    """List all supported crops"""
    if label_encoder is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'crops': list(label_encoder.classes_),
        'count': len(label_encoder.classes_)
    })


@app.route('/predict/crop', methods=['POST'])
def predict_crop():
    """
    Predict the best crop based on soil and environmental parameters
    
    Expected JSON input:
    {
        "N": float,        # Nitrogen content (kg/ha)
        "P": float,        # Phosphorus content (kg/ha)
        "K": float,        # Potassium content (kg/ha)
        "temperature": float,  # Temperature in Celsius
        "humidity": float,     # Relative humidity (%)
        "ph": float,           # Soil pH
        "rainfall": float      # Rainfall in mm
    }
    """
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500
    
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Prepare input
        features = np.array([[
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        ]])
        
        # Make prediction
        if label_encoder is None:
            return jsonify({'success': False, 'error': 'Label encoder not loaded'}), 500
        
        prediction = model.predict(features)
        crop_name = label_encoder.inverse_transform(prediction)[0]
        
        # Get prediction probabilities if available
        probabilities = {}
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(features)[0]
            top_indices = np.argsort(proba)[-5:][::-1]  # Top 5
            for idx in top_indices:
                crop = label_encoder.inverse_transform([idx])[0]
                probabilities[crop] = round(float(proba[idx]) * 100, 2)
        
        # Get soil moisture recommendation
        soil_moisture = FERTILIZER_DATA.get(crop_name.lower(), {}).get('soil_moisture', 'N/A')
        
        response = {
            'success': True,
            'recommended_crop': crop_name.title(),
            'soil_moisture_required': soil_moisture,
            'confidence': probabilities.get(crop_name, 'N/A'),
            'top_5_recommendations': probabilities,
            'input_parameters': data
        }
        
        logging.info(f"Prediction made: {crop_name} for input {data}")
        return jsonify(response)
    
    except Exception as e:
        logging.error(f"Prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/predict/fertilizer', methods=['POST'])
def predict_fertilizer():
    """
    Get fertilizer recommendation based on soil nutrients and target crop
    
    Expected JSON input:
    {
        "N": float,    # Current Nitrogen in soil
        "P": float,    # Current Phosphorus in soil
        "K": float,    # Current Potassium in soil
        "crop": string # Target crop name
    }
    """
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['N', 'P', 'K', 'crop']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        crop = data['crop'].lower()
        current_n = float(data['N'])
        current_p = float(data['P'])
        current_k = float(data['K'])
        
        # Get required nutrients for the crop
        crop_requirements = FERTILIZER_DATA.get(crop)
        if not crop_requirements:
            return jsonify({
                'error': f'Crop "{crop}" not found in database',
                'available_crops': list(FERTILIZER_DATA.keys())
            }), 400
        
        required_n = crop_requirements['N']
        required_p = crop_requirements['P']
        required_k = crop_requirements['K']
        
        # Calculate deficits
        n_diff = required_n - current_n
        p_diff = required_p - current_p
        k_diff = required_k - current_k
        
        # Determine the most critical nutrient
        diffs = {'N': abs(n_diff), 'P': abs(p_diff), 'K': abs(k_diff)}
        critical_nutrient = max(diffs, key=diffs.get)
        
        # Get recommendation
        if critical_nutrient == 'N':
            key = 'NLow' if n_diff > 0 else 'NHigh'
        elif critical_nutrient == 'P':
            key = 'PLow' if p_diff > 0 else 'PHigh'
        else:
            key = 'KLow' if k_diff > 0 else 'KHigh'
        
        recommendation = FERTILIZER_RECOMMENDATIONS[key]
        
        response = {
            'success': True,
            'crop': crop.title(),
            'current_nutrients': {'N': current_n, 'P': current_p, 'K': current_k},
            'required_nutrients': {'N': required_n, 'P': required_p, 'K': required_k},
            'deficits': {'N': round(n_diff, 2), 'P': round(p_diff, 2), 'K': round(k_diff, 2)},
            'critical_nutrient': critical_nutrient,
            'recommendation': recommendation
        }
        
        logging.info(f"Fertilizer recommendation made for {crop}")
        return jsonify(response)
    
    except Exception as e:
        logging.error(f"Fertilizer prediction error: {str(e)}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("Smart Crop Recommendation API")
    print("=" * 50)
    print("Endpoints:")
    print("  - GET  /              : Health check")
    print("  - GET  /crops         : List all crops")
    print("  - POST /predict/crop  : Get crop recommendation")
    print("  - POST /predict/fertilizer : Get fertilizer recommendation")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=True)
