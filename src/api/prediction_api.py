"""
Flask API for quartile prediction
"""
from flask import Flask, request, jsonify
import pandas as pd
import json
import os
from typing import Dict
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.train_classifier import QuartileClassifier
from src.features.feature_extractor import FeatureExtractor
from config import MODELS_DIR

app = Flask(__name__)

# Load model and feature extractor
classifier = None
feature_extractor = None

def load_model():
    """Load trained model"""
    global classifier, feature_extractor
    
    if classifier is None:
        classifier = QuartileClassifier()
        classifier.load_model(MODELS_DIR)
        print("Model loaded successfully")
    
    if feature_extractor is None:
        feature_extractor = FeatureExtractor()
        print("Feature extractor initialized")

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': classifier is not None})

@app.route('/predict', methods=['POST'])
def predict():
    """Predict quartile for a research paper"""
    try:
        load_model()
        
        # Get paper data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Extract features
        features = feature_extractor.extract_all_features(data)
        
        # Convert to DataFrame
        feature_df = pd.DataFrame([features])
        
        # Remove quartile if present (it's the target, not a feature)
        if 'quartile' in feature_df.columns:
            feature_df = feature_df.drop('quartile', axis=1)
        
        # Make prediction
        prediction = classifier.predict(feature_df)[0]
        probabilities = classifier.predict_proba(feature_df)[0]
        
        # Get class names
        class_names = classifier.label_encoder.classes_
        proba_dict = {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
        
        return jsonify({
            'predicted_quartile': prediction,
            'probabilities': proba_dict,
            'confidence': float(max(probabilities))
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict quartile for multiple research papers"""
    try:
        load_model()
        
        # Get papers data from request
        data = request.get_json()
        
        if not data or 'papers' not in data:
            return jsonify({'error': 'No papers array provided'}), 400
        
        papers = data['papers']
        results = []
        
        for paper in papers:
            try:
                # Extract features
                features = feature_extractor.extract_all_features(paper)
                
                # Convert to DataFrame
                feature_df = pd.DataFrame([features])
                
                # Remove quartile if present
                if 'quartile' in feature_df.columns:
                    feature_df = feature_df.drop('quartile', axis=1)
                
                # Make prediction
                prediction = classifier.predict(feature_df)[0]
                probabilities = classifier.predict_proba(feature_df)[0]
                
                # Get class names
                class_names = classifier.label_encoder.classes_
                proba_dict = {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
                
                results.append({
                    'title': paper.get('title', 'Unknown'),
                    'predicted_quartile': prediction,
                    'probabilities': proba_dict,
                    'confidence': float(max(probabilities))
                })
            except Exception as e:
                results.append({
                    'title': paper.get('title', 'Unknown'),
                    'error': str(e)
                })
        
        return jsonify({'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload_paper', methods=['POST'])
def upload_paper():
    """Upload a paper file (PDF, text, or JSON) and predict quartile"""
    try:
        load_model()
        
        # Check if file is uploaded
        if 'file' not in request.files:
            # Try JSON data
            data = request.get_json()
            if data:
                return predict()
            return jsonify({'error': 'No file or data provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # For now, assume JSON format
        # In production, you'd parse PDF/text files here
        if file.filename.endswith('.json'):
            paper_data = json.load(file)
            return predict()
        else:
            return jsonify({
                'error': 'File format not supported. Please provide JSON format or use /predict endpoint with JSON data.'
            }), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    from config import API_HOST, API_PORT
    
    print("Starting Quartile Prediction API...")
    print(f"Server will run on http://{API_HOST}:{API_PORT}")
    print("\nAvailable endpoints:")
    print("  GET  /health - Health check")
    print("  POST /predict - Predict quartile for a single paper")
    print("  POST /predict_batch - Predict quartile for multiple papers")
    print("  POST /upload_paper - Upload paper file and predict")
    
    app.run(host=API_HOST, port=API_PORT, debug=True)

