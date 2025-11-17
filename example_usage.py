"""
Example usage of the Quartile Classification System
"""
import json
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(__file__))

from src.models.train_classifier import QuartileClassifier
from src.features.feature_extractor import FeatureExtractor
from config import MODELS_DIR, TFIDF_VECTORIZER_PATH

def example_predict_single_paper():
    """Example: Predict quartile for a single paper"""
    print("=" * 60)
    print("Example: Predicting Quartile for a Single Paper")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(os.path.join(MODELS_DIR, 'quartile_classifier.joblib')):
        print("Error: Model not found. Please run run_pipeline.py first to train the model.")
        return
    
    # Load model
    classifier = QuartileClassifier()
    classifier.load_model(MODELS_DIR)
    
    # Initialize feature extractor with TF-IDF
    extractor = FeatureExtractor(use_tfidf=True, tfidf_path=TFIDF_VECTORIZER_PATH)
    
    # Example paper
    paper = {
        'title': 'Deep Learning Approaches for Natural Language Understanding',
        'abstract': 'This paper presents a comprehensive study of deep learning methods applied to natural language understanding tasks. We propose a novel architecture that combines transformer models with attention mechanisms to achieve state-of-the-art performance on multiple benchmarks. Our approach demonstrates significant improvements in both accuracy and computational efficiency compared to existing methods.',
        'authors': ['John Doe', 'Jane Smith', 'Bob Johnson'],
        'source': 'arxiv',
        'doi': '10.1234/example.doi'
    }
    
    print(f"\nPaper Title: {paper['title']}")
    print(f"Abstract: {paper['abstract'][:100]}...")
    
    # Extract features
    features = extractor.extract_all_features(paper)
    
    # Convert to DataFrame
    import pandas as pd
    feature_df = pd.DataFrame([features])
    
    # Remove quartile if present
    if 'quartile' in feature_df.columns:
        feature_df = feature_df.drop('quartile', axis=1)
    
    # Make prediction
    prediction = classifier.predict(feature_df)[0]
    probabilities = classifier.predict_proba(feature_df)[0]
    
    # Get class names and probabilities
    class_names = classifier.label_encoder.classes_
    proba_dict = {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
    
    print(f"\nPredicted Quartile: {prediction}")
    print(f"Confidence: {max(probabilities):.2%}")
    
    # Show actual quartile if available
    actual_quartile = paper.get('quartile')
    if actual_quartile:
        print(f"Actual Quartile: {actual_quartile}")
        if prediction == actual_quartile:
            print("✓ Prediction is CORRECT!")
        else:
            print(f"✗ Prediction is INCORRECT (off by {abs(ord(prediction[1]) - ord(actual_quartile[1]))} quartile(s))")
    
    print("\nProbabilities:")
    for quartile, prob in sorted(proba_dict.items(), key=lambda x: x[1], reverse=True):
        marker = " ← PREDICTED" if quartile == prediction else ""
        if actual_quartile and quartile == actual_quartile:
            marker += " [ACTUAL]"
        print(f"  {quartile}: {prob:.2%}{marker}")

def example_test_on_dataset():
    """Example: Test predictions on papers from the dataset (shows actual vs predicted)"""
    print("\n" + "=" * 60)
    print("Example: Testing on Dataset Papers (Actual vs Predicted)")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(os.path.join(MODELS_DIR, 'quartile_classifier.joblib')):
        print("Error: Model not found. Please run train_with_enhanced_csv.py first to train the model.")
        return
    
    # Load labeled papers from dataset
    from config import PROCESSED_DATA_DIR
    balanced_path = os.path.join(PROCESSED_DATA_DIR, "labeled_papers_balanced.json")
    
    if not os.path.exists(balanced_path):
        print(f"Error: Dataset not found at {balanced_path}")
        print("Please run train_with_enhanced_csv.py first to create the dataset.")
        return
    
    with open(balanced_path, 'r', encoding='utf-8') as f:
        all_papers = json.load(f)
    
    # Load model
    classifier = QuartileClassifier()
    classifier.load_model(MODELS_DIR)
    
    # Initialize feature extractor with TF-IDF
    extractor = FeatureExtractor(use_tfidf=True, tfidf_path=TFIDF_VECTORIZER_PATH)
    
    # Test on a sample of papers
    import random
    random.seed(42)
    sample_size = min(10, len(all_papers))
    test_papers = random.sample(all_papers, sample_size)
    
    print(f"\nTesting on {sample_size} random papers from dataset...\n")
    
    import pandas as pd
    correct = 0
    total = 0
    
    for i, paper in enumerate(test_papers, 1):
        actual_quartile = paper.get('quartile', 'Unknown')
        if actual_quartile == 'Unknown' or actual_quartile not in ['Q1', 'Q2', 'Q3', 'Q4']:
            continue
        
        total += 1
        
        # Extract features
        features = extractor.extract_all_features(paper)
        feature_df = pd.DataFrame([features])
        
        # Remove quartile if present
        if 'quartile' in feature_df.columns:
            feature_df = feature_df.drop('quartile', axis=1)
        
        # Make prediction
        prediction = classifier.predict(feature_df)[0]
        probabilities = classifier.predict_proba(feature_df)[0]
        confidence = max(probabilities)
        
        is_correct = prediction == actual_quartile
        if is_correct:
            correct += 1
        
        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        
        print(f"{i}. {paper.get('title', 'No title')[:60]}...")
        print(f"   Predicted: {prediction} ({confidence:.2%}) | Actual: {actual_quartile} | {status}")
        
        # Show probabilities if prediction is wrong
        if not is_correct:
            class_names = classifier.label_encoder.classes_
            proba_dict = {class_names[j]: float(prob) for j, prob in enumerate(probabilities)}
            sorted_probs = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)
            print(f"   Probabilities: {', '.join([f'{q}: {p:.1%}' for q, p in sorted_probs[:3]])}")
        print()
    
    if total > 0:
        accuracy = correct / total * 100
        print(f"Accuracy on sample: {correct}/{total} ({accuracy:.1f}%)")

def example_batch_prediction():
    """Example: Predict quartiles for multiple papers"""
    print("\n" + "=" * 60)
    print("Example: Batch Prediction")
    print("=" * 60)
    
    # Check if model exists
    if not os.path.exists(os.path.join(MODELS_DIR, 'quartile_classifier.joblib')):
        print("Error: Model not found. Please run run_pipeline.py first to train the model.")
        return
    
    # Load model
    classifier = QuartileClassifier()
    classifier.load_model(MODELS_DIR)
    
    # Initialize feature extractor with TF-IDF
    extractor = FeatureExtractor(use_tfidf=True, tfidf_path=TFIDF_VECTORIZER_PATH)
    
    # Example papers
    papers = [
        {
            'title': 'Machine Learning for Medical Diagnosis',
            'abstract': 'We present a machine learning system for automated medical diagnosis using deep neural networks.',
            'authors': ['Dr. Alice Brown'],
            'source': 'pubmed'
        },
        {
            'title': 'Quantum Computing Algorithms',
            'abstract': 'This paper explores novel quantum computing algorithms for optimization problems.',
            'authors': ['Prof. Charlie Davis'],
            'source': 'arxiv'
        },
        {
            'title': 'Climate Change Impact Analysis',
            'abstract': 'A comprehensive analysis of climate change impacts on global ecosystems using statistical models.',
            'authors': ['Dr. Eve Wilson'],
            'source': 'crossref'
        }
    ]
    
    print(f"\nPredicting quartiles for {len(papers)} papers...\n")
    
    import pandas as pd
    results = []
    
    for i, paper in enumerate(papers, 1):
        # Extract features
        features = extractor.extract_all_features(paper)
        feature_df = pd.DataFrame([features])
        
        # Remove quartile if present
        if 'quartile' in feature_df.columns:
            feature_df = feature_df.drop('quartile', axis=1)
        
        # Make prediction
        prediction = classifier.predict(feature_df)[0]
        probabilities = classifier.predict_proba(feature_df)[0]
        confidence = max(probabilities)
        
        results.append({
            'title': paper['title'],
            'prediction': prediction,
            'confidence': confidence
        })
        
        actual = paper.get('quartile', 'Unknown')
        correct = "✓" if actual != 'Unknown' and prediction == actual else ""
        
        print(f"{i}. {paper['title']}")
        print(f"   Predicted: {prediction} (Confidence: {confidence:.2%})")
        if actual != 'Unknown':
            print(f"   Actual: {actual} {correct}")
    
    print(f"\nSummary:")
    quartile_counts = {}
    for result in results:
        q = result['prediction']
        quartile_counts[q] = quartile_counts.get(q, 0) + 1
    
    for quartile, count in sorted(quartile_counts.items()):
        print(f"  {quartile}: {count} papers")

if __name__ == "__main__":
    print("\nResearch Paper Quartile Classification - Example Usage\n")
    
    # Run examples
    try:
        example_predict_single_paper()
        example_test_on_dataset()
        example_batch_prediction()
    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure you have:")
        print("  1. Run run_pipeline.py to train the model")
        print("  2. Installed all dependencies (pip install -r requirements.txt)")

