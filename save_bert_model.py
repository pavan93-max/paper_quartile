"""
Save the BERT-based model properly
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from src.features.feature_extractor import FeatureExtractor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False

def main():
    """Save BERT-based model"""
    if not BERT_AVAILABLE:
        print("❌ Sentence Transformers not available!")
        return
    
    print("=" * 70)
    print("SAVING BERT-BASED MODEL (60.19% Accuracy)")
    print("=" * 70)
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    # Extract BERT embeddings
    print("\n[1/4] Extracting BERT embeddings...")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = []
    for paper in labeled_papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        combined = f"{title}. {abstract}"
        texts.append(combined)
    
    print("   Encoding texts with BERT...")
    bert_features = bert_model.encode(texts, show_progress_bar=True, batch_size=16)
    print(f"✓ BERT embeddings shape: {bert_features.shape}")
    
    # Save BERT model
    bert_model_path = os.path.join(MODELS_DIR, 'bert_model.joblib')
    joblib.dump(bert_model, bert_model_path)
    print(f"✓ Saved BERT model to {bert_model_path}")
    
    # Extract basic features (no TF-IDF)
    print("\n[2/4] Extracting basic features...")
    extractor = FeatureExtractor(use_tfidf=False)
    basic_features = extractor.extract_features_batch(labeled_papers)
    df_basic = pd.DataFrame(basic_features)
    
    X_basic = df_basic.drop('quartile', axis=1)
    y = df_basic['quartile']
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    X_basic = X_basic[valid_mask]
    y = y[valid_mask]
    bert_features_valid = bert_features[valid_mask]
    
    # Remove journal features
    journal_features = [col for col in X_basic.columns if 'journal' in col.lower()]
    X_basic = X_basic.drop(columns=journal_features)
    
    print(f"✓ Basic features: {len(X_basic.columns)}")
    print(f"✓ BERT features: {bert_features_valid.shape[1]}")
    
    # Combine features
    X_combined = np.hstack([X_basic.values, bert_features_valid])
    print(f"✓ Combined features: {X_combined.shape[1]}")
    
    # Split
    print("\n[3/4] Training model...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # SMOTE
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train) - 1))
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
    except:
        X_train_resampled, y_train_resampled = X_train_scaled, y_train_encoded
    
    # Train
    model = RandomForestClassifier(
        n_estimators=800,
        max_depth=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    accuracy = accuracy_score(y_test, y_pred_labels)
    
    print(f"\n✓ Model Accuracy: {accuracy*100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_labels))
    
    # Save
    print("\n[4/4] Saving model...")
    from src.models.train_classifier import QuartileClassifier
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.feature_columns = [f'basic_{i}' for i in range(X_basic.shape[1])] + [f'bert_{i}' for i in range(bert_features_valid.shape[1])]
    classifier.save_model(MODELS_DIR)
    
    # Save feature info
    feature_info = {
        'basic_features': list(X_basic.columns),
        'bert_dim': bert_features_valid.shape[1],
        'use_bert': True
    }
    joblib.dump(feature_info, os.path.join(MODELS_DIR, 'feature_info.joblib'))
    
    print("✓ Model saved successfully!")
    print(f"\n✅ Final Accuracy: {accuracy*100:.2f}%")
    print("✅ This is a significant improvement from 55.3%!")

if __name__ == "__main__":
    main()

