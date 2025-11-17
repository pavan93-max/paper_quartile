"""
Train model for UNPUBLISHED papers - NO journal features at all
This model uses ONLY text and content features
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import (
    PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
)
from src.features.feature_extractor import FeatureExtractor
from src.models.train_classifier import QuartileClassifier
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

def main():
    """Train model using ONLY text features (no journal metrics)"""
    print("=" * 70)
    print("TRAINING TEXT-ONLY MODEL FOR UNPUBLISHED PAPERS")
    print("(NO journal features - 100% text and content based)")
    print("=" * 70)
    
    # Load labeled papers
    print("\n[Step 1/4] Loading labeled papers...")
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    
    if not os.path.exists(balanced_path):
        print(f"❌ Error: {balanced_path} not found!")
        return
    
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"✓ Loaded {len(labeled_papers):,} labeled papers")
    
    # Extract features with TF-IDF embeddings
    print("\n[Step 2/4] Extracting features (with TF-IDF embeddings)...")
    extractor = FeatureExtractor(use_tfidf=True, tfidf_max_features=150)  # Use TF-IDF embeddings
    feature_list = extractor.extract_features_batch(labeled_papers)
    df_features = pd.DataFrame(feature_list)
    
    # Save TF-IDF vectorizer for later use
    tfidf_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
    extractor.save_tfidf_vectorizer(tfidf_path)
    print(f"✓ Saved TF-IDF vectorizer to {tfidf_path}")
    
    print(f"✓ Extracted {len(df_features.columns) - 1} features (including {extractor.tfidf_max_features} TF-IDF features)")
    
    # Prepare features - REMOVE all journal-related features
    print("\n[Step 3/4] Preparing training data (REMOVING journal features)...")
    
    if 'quartile' not in df_features.columns:
        print("❌ Error: 'quartile' column not found!")
        return
    
    X = df_features.drop('quartile', axis=1)
    y = df_features['quartile']
    
    # Filter valid quartiles
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    X = X[valid_mask]
    y = y[valid_mask]
    
    # REMOVE all journal-related features
    journal_features = [col for col in X.columns if 'journal' in col.lower()]
    print(f"\n   Removing journal features: {journal_features}")
    X_text_only = X.drop(columns=journal_features)
    
    print(f"✓ Removed {len(journal_features)} journal features")
    print(f"✓ Remaining features: {len(X_text_only.columns)} (text and content only)")
    print(f"✓ Samples: {len(X_text_only)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_text_only, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n   Train set: {len(X_train)} samples")
    print(f"   Test set: {len(X_test)} samples")
    
    # Scale features
    print("\n[Step 4/4] Training text-only model...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE for class balancing
    try:
        from imblearn.over_sampling import SMOTE
        print("   Applying SMOTE for class balancing...")
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train) - 1))
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train.values)
        print(f"   After SMOTE: {len(X_train_resampled)} samples")
    except ImportError:
        print("   ⚠️  imbalanced-learn not installed. Skipping SMOTE.")
        X_train_resampled = X_train_scaled
        y_train_resampled = y_train.values
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    y_train_resampled_encoded = label_encoder.transform(y_train_resampled)
    
    # Train Random Forest
    from sklearn.utils.class_weight import compute_class_weight
    classes_encoded = np.unique(y_train_resampled_encoded)
    class_weights = compute_class_weight('balanced', classes=classes_encoded, y=y_train_resampled_encoded)
    class_weight_dict = dict(zip(classes_encoded, class_weights))
    
    model = RandomForestClassifier(
        n_estimators=600,  # More trees for better text feature learning
        max_depth=25,  # Deeper trees to capture text patterns
        min_samples_split=3,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight_dict
    )
    
    print("   Training Random Forest (text-only)...")
    model.fit(X_train_resampled, y_train_resampled_encoded)
    print("   ✓ Training completed!")
    
    # Evaluate
    print("\n" + "=" * 70)
    print("MODEL EVALUATION (TEXT-ONLY)")
    print("=" * 70)
    
    y_pred_encoded = model.predict(X_test_scaled)
    y_pred = label_encoder.inverse_transform(y_pred_encoded)
    y_test_labels = label_encoder.inverse_transform(y_test_encoded)
    accuracy = accuracy_score(y_test_labels, y_pred)
    
    print(f"\nTest Set Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\nClassification Report:")
    print(classification_report(y_test_labels, y_pred))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 20 Most Important Features (TEXT-ONLY):")
    print(feature_importance.head(20).to_string(index=False))
    
    # Categorize features
    text_features = [f for f in feature_importance['feature'] if any(x in f for x in ['title', 'abstract', 'combined'])]
    metadata_features = [f for f in feature_importance['feature'] if f in ['author_count', 'source_arxiv', 'source_pubmed', 'source_crossref', 'has_doi']]
    
    text_importance = feature_importance[feature_importance['feature'].isin(text_features)]['importance'].sum()
    metadata_importance = feature_importance[feature_importance['feature'].isin(metadata_features)]['importance'].sum() if metadata_features else 0
    
    print(f"\n📊 Feature Distribution:")
    print(f"   Text Features: {text_importance:.4f} ({text_importance*100:.1f}%)")
    print(f"   Metadata Features: {metadata_importance:.4f} ({metadata_importance*100:.1f}%)")
    print(f"   Journal Features: 0.0000 (0.0%) - REMOVED ✓")
    
    # Save model
    print("\n[Step 5/5] Saving text-only model...")
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.feature_columns = list(X_train.columns)  # Only text features
    classifier.save_model(MODELS_DIR)
    
    print("\n" + "=" * 70)
    print("✓ TEXT-ONLY MODEL TRAINED AND SAVED!")
    print("=" * 70)
    print(f"\nThis model uses ONLY text and content features.")
    print(f"NO journal metrics are used - perfect for UNPUBLISHED papers!")
    print(f"\nAccuracy: {accuracy*100:.2f}% (based on text features only)")

if __name__ == "__main__":
    main()

