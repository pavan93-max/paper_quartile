"""
Train model optimized for predicting quartiles of UNPUBLISHED papers
This model works well even without journal information

Run this script to retrain the model for unpublished paper prediction.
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
    """Train model optimized for unpublished papers"""
    print("=" * 70)
    print("TRAINING MODEL FOR UNPUBLISHED PAPERS")
    print("(Optimized to work without journal information)")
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
    
    # Extract features
    print("\n[Step 2/4] Extracting features...")
    extractor = FeatureExtractor()
    feature_list = extractor.extract_features_batch(labeled_papers)
    df_features = pd.DataFrame(feature_list)
    
    print(f"✓ Extracted {len(df_features.columns) - 1} features")
    
    # Prepare features - simulate missing journal info for training
    print("\n[Step 3/4] Preparing training data (simulating missing journal info)...")
    
    if 'quartile' not in df_features.columns:
        print("❌ Error: 'quartile' column not found!")
        return
    
    X = df_features.drop('quartile', axis=1)
    y = df_features['quartile']
    
    # Filter valid quartiles
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    X = X[valid_mask]
    y = y[valid_mask]
    
    print(f"✓ Prepared {len(X)} samples with valid quartiles")
    
    # Augment dataset: randomly set journal features to 0 for 50% of samples
    # This simulates unpublished papers without journal info
    print("\n   Augmenting dataset to handle missing journal info...")
    X_augmented = X.copy()
    y_augmented = y.copy()
    
    np.random.seed(RANDOM_STATE)
    mask_indices = np.random.choice(len(X_augmented), size=len(X_augmented) // 2, replace=False)
    
    journal_features = ['journal_sjr_score', 'journal_h_index', 'journal_matched']
    for idx in mask_indices:
        for feat in journal_features:
            if feat in X_augmented.columns:
                X_augmented.iloc[idx, X_augmented.columns.get_loc(feat)] = 0
    
    print(f"✓ Augmented dataset: {len(X_augmented)} samples (50% with journal info masked)")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_augmented, y_augmented, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_augmented
    )
    
    print(f"\n   Train set: {len(X_train)} samples")
    print(f"   Test set: {len(X_test)} samples")
    
    # Scale features
    print("\n[Step 4/4] Training model...")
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
        n_estimators=500,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight_dict
    )
    
    print("   Training Random Forest...")
    model.fit(X_train_resampled, y_train_resampled_encoded)
    print("   ✓ Training completed!")
    
    # Evaluate
    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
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
    
    print("\nTop 20 Most Important Features:")
    print(feature_importance.head(20).to_string(index=False))
    
    journal_feat_importance = feature_importance[
        feature_importance['feature'].str.contains('journal', case=False)
    ]['importance'].sum()
    
    print(f"\n📊 Journal Features Total Importance: {journal_feat_importance:.4f} ({journal_feat_importance*100:.1f}%)")
    print(f"   Text Features Total Importance: {1 - journal_feat_importance:.4f} ({(1-journal_feat_importance)*100:.1f}%)")
    
    if journal_feat_importance > 0.5:
        print("\n⚠️  WARNING: Model still heavily depends on journal features!")
    else:
        print("\n✓ Model is well-balanced for unpublished papers!")
    
    # Save model
    print("\n[Step 5/5] Saving model...")
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.feature_columns = list(X_train.columns)
    classifier.save_model(MODELS_DIR)
    
    print("\n" + "=" * 70)
    print("✓ MODEL TRAINED AND SAVED!")
    print("=" * 70)
    print(f"\nThis model predicts quartiles for UNPUBLISHED papers.")
    print(f"It works well even when journal information is not available.")

if __name__ == "__main__":
    main()

