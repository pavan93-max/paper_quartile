"""
Comprehensive model improvement for better accuracy
Tries multiple strategies: more TF-IDF features, better models, hyperparameter tuning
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
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("⚠️  XGBoost not available. Install with: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("⚠️  LightGBM not available. Install with: pip install lightgbm")

def load_data():
    """Load and prepare data"""
    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)
    
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    
    if not os.path.exists(balanced_path):
        print(f"❌ Error: {balanced_path} not found!")
        return None, None
    
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"✓ Loaded {len(labeled_papers):,} labeled papers")
    return labeled_papers

def extract_features_with_more_tfidf(papers, tfidf_features=300):
    """Extract features with more TF-IDF features"""
    print(f"\n[Feature Extraction] Using {tfidf_features} TF-IDF features...")
    extractor = FeatureExtractor(use_tfidf=True, tfidf_max_features=tfidf_features)
    feature_list = extractor.extract_features_batch(papers)
    df_features = pd.DataFrame(feature_list)
    
    # Save TF-IDF vectorizer
    tfidf_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
    extractor.save_tfidf_vectorizer(tfidf_path)
    print(f"✓ Saved TF-IDF vectorizer ({tfidf_features} features)")
    
    return df_features, extractor

def prepare_data(df_features):
    """Prepare training data"""
    if 'quartile' not in df_features.columns:
        return None, None
    
    X = df_features.drop('quartile', axis=1)
    y = df_features['quartile']
    
    # Filter valid quartiles
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    X = X[valid_mask]
    y = y[valid_mask]
    
    # Remove journal features
    journal_features = [col for col in X.columns if 'journal' in col.lower()]
    if journal_features:
        X = X.drop(columns=journal_features)
        print(f"✓ Removed {len(journal_features)} journal features")
    
    print(f"✓ Prepared {len(X)} samples with {len(X.columns)} features")
    return X, y

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple models and find the best one"""
    print("\n" + "=" * 70)
    print("TRAINING MULTIPLE MODELS")
    print("=" * 70)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Apply SMOTE
    try:
        from imblearn.over_sampling import SMOTE
        print("\n[SMOTE] Applying class balancing...")
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train) - 1))
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
        print(f"✓ After SMOTE: {len(X_train_resampled)} samples")
    except ImportError:
        X_train_resampled = X_train_scaled
        y_train_resampled = y_train_encoded
    
    results = {}
    
    # 1. Random Forest with hyperparameter tuning
    print("\n[1/4] Training Random Forest (with hyperparameter tuning)...")
    rf_param_grid = {
        'n_estimators': [400, 600, 800],
        'max_depth': [20, 25, 30],
        'min_samples_split': [2, 3],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2']
    }
    
    rf_base = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    rf_grid = GridSearchCV(
        rf_base, rf_param_grid,
        cv=3, scoring='f1_macro',
        n_jobs=-1, verbose=1
    )
    
    rf_grid.fit(X_train_resampled, y_train_resampled)
    rf_best = rf_grid.best_estimator_
    
    y_pred_rf = rf_best.predict(X_test_scaled)
    y_pred_rf_labels = label_encoder.inverse_transform(y_pred_rf)
    accuracy_rf = accuracy_score(y_test, y_pred_rf_labels)
    f1_rf = f1_score(y_test, y_pred_rf_labels, average='macro')
    
    results['Random Forest'] = {
        'model': rf_best,
        'accuracy': accuracy_rf,
        'f1': f1_rf,
        'best_params': rf_grid.best_params_
    }
    
    print(f"   ✓ Accuracy: {accuracy_rf:.4f} ({accuracy_rf*100:.2f}%)")
    print(f"   ✓ F1-Score: {f1_rf:.4f}")
    print(f"   ✓ Best params: {rf_grid.best_params_}")
    
    # 2. Gradient Boosting
    print("\n[2/4] Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.1,
        random_state=RANDOM_STATE
    )
    gb.fit(X_train_resampled, y_train_resampled)
    
    y_pred_gb = gb.predict(X_test_scaled)
    y_pred_gb_labels = label_encoder.inverse_transform(y_pred_gb)
    accuracy_gb = accuracy_score(y_test, y_pred_gb_labels)
    f1_gb = f1_score(y_test, y_pred_gb_labels, average='macro')
    
    results['Gradient Boosting'] = {
        'model': gb,
        'accuracy': accuracy_gb,
        'f1': f1_gb
    }
    
    print(f"   ✓ Accuracy: {accuracy_gb:.4f} ({accuracy_gb*100:.2f}%)")
    print(f"   ✓ F1-Score: {f1_gb:.4f}")
    
    # 3. XGBoost (if available)
    if XGBOOST_AVAILABLE:
        print("\n[3/4] Training XGBoost...")
        xgb = XGBClassifier(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        xgb.fit(X_train_resampled, y_train_resampled)
        
        y_pred_xgb = xgb.predict(X_test_scaled)
        y_pred_xgb_labels = label_encoder.inverse_transform(y_pred_xgb)
        accuracy_xgb = accuracy_score(y_test, y_pred_xgb_labels)
        f1_xgb = f1_score(y_test, y_pred_xgb_labels, average='macro')
        
        results['XGBoost'] = {
            'model': xgb,
            'accuracy': accuracy_xgb,
            'f1': f1_xgb
        }
        
        print(f"   ✓ Accuracy: {accuracy_xgb:.4f} ({accuracy_xgb*100:.2f}%)")
        print(f"   ✓ F1-Score: {f1_xgb:.4f}")
    else:
        print("\n[3/4] Skipping XGBoost (not installed)")
    
    # 4. LightGBM (if available)
    if LIGHTGBM_AVAILABLE:
        print("\n[4/4] Training LightGBM...")
        lgbm = LGBMClassifier(
            n_estimators=400,
            max_depth=10,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        )
        lgbm.fit(X_train_resampled, y_train_resampled)
        
        y_pred_lgbm = lgbm.predict(X_test_scaled)
        y_pred_lgbm_labels = label_encoder.inverse_transform(y_pred_lgbm)
        accuracy_lgbm = accuracy_score(y_test, y_pred_lgbm_labels)
        f1_lgbm = f1_score(y_test, y_pred_lgbm_labels, average='macro')
        
        results['LightGBM'] = {
            'model': lgbm,
            'accuracy': accuracy_lgbm,
            'f1': f1_lgbm
        }
        
        print(f"   ✓ Accuracy: {accuracy_lgbm:.4f} ({accuracy_lgbm*100:.2f}%)")
        print(f"   ✓ F1-Score: {f1_lgbm:.4f}")
    else:
        print("\n[4/4] Skipping LightGBM (not installed)")
    
    return results, scaler, label_encoder, X_train.columns

def main():
    """Main improvement pipeline"""
    print("=" * 70)
    print("COMPREHENSIVE MODEL IMPROVEMENT")
    print("=" * 70)
    print("\nStrategies:")
    print("  1. More TF-IDF features (300 instead of 150)")
    print("  2. Hyperparameter tuning for Random Forest")
    print("  3. Testing multiple algorithms (RF, GB, XGBoost, LightGBM)")
    print("  4. Selecting best model based on accuracy and F1-score")
    print("=" * 70)
    
    # Load data
    papers = load_data()
    if papers is None:
        return
    
    # Extract features with more TF-IDF
    df_features, extractor = extract_features_with_more_tfidf(papers, tfidf_features=300)
    print(f"\n✓ Total features: {len(df_features.columns) - 1}")
    
    # Prepare data
    X, y = prepare_data(df_features)
    if X is None:
        return
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # Train and evaluate models
    results, scaler, label_encoder, feature_columns = train_and_evaluate_models(
        X_train, X_test, y_train, y_test
    )
    
    # Find best model
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_result = results[best_model_name]
    
    print(f"\n{'Model':<20} {'Accuracy':<15} {'F1-Score':<15}")
    print("-" * 50)
    for name, result in sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True):
        marker = " ← BEST" if name == best_model_name else ""
        print(f"{name:<20} {result['accuracy']*100:>6.2f}%       {result['f1']:>6.4f}{marker}")
    
    print("\n" + "=" * 70)
    print(f"BEST MODEL: {best_model_name}")
    print("=" * 70)
    print(f"Accuracy: {best_result['accuracy']*100:.2f}%")
    print(f"F1-Score: {best_result['f1']:.4f}")
    
    # Detailed evaluation of best model
    print("\nDetailed Classification Report:")
    best_model = best_result['model']
    X_test_scaled = scaler.transform(X_test)
    y_pred = best_model.predict(X_test_scaled)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    print(classification_report(y_test, y_pred_labels))
    
    # Save best model
    print("\n[SAVING] Saving best model...")
    from src.models.train_classifier import QuartileClassifier
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = best_model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.feature_columns = list(feature_columns)
    classifier.save_model(MODELS_DIR)
    
    print(f"✓ Saved {best_model_name} model")
    print(f"✓ Model accuracy: {best_result['accuracy']*100:.2f}%")
    
    if best_result['accuracy'] > 0.60:
        print("\n✅ SUCCESS! Model accuracy improved significantly!")
    elif best_result['accuracy'] > 0.55:
        print("\n⚠️  Model accuracy improved but could be better.")
        print("   Consider collecting more training data or using deep learning.")
    else:
        print("\n⚠️  Model accuracy is still low.")
        print("   Consider:")
        print("   - Collecting more diverse training data")
        print("   - Using deep learning (neural networks)")
        print("   - Adding more domain-specific features")

if __name__ == "__main__":
    main()

