"""
Advanced Model Improvements:
1. Add TF-IDF features for better text understanding
2. Try ensemble methods (XGBoost, LightGBM)
3. Add more sophisticated text features
4. Feature selection to remove noise
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import (
    PROCESSED_DATA_DIR, DATASETS_DIR, MODELS_DIR,
    TEST_SIZE, RANDOM_STATE
)
from src.features.feature_extractor import FeatureExtractor
from src.models.train_classifier import QuartileClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib

def add_tfidf_features(papers, X_existing):
    """Add TF-IDF features from title and abstract"""
    print("\n[Advanced Feature] Adding TF-IDF features...")
    
    # Combine title and abstract for TF-IDF
    texts = []
    for paper in papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        combined = f"{title} {abstract}"
        texts.append(combined)
    
    # Create TF-IDF vectorizer (limit to top 50 features to avoid overfitting)
    tfidf = TfidfVectorizer(
        max_features=50,
        ngram_range=(1, 2),  # Unigrams and bigrams
        min_df=2,  # Word must appear in at least 2 documents
        max_df=0.95,  # Ignore words in >95% of documents
        stop_words='english'
    )
    
    tfidf_features = tfidf.fit_transform(texts).toarray()
    
    # Create feature names
    feature_names = [f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
    
    # Convert to DataFrame
    tfidf_df = pd.DataFrame(tfidf_features, columns=feature_names, index=X_existing.index)
    
    print(f"   Added {len(feature_names)} TF-IDF features")
    print(f"   Top terms: {list(tfidf.get_feature_names_out()[:10])}")
    
    return tfidf_df, tfidf

def try_xgboost(X_train, X_test, y_train, y_test):
    """Try XGBoost classifier"""
    try:
        import xgboost as xgb
        print("\n[Model] Trying XGBoost...")
        
        # Calculate class weights
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        weight_dict = dict(zip(classes, class_weights))
        
        # Create weight array
        sample_weights = np.array([weight_dict[y] for y in y_train])
        
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            eval_metric='mlogloss'
        )
        
        model.fit(X_train, y_train, sample_weight=sample_weights)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"   XGBoost Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   XGBoost F1-Score: {f1:.4f}")
        
        return model, accuracy, f1
    except ImportError:
        print("   ⚠️  XGBoost not installed. Skipping.")
        return None, 0, 0

def try_lightgbm(X_train, X_test, y_train, y_test):
    """Try LightGBM classifier"""
    try:
        import lightgbm as lgb
        print("\n[Model] Trying LightGBM...")
        
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        weight_dict = dict(zip(classes, class_weights))
        sample_weights = np.array([weight_dict[y] for y in y_train])
        
        model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        )
        
        model.fit(X_train, y_train, sample_weight=sample_weights)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        
        print(f"   LightGBM Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   LightGBM F1-Score: {f1:.4f}")
        
        return model, accuracy, f1
    except ImportError:
        print("   ⚠️  LightGBM not installed. Skipping.")
        return None, 0, 0

def feature_selection(X_train, y_train, X_test, threshold=0.01):
    """Remove low-importance features"""
    print("\n[Feature Selection] Removing low-importance features...")
    
    # Train a quick RF to get feature importance
    rf_temp = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    rf_temp.fit(X_train, y_train)
    
    importances = rf_temp.feature_importances_
    feature_names = X_train.columns
    
    # Select features above threshold
    selected_mask = importances >= threshold
    selected_features = feature_names[selected_mask]
    
    print(f"   Selected {len(selected_features)}/{len(feature_names)} features")
    print(f"   Removed {len(feature_names) - len(selected_features)} low-importance features")
    
    return X_train[selected_features], X_test[selected_features], selected_features

def main():
    print("=" * 70)
    print("ADVANCED MODEL IMPROVEMENTS")
    print("=" * 70)
    
    # Load data
    print("\n[1/6] Loading data...")
    balanced_path = os.path.join(PROCESSED_DATA_DIR, "labeled_papers_balanced.json")
    
    with open(balanced_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
    
    print(f"   Loaded {len(papers):,} papers")
    
    # Extract existing features
    print("\n[2/6] Extracting base features...")
    extractor = FeatureExtractor()
    feature_list = extractor.extract_features_batch(papers)
    df_features = pd.DataFrame(feature_list)
    
    # Prepare features
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    X, y = classifier.prepare_features(df_features, filter_invalid=True)
    
    print(f"   Base features: {len(X.columns)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    # Add TF-IDF features (before SMOTE to maintain alignment)
    print("\n[4/6] Adding advanced text features...")
    
    # Get papers in same order as X_train (before SMOTE)
    train_papers = [p for p in papers if p.get('quartile') in ['Q1', 'Q2', 'Q3', 'Q4']]
    train_papers = train_papers[:len(X_train)]
    
    # Create TF-IDF from original training texts
    texts_train = [f"{p.get('title', '')} {p.get('abstract', '')}" for p in train_papers]
    tfidf = TfidfVectorizer(
        max_features=50,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words='english'
    )
    tfidf_train_original = tfidf.fit_transform(texts_train).toarray()
    tfidf_feature_names = [f'tfidf_{i}' for i in range(tfidf_train_original.shape[1])]
    tfidf_train_df = pd.DataFrame(tfidf_train_original, columns=tfidf_feature_names)
    
    print(f"   Added {len(tfidf_feature_names)} TF-IDF features")
    
    # Combine with original features (before SMOTE)
    X_train_with_tfidf = pd.concat([X_train_scaled.reset_index(drop=True), tfidf_train_df.reset_index(drop=True)], axis=1)
    
    # Now apply SMOTE to combined features
    print("   Applying SMOTE to enhanced features...")
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train_with_tfidf) - 1))
        X_train_enhanced, y_train_resampled = smote.fit_resample(X_train_with_tfidf, y_train.values)
        y_train = pd.Series(y_train_resampled)
        X_train_enhanced = pd.DataFrame(X_train_enhanced, columns=X_train_with_tfidf.columns)
        print(f"   After SMOTE: {len(X_train_enhanced)} samples")
    except:
        X_train_enhanced = X_train_with_tfidf
    
    # Get test papers for TF-IDF
    test_papers = [p for p in papers if p.get('quartile') in ['Q1', 'Q2', 'Q3', 'Q4']][len(X_train):len(X_train)+len(X_test)]
    texts_test = [f"{p.get('title', '')} {p.get('abstract', '')}" for p in test_papers]
    tfidf_test = pd.DataFrame(
        tfidf.transform(texts_test).toarray(),
        columns=tfidf_feature_names
    )
    X_test_enhanced = pd.concat([X_test_scaled.reset_index(drop=True), tfidf_test.reset_index(drop=True)], axis=1)
    
    print(f"   Enhanced features: {len(X_train_enhanced.columns)} (added {len(tfidf_feature_names)} TF-IDF)")
    
    # Feature selection
    print("\n[5/6] Feature selection...")
    X_train_selected, X_test_selected, selected_features = feature_selection(
        X_train_enhanced, y_train, X_test_enhanced, threshold=0.005
    )
    
    # Test different models
    print("\n[6/6] Testing advanced models...")
    
    results = {}
    
    # Current Random Forest (baseline)
    print("\n[Baseline] Current Random Forest...")
    rf_current = RandomForestClassifier(
        n_estimators=500,
        max_depth=15,
        min_samples_split=2,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_current.fit(X_train_selected, y_train)
    y_pred_rf = rf_current.predict(X_test_selected)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    f1_rf = f1_score(y_test, y_pred_rf, average='macro')
    results['RF (Enhanced)'] = (rf_current, acc_rf, f1_rf)
    print(f"   Accuracy: {acc_rf:.4f} ({acc_rf*100:.2f}%)")
    print(f"   F1-Score: {f1_rf:.4f}")
    
    # XGBoost
    xgb_model, acc_xgb, f1_xgb = try_xgboost(X_train_selected, X_test_selected, y_train, y_test)
    if xgb_model:
        results['XGBoost'] = (xgb_model, acc_xgb, f1_xgb)
    
    # LightGBM
    lgb_model, acc_lgb, f1_lgb = try_lightgbm(X_train_selected, X_test_selected, y_train, y_test)
    if lgb_model:
        results['LightGBM'] = (lgb_model, acc_lgb, f1_lgb)
    
    # Gradient Boosting
    print("\n[Model] Trying Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE
    )
    gb.fit(X_train_selected, y_train)
    y_pred_gb = gb.predict(X_test_selected)
    acc_gb = accuracy_score(y_test, y_pred_gb)
    f1_gb = f1_score(y_test, y_pred_gb, average='macro')
    results['Gradient Boosting'] = (gb, acc_gb, f1_gb)
    print(f"   Accuracy: {acc_gb:.4f} ({acc_gb*100:.2f}%)")
    print(f"   F1-Score: {f1_gb:.4f}")
    
    # Summary
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Model':<20} {'Accuracy':<15} {'F1-Score':<15}")
    print("-" * 50)
    for model_name, (model, acc, f1) in sorted(results.items(), key=lambda x: x[1][1], reverse=True):
        print(f"{model_name:<20} {acc:.4f} ({acc*100:.2f}%)  {f1:.4f}")
    
    # Best model
    best_name, (best_model, best_acc, best_f1) = max(results.items(), key=lambda x: x[1][1])
    print(f"\n🏆 Best Model: {best_name}")
    print(f"   Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"   F1-Score: {best_f1:.4f}")
    
    # Save best model if better
    current_model_path = os.path.join(MODELS_DIR, 'quartile_classifier.joblib')
    if os.path.exists(current_model_path):
        current_classifier = QuartileClassifier()
        current_classifier.load_model(MODELS_DIR)
        X_test_current = scaler.transform(X_test)
        y_pred_current = current_classifier.model.predict(X_test_current)
        acc_current = accuracy_score(y_test, y_pred_current)
        
        if best_acc > acc_current:
            print(f"\n✓ Improvement: {best_acc - acc_current:.4f} ({((best_acc - acc_current)/acc_current*100):.2f}% relative)")
            print(f"\nTo use {best_name}:")
            print(f"  1. Save the enhanced model")
            print(f"  2. Update feature extraction to include TF-IDF")
        else:
            print(f"\n→ Current model is still best ({acc_current:.4f} vs {best_acc:.4f})")

if __name__ == "__main__":
    main()

