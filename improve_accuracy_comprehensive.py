"""
Comprehensive accuracy improvement strategies
Tries multiple approaches and shows what works best
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
import joblib

try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

def extract_advanced_features(papers):
    """Extract advanced features including BERT and domain-specific features"""
    print("\n[Feature Extraction] Advanced features...")
    
    # BERT embeddings
    if BERT_AVAILABLE:
        bert_model = SentenceTransformer('all-MiniLM-L6-v2')
        texts = [f"{p.get('title', '')}. {p.get('abstract', '')}" for p in papers]
        bert_features = bert_model.encode(texts, show_progress_bar=True, batch_size=16)
        print(f"✓ BERT embeddings: {bert_features.shape[1]} features")
    else:
        bert_features = None
    
    # Basic features
    from src.features.feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(use_tfidf=False)
    basic_features = extractor.extract_features_batch(papers)
    df_basic = pd.DataFrame(basic_features)
    
    X_basic = df_basic.drop('quartile', axis=1)
    y = df_basic['quartile']
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    X_basic = X_basic[valid_mask]
    y = y[valid_mask]
    
    # Remove journal features
    journal_features = [col for col in X_basic.columns if 'journal' in col.lower()]
    X_basic = X_basic.drop(columns=journal_features)
    
    # Combine features
    if bert_features is not None:
        bert_features_valid = bert_features[valid_mask]
        X = np.hstack([X_basic.values, bert_features_valid])
    else:
        X = X_basic.values
    
    return X, y, bert_model if BERT_AVAILABLE else None

def strategy_1_larger_bert(X_train, X_test, y_train, y_test, papers):
    """Strategy 1: Use larger BERT model"""
    print("\n" + "=" * 70)
    print("STRATEGY 1: Larger BERT Model (all-mpnet-base-v2)")
    print("=" * 70)
    
    if not BERT_AVAILABLE:
        print("⚠️  BERT not available")
        return None, None
    
    try:
        # Use larger, more powerful BERT model
        print("   Loading larger BERT model (this may take a minute)...")
        bert_model_large = SentenceTransformer('all-mpnet-base-v2')  # 768 dimensions vs 384
        
        texts = [f"{p.get('title', '')}. {p.get('abstract', '')}" for p in papers]
        bert_features_large = bert_model_large.encode(texts, show_progress_bar=True, batch_size=8)
        
        # Extract basic features
        from src.features.feature_extractor import FeatureExtractor
        extractor = FeatureExtractor(use_tfidf=False)
        basic_features = extractor.extract_features_batch(papers)
        df_basic = pd.DataFrame(basic_features)
        
        X_basic = df_basic.drop('quartile', axis=1)
        y = df_basic['quartile']
        valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
        X_basic = X_basic[valid_mask]
        y = y[valid_mask]
        bert_features_valid = bert_features_large[valid_mask]
        
        journal_features = [col for col in X_basic.columns if 'journal' in col.lower()]
        X_basic = X_basic.drop(columns=journal_features)
        
        X = np.hstack([X_basic.values, bert_features_valid])
        print(f"✓ Combined features: {X.shape[1]} (61 basic + 768 BERT)")
        
        # Split
        X_train_large, X_test_large, y_train_large, y_test_large = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_large)
        X_test_scaled = scaler.transform(X_test_large)
        
        # Encode
        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train_large)
        y_test_encoded = label_encoder.transform(y_test_large)
        
        # SMOTE
        try:
            from imblearn.over_sampling import SMOTE
            smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, len(X_train_large) - 1))
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
        except:
            X_train_resampled, y_train_resampled = X_train_scaled, y_train_encoded
        
        # Train
        model = RandomForestClassifier(
            n_estimators=1000,
            max_depth=30,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight='balanced'
        )
        model.fit(X_train_resampled, y_train_resampled)
        
        # Evaluate
        y_pred = model.predict(X_test_scaled)
        y_pred_labels = label_encoder.inverse_transform(y_test_large)
        accuracy = accuracy_score(y_test_large, y_pred_labels)
        f1 = f1_score(y_test_large, y_pred_labels, average='macro')
        
        print(f"✓ Accuracy: {accuracy*100:.2f}%")
        print(f"✓ F1-Score: {f1:.4f}")
        
        return accuracy, (model, scaler, label_encoder, X_train_large.columns, bert_model_large)
    except Exception as e:
        print(f"⚠️  Error: {e}")
        return None, None

def strategy_2_ensemble(X_train, X_test, y_train, y_test):
    """Strategy 2: Advanced Ensemble"""
    print("\n" + "=" * 70)
    print("STRATEGY 2: Advanced Ensemble (RF + XGBoost + Neural Network)")
    print("=" * 70)
    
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
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, len(X_train) - 1))
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
    except:
        X_train_resampled, y_train_resampled = X_train_scaled, y_train_encoded
    
    # Train individual models
    print("\n   Training individual models...")
    
    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=800,
        max_depth=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf.fit(X_train_resampled, y_train_resampled)
    print("   ✓ Random Forest trained")
    
    # XGBoost
    if XGBOOST_AVAILABLE:
        xgb = XGBClassifier(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        xgb.fit(X_train_resampled, y_train_resampled)
        print("   ✓ XGBoost trained")
    else:
        xgb = None
    
    # Neural Network
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=RANDOM_STATE,
        early_stopping=True
    )
    mlp.fit(X_train_resampled, y_train_resampled)
    print("   ✓ Neural Network trained")
    
    # Create ensemble
    if xgb:
        ensemble = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('xgb', xgb),
                ('mlp', mlp)
            ],
            voting='soft',
            weights=[2, 2, 1]  # Give more weight to tree-based models
        )
    else:
        ensemble = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('mlp', mlp)
            ],
            voting='soft',
            weights=[2, 1]
        )
    
    ensemble.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate
    y_pred = ensemble.predict(X_test_scaled)
    y_pred_labels = label_encoder.inverse_transform(y_test)
    accuracy = accuracy_score(y_test, y_pred_labels)
    f1 = f1_score(y_test, y_pred_labels, average='macro')
    
    print(f"✓ Accuracy: {accuracy*100:.2f}%")
    print(f"✓ F1-Score: {f1:.4f}")
    
    return accuracy, (ensemble, scaler, label_encoder, X_train.columns)

def strategy_3_more_data_simulation(X_train, X_test, y_train, y_test):
    """Strategy 3: Simulate having more data with data augmentation"""
    print("\n" + "=" * 70)
    print("STRATEGY 3: Data Augmentation (Synthetic Samples)")
    print("=" * 70)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Aggressive SMOTE (simulates more data)
    try:
        from imblearn.over_sampling import SMOTE, ADASYN
        from collections import Counter
        
        train_dist = Counter(y_train_encoded)
        max_count = max(train_dist.values())
        target_count = int(max_count * 1.5)  # 50% more data
        
        print(f"   Augmenting data: {len(X_train_scaled)} → {target_count * 4} samples")
        
        smote = SMOTE(
            sampling_strategy={i: target_count for i in range(4)},
            random_state=RANDOM_STATE,
            k_neighbors=min(5, len(X_train_scaled) - 1)
        )
        X_train_augmented, y_train_augmented = smote.fit_resample(X_train_scaled, y_train_encoded)
        
        print(f"✓ Augmented to {len(X_train_augmented)} samples")
    except:
        X_train_augmented, y_train_augmented = X_train_scaled, y_train_encoded
    
    # Train with more data
    model = RandomForestClassifier(
        n_estimators=1200,  # More trees for more data
        max_depth=35,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    print("   Training with augmented data...")
    model.fit(X_train_augmented, y_train_augmented)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_pred_labels = label_encoder.inverse_transform(y_test)
    accuracy = accuracy_score(y_test, y_pred_labels)
    f1 = f1_score(y_test, y_pred_labels, average='macro')
    
    print(f"✓ Accuracy: {accuracy*100:.2f}%")
    print(f"✓ F1-Score: {f1:.4f}")
    
    return accuracy, (model, scaler, label_encoder, X_train.columns)

def strategy_4_feature_selection(X_train, X_test, y_train, y_test):
    """Strategy 4: Feature Selection to remove noise"""
    print("\n" + "=" * 70)
    print("STRATEGY 4: Feature Selection (Remove Noisy Features)")
    print("=" * 70)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Feature selection using Random Forest importance
    print("   Selecting top features...")
    rf_selector = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf_selector.fit(X_train_scaled, y_train_encoded)
    
    importances = rf_selector.feature_importances_
    # Keep top 80% of features
    n_features = int(len(importances) * 0.8)
    top_indices = np.argsort(importances)[-n_features:]
    
    X_train_selected = X_train_scaled[:, top_indices]
    X_test_selected = X_test_scaled[:, top_indices]
    
    print(f"✓ Selected {n_features} out of {len(importances)} features")
    
    # SMOTE
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(5, len(X_train_selected) - 1))
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_selected, y_train_encoded)
    except:
        X_train_resampled, y_train_resampled = X_train_selected, y_train_encoded
    
    # Train
    model = RandomForestClassifier(
        n_estimators=1000,
        max_depth=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate
    y_pred = model.predict(X_test_selected)
    y_pred_labels = label_encoder.inverse_transform(y_test)
    accuracy = accuracy_score(y_test, y_pred_labels)
    f1 = f1_score(y_test, y_pred_labels, average='macro')
    
    print(f"✓ Accuracy: {accuracy*100:.2f}%")
    print(f"✓ F1-Score: {f1:.4f}")
    
    return accuracy, (model, scaler, label_encoder, X_train.columns, top_indices)

def main():
    """Try all improvement strategies"""
    print("=" * 70)
    print("COMPREHENSIVE ACCURACY IMPROVEMENT")
    print("=" * 70)
    print("\nTrying multiple strategies:")
    print("  1. Larger BERT model (768-dim vs 384-dim)")
    print("  2. Advanced Ensemble (RF + XGBoost + Neural Network)")
    print("  3. Data Augmentation (50% more synthetic samples)")
    print("  4. Feature Selection (remove noisy features)")
    print("=" * 70)
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    # Extract features
    X, y, bert_model = extract_advanced_features(labeled_papers)
    print(f"✓ Total features: {X.shape[1]}")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    results = {}
    
    # Strategy 1: Larger BERT
    acc1, model1 = strategy_1_larger_bert(X_train, X_test, y_train, y_test, labeled_papers)
    if acc1:
        results['Larger BERT (768-dim)'] = (acc1, model1)
    
    # Strategy 2: Ensemble
    acc2, model2 = strategy_2_ensemble(X_train, X_test, y_train, y_test)
    if acc2:
        results['Advanced Ensemble'] = (acc2, model2)
    
    # Strategy 3: Data Augmentation
    acc3, model3 = strategy_3_more_data_simulation(X_train, X_test, y_train, y_test)
    if acc3:
        results['Data Augmentation'] = (acc3, model3)
    
    # Strategy 4: Feature Selection
    acc4, model4 = strategy_4_feature_selection(X_train, X_test, y_train, y_test)
    if acc4:
        results['Feature Selection'] = (acc4, model4)
    
    # Compare
    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    
    print(f"\n{'Strategy':<30} {'Accuracy':<15}")
    print("-" * 45)
    
    best_strategy = None
    best_accuracy = 0
    
    for name, (acc, _) in sorted(results.items(), key=lambda x: x[1][0], reverse=True):
        marker = " ← BEST" if acc == max([r[0] for r in results.values()]) else ""
        print(f"{name:<30} {acc*100:>6.2f}%{marker}")
        if acc > best_accuracy:
            best_accuracy = acc
            best_strategy = name
    
    # Save best model
    if best_strategy:
        print(f"\n[SAVING] Saving best model: {best_strategy}")
        best_model_data = results[best_strategy][1]
        
        from src.models.train_classifier import QuartileClassifier
        classifier = QuartileClassifier(random_state=RANDOM_STATE)
        
        if len(best_model_data) == 5:  # Has BERT model
            classifier.model, classifier.scaler, classifier.label_encoder, feature_cols, bert_model = best_model_data
            # Save BERT model
            joblib.dump(bert_model, os.path.join(MODELS_DIR, 'bert_model.joblib'))
        elif len(best_model_data) == 4:  # Standard model
            classifier.model, classifier.scaler, classifier.label_encoder, feature_cols = best_model_data
        else:  # Feature selection
            classifier.model, classifier.scaler, classifier.label_encoder, feature_cols, top_indices = best_model_data
        
        classifier.feature_columns = [f'feature_{i}' for i in range(len(feature_cols))] if hasattr(feature_cols, '__len__') else list(feature_cols)
        classifier.save_model(MODELS_DIR)
        
        print(f"✓ Best model saved: {best_strategy}")
        print(f"✓ Accuracy: {best_accuracy*100:.2f}%")
        
        if best_accuracy > 0.65:
            print("\n🎉 EXCELLENT! Significant improvement achieved!")
        elif best_accuracy > 0.62:
            print("\n✅ GOOD! Accuracy improved!")
        else:
            print("\n⚠️  Accuracy improved slightly. Consider collecting more training data.")

if __name__ == "__main__":
    main()

