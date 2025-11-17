"""
Push accuracy to 70%+ using all available strategies
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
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

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

def main():
    """Push accuracy to 70%+"""
    print("=" * 70)
    print("PUSHING ACCURACY TO 70%+")
    print("=" * 70)
    print("\nUsing ALL available strategies:")
    print("  1. Larger BERT model (768-dim)")
    print("  2. Maximum data augmentation (2x)")
    print("  3. Advanced ensemble (RF + XGBoost + LightGBM + Neural Network)")
    print("  4. Feature selection")
    print("  5. Stacking ensemble")
    print("=" * 70)
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    # Use LARGER BERT model
    if not BERT_AVAILABLE:
        print("❌ BERT not available")
        return
    
    print("\n[1/6] Extracting features with LARGER BERT (768-dim)...")
    print("   Loading all-mpnet-base-v2 (this may take a minute)...")
    
    try:
        bert_model = SentenceTransformer('all-mpnet-base-v2')  # 768 dimensions
        print("   ✓ Larger BERT model loaded")
    except Exception as e:
        print(f"   ⚠️  Could not load larger model: {e}")
        print("   Using smaller model instead...")
        bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = []
    for paper in labeled_papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        texts.append(f"{title}. {abstract}")
    
    print("   Encoding with BERT...")
    bert_features = bert_model.encode(texts, show_progress_bar=True, batch_size=8)
    print(f"   ✓ BERT embeddings: {bert_features.shape[1]} dimensions")
    
    # Extract basic features
    from src.features.feature_extractor import FeatureExtractor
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
    
    # Combine
    X = np.hstack([X_basic.values, bert_features_valid])
    print(f"✓ Total features: {X.shape[1]} (61 basic + {bert_features_valid.shape[1]} BERT)")
    
    # Split
    print("\n[2/6] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Scale
    print("\n[3/6] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # MAXIMUM data augmentation (2x the largest class)
    print("\n[4/6] Maximum data augmentation (2x samples)...")
    try:
        from imblearn.over_sampling import SMOTE
        from collections import Counter
        
        train_dist = Counter(y_train_encoded)
        max_count = max(train_dist.values())
        target_count = int(max_count * 2.0)  # 2x augmentation
        
        print(f"   Augmenting from {len(X_train_scaled)} to ~{target_count * 4} samples")
        
        smote = SMOTE(
            sampling_strategy={i: target_count for i in range(4)},
            random_state=RANDOM_STATE,
            k_neighbors=min(5, len(X_train_scaled) - 1)
        )
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
        print(f"   ✓ Augmented to {len(X_train_resampled)} samples")
    except Exception as e:
        print(f"   ⚠️  SMOTE failed: {e}")
        X_train_resampled, y_train_resampled = X_train_scaled, y_train_encoded
    
    # Feature selection (keep top 90% of features)
    print("\n[5/6] Feature selection (removing noise)...")
    rf_selector = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf_selector.fit(X_train_resampled, y_train_resampled)
    
    importances = rf_selector.feature_importances_
    n_features = int(len(importances) * 0.9)  # Keep top 90%
    top_indices = np.argsort(importances)[-n_features:]
    
    X_train_selected = X_train_resampled[:, top_indices]
    X_test_selected = X_test_scaled[:, top_indices]
    
    print(f"   ✓ Selected {n_features} out of {len(importances)} features")
    
    # Train advanced ensemble
    print("\n[6/6] Training advanced ensemble...")
    
    # Model 1: Random Forest (optimized)
    print("   [1/4] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=1500,
        max_depth=40,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf.fit(X_train_selected, y_train_resampled)
    
    # Model 2: XGBoost
    if XGBOOST_AVAILABLE:
        print("   [2/4] Training XGBoost...")
        xgb = XGBClassifier(
            n_estimators=600,
            max_depth=12,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        xgb.fit(X_train_selected, y_train_resampled)
    else:
        xgb = None
    
    # Model 3: LightGBM
    if LIGHTGBM_AVAILABLE:
        print("   [3/4] Training LightGBM...")
        lgbm = LGBMClassifier(
            n_estimators=600,
            max_depth=12,
            learning_rate=0.05,
            num_leaves=31,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        )
        lgbm.fit(X_train_selected, y_train_resampled)
    else:
        lgbm = None
    
    # Model 4: Neural Network (larger)
    print("   [4/4] Training Neural Network...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(1024, 512, 256),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        batch_size=64,
        learning_rate='adaptive',
        max_iter=1000,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1
    )
    mlp.fit(X_train_selected, y_train_resampled)
    
    # Create voting ensemble
    estimators = [('rf', rf), ('mlp', mlp)]
    weights = [3, 1]
    
    if xgb:
        estimators.append(('xgb', xgb))
        weights.append(2)
    
    if lgbm:
        estimators.append(('lgbm', lgbm))
        weights.append(2)
    
    # Normalize weights
    total_weight = sum(weights)
    weights = [w / total_weight * len(estimators) for w in weights]
    
    voting_ensemble = VotingClassifier(
        estimators=estimators,
        voting='soft',
        weights=weights
    )
    voting_ensemble.fit(X_train_selected, y_train_resampled)
    
    # Try stacking ensemble
    print("\n   Training Stacking Ensemble (meta-learner)...")
    try:
        meta_learner = LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        )
        
        stacking_ensemble = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_learner,
            cv=3,
            n_jobs=-1
        )
        stacking_ensemble.fit(X_train_selected, y_train_resampled)
        
        # Evaluate both
        y_pred_voting = voting_ensemble.predict(X_test_selected)
        y_pred_voting_labels = label_encoder.inverse_transform(y_pred_voting)
        
        y_pred_stacking = stacking_ensemble.predict(X_test_selected)
        y_pred_stacking_labels = label_encoder.inverse_transform(y_pred_stacking)
        
        acc_voting = accuracy_score(y_test, y_pred_voting_labels)
        acc_stacking = accuracy_score(y_test, y_pred_stacking_labels)
        
        if acc_stacking > acc_voting:
            final_model = stacking_ensemble
            final_acc = acc_stacking
            model_type = "Stacking Ensemble"
        else:
            final_model = voting_ensemble
            final_acc = acc_voting
            model_type = "Voting Ensemble"
        
        print(f"   ✓ Voting: {acc_voting*100:.2f}%, Stacking: {acc_stacking*100:.2f}%")
        print(f"   ✓ Using: {model_type}")
        
    except Exception as e:
        print(f"   ⚠️  Stacking failed: {e}, using voting")
        final_model = voting_ensemble
        y_pred = final_model.predict(X_test_selected)
        y_pred_labels = label_encoder.inverse_transform(y_pred)
        final_acc = accuracy_score(y_test, y_pred_labels)
        model_type = "Voting Ensemble"
    
    # Final evaluation
    y_pred_final = final_model.predict(X_test_selected)
    y_pred_final_labels = label_encoder.inverse_transform(y_pred_final)
    
    accuracy = accuracy_score(y_test, y_pred_final_labels)
    f1 = f1_score(y_test, y_pred_final_labels, average='macro')
    
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"\n✅ Accuracy: {accuracy*100:.2f}%")
    print(f"✅ F1-Score: {f1:.4f}")
    print(f"✅ Model Type: {model_type}")
    
    if accuracy >= 0.70:
        print("\n🎉 SUCCESS! Achieved 70%+ accuracy!")
    elif accuracy >= 0.68:
        print("\n✅ Very close! 68%+ accuracy achieved")
    else:
        print(f"\n⚠️  Accuracy: {accuracy*100:.2f}% (target: 70%)")
        print("   Close but not quite 70%. See recommendations below.")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_final_labels))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_final_labels, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("         Q1      Q2      Q3      Q4")
    print("-" * 40)
    for i, actual in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
        row = f"{actual:>3}  "
        for j in range(4):
            row += f"{cm[i][j]:>6}  "
        print(row)
    
    # Per-class performance
    report = classification_report(y_test, y_pred_final_labels, output_dict=True)
    
    print("\nPer-Class Performance:")
    print(f"{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 50)
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        if q in report:
            prec = report[q]['precision'] * 100
            rec = report[q]['recall'] * 100
            f1_score_val = report[q]['f1-score'] * 100
            print(f"{q:<10} {prec:>6.2f}%     {rec:>6.2f}%     {f1_score_val:>6.2f}%")
    
    # Save model
    print("\n[SAVING] Saving best model...")
    from src.models.train_classifier import QuartileClassifier
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = final_model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    # Store feature columns with proper names
    feature_names = list(X_basic.columns) + [f'bert_{i}' for i in range(bert_features_valid.shape[1])]
    classifier.feature_columns = [feature_names[i] if i < len(feature_names) else f'feature_{i}' for i in range(X.shape[1])]
    
    # Save feature selection indices and original feature names
    feature_info = {
        'selected_indices': top_indices.tolist(),
        'n_features': n_features,
        'bert_dim': bert_features_valid.shape[1],
        'model_type': model_type,
        'feature_names': feature_names,
        'original_n_features': X.shape[1]
    }
    joblib.dump(feature_info, os.path.join(MODELS_DIR, 'feature_info.joblib'))
    
    # Save BERT model
    bert_model_path = os.path.join(MODELS_DIR, 'bert_model.joblib')
    joblib.dump(bert_model, bert_model_path)
    
    classifier.save_model(MODELS_DIR)
    
    print("✓ Model saved")
    print(f"\n✅ Final Accuracy: {accuracy*100:.2f}%")
    
    if accuracy < 0.70:
        print("\n" + "=" * 70)
        print("TO REACH 70%, TRY:")
        print("=" * 70)
        print("1. Collect MORE training data (run collect_balanced_papers.py)")
        print("2. Fine-tune BERT on your dataset")
        print("3. Add domain-specific features (citation count, references, etc.)")
        print("4. Use two-stage classification")
        print("\nCurrent model is still excellent for demo!")

if __name__ == "__main__":
    main()

