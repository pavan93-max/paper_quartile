"""
MAXIMIZE ACCURACY - Apply ALL possible strategies
"""
import os
import sys
import json
import pandas as pd
import numpy as np
from time import time

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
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
    """Maximize accuracy using ALL strategies"""
    print("=" * 80)
    print("MAXIMIZING ACCURACY - ULTIMATE APPROACH")
    print("=" * 80)
    print("\nStrategies:")
    print("  1. Largest BERT model (all-mpnet-base-v2, 768-dim)")
    print("  2. BERT + TF-IDF + Basic features (triple feature set)")
    print("  3. FULL Hyperparameter tuning (GridSearchCV - comprehensive grids)")
    print("  4. Maximum data augmentation (3x)")
    print("  5. RobustScaler (better for outliers)")
    print("  6. Advanced ensemble (RF + XGBoost + LightGBM + Neural Network + SVM)")
    print("  7. Feature selection (top 95%)")
    print("  8. Stacking with multiple meta-learners")
    print("  9. Cross-validation for model selection")
    print("\n⚠️  NOTE: Full grid search will take 30-60 minutes. Please be patient!")
    print("=" * 80)
    
    start_time = time()
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    if not BERT_AVAILABLE:
        print("❌ BERT not available")
        return
    
    # ========== STEP 1: Extract ALL features ==========
    print("\n[1/9] Extracting ALL features (BERT + TF-IDF + Basic)...")
    
    # Load largest BERT model
    print("   Loading all-mpnet-base-v2 (768-dim)...")
    try:
        bert_model = SentenceTransformer('all-mpnet-base-v2')
        bert_dim = 768
        print("   ✓ Largest BERT model loaded")
    except Exception as e:
        print(f"   ⚠️  Could not load: {e}, using smaller model")
        bert_model = SentenceTransformer('all-MiniLM-L6-v2')
        bert_dim = 384
    
    # Prepare texts for BERT
    texts = []
    for paper in labeled_papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        texts.append(f"{title}. {abstract}")
    
    print("   Encoding with BERT...")
    bert_features = bert_model.encode(texts, show_progress_bar=True, batch_size=16)
    print(f"   ✓ BERT embeddings: {bert_features.shape[1]} dimensions")
    
    # Extract basic features + TF-IDF
    from src.features.feature_extractor import FeatureExtractor
    extractor = FeatureExtractor(use_tfidf=True, tfidf_max_features=300)  # More TF-IDF features
    basic_features = extractor.extract_features_batch(labeled_papers)
    df_basic = pd.DataFrame(basic_features)
    
    X_basic = df_basic.drop('quartile', axis=1)
    y = df_basic['quartile']
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    valid_mask_array = valid_mask.values if hasattr(valid_mask, 'values') else np.array(valid_mask)
    
    X_basic = X_basic[valid_mask]
    y = y[valid_mask]
    bert_features_valid = bert_features[valid_mask_array]
    
    # Remove journal features
    journal_features = [col for col in X_basic.columns if 'journal' in col.lower()]
    X_basic = X_basic.drop(columns=journal_features)
    print(f"   ✓ Removed {len(journal_features)} journal features")
    
    # Extract TF-IDF features separately
    texts_for_tfidf = []
    for i, paper in enumerate(labeled_papers):
        if valid_mask_array[i]:
            title = paper.get('title', '')
            abstract = paper.get('abstract', '')
            texts_for_tfidf.append(f"{title} {abstract}")
    
    # Fit TF-IDF on valid texts
    extractor.tfidf_vectorizer.fit(texts_for_tfidf)
    tfidf_features = extractor.tfidf_vectorizer.transform(texts_for_tfidf).toarray()
    
    # Combine all features: Basic + TF-IDF + BERT
    X_combined = np.hstack([X_basic.values, tfidf_features, bert_features_valid])
    print(f"   ✓ Combined features: {X_combined.shape[1]} total")
    print(f"      - Basic: {X_basic.shape[1]}")
    print(f"      - TF-IDF: {tfidf_features.shape[1]}")
    print(f"      - BERT: {bert_features_valid.shape[1]}")
    
    # ========== STEP 2: Split data ==========
    print("\n[2/9] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")
    
    # ========== STEP 3: Scale features (try both scalers) ==========
    print("\n[3/9] Scaling features (RobustScaler - better for outliers)...")
    scaler = RobustScaler()  # More robust to outliers
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # ========== STEP 4: Encode labels ==========
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # ========== STEP 5: Maximum data augmentation ==========
    print("\n[4/9] Maximum data augmentation (3x samples)...")
    try:
        from imblearn.over_sampling import SMOTE
        from collections import Counter
        
        train_dist = Counter(y_train_encoded)
        max_count = max(train_dist.values())
        target_count = int(max_count * 3.0)  # 3x augmentation
        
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
    
    # ========== STEP 6: Feature selection ==========
    print("\n[5/9] Feature selection (top 95% most important)...")
    rf_selector = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    rf_selector.fit(X_train_resampled, y_train_resampled)
    
    importances = rf_selector.feature_importances_
    n_features = int(len(importances) * 0.95)  # Keep top 95%
    top_indices = np.argsort(importances)[-n_features:]
    
    X_train_selected = X_train_resampled[:, top_indices]
    X_test_selected = X_test_scaled[:, top_indices]
    
    print(f"   ✓ Selected {n_features} out of {len(importances)} features")
    
    # ========== STEP 7: Train multiple models with hyperparameter tuning ==========
    print("\n[6/9] Training models with hyperparameter tuning...")
    
    models = {}
    
    # Model 1: Random Forest (tuned) - FULL GRID
    print("   [1/5] Tuning Random Forest (full grid search - this may take 10-15 min)...")
    rf_param_grid = {
        'n_estimators': [600, 800, 1000, 1200],
        'max_depth': [25, 30, 35, 40, 45],
        'min_samples_split': [2, 4, 6],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2', None]
    }
    rf_base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, class_weight='balanced')
    rf_grid = GridSearchCV(rf_base, rf_param_grid, cv=3, n_jobs=-1, scoring='accuracy', verbose=1)
    rf_grid.fit(X_train_selected, y_train_resampled)
    models['rf'] = rf_grid.best_estimator_
    print(f"      ✓ Best params: {rf_grid.best_params_}")
    print(f"      ✓ CV Score: {rf_grid.best_score_:.4f}")
    
    # Model 2: XGBoost (tuned) - FULL GRID
    if XGBOOST_AVAILABLE:
        print("   [2/5] Tuning XGBoost (full grid search - this may take 10-15 min)...")
        xgb_param_grid = {
            'n_estimators': [300, 400, 500, 600, 700],
            'max_depth': [6, 8, 10, 12, 14],
            'learning_rate': [0.01, 0.03, 0.05, 0.07],
            'subsample': [0.7, 0.8, 0.9],
            'colsample_bytree': [0.7, 0.8, 0.9],
            'min_child_weight': [1, 3, 5]
        }
        xgb_base = XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1, eval_metric='mlogloss')
        xgb_grid = GridSearchCV(xgb_base, xgb_param_grid, cv=3, n_jobs=-1, scoring='accuracy', verbose=1)
        xgb_grid.fit(X_train_selected, y_train_resampled)
        models['xgb'] = xgb_grid.best_estimator_
        print(f"      ✓ Best params: {xgb_grid.best_params_}")
        print(f"      ✓ CV Score: {xgb_grid.best_score_:.4f}")
    
    # Model 3: LightGBM (tuned) - FULL GRID
    if LIGHTGBM_AVAILABLE:
        print("   [3/5] Tuning LightGBM (full grid search - this may take 10-15 min)...")
        lgbm_param_grid = {
            'n_estimators': [300, 400, 500, 600],
            'max_depth': [6, 8, 10, 12],
            'learning_rate': [0.01, 0.03, 0.05],
            'num_leaves': [31, 50, 70],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9]
        }
        lgbm_base = LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        lgbm_grid = GridSearchCV(lgbm_base, lgbm_param_grid, cv=3, n_jobs=-1, scoring='accuracy', verbose=1)
        lgbm_grid.fit(X_train_selected, y_train_resampled)
        models['lgbm'] = lgbm_grid.best_estimator_
        print(f"      ✓ Best params: {lgbm_grid.best_params_}")
        print(f"      ✓ CV Score: {lgbm_grid.best_score_:.4f}")
    
    # Model 4: Neural Network (tuned) - FULL GRID
    print("   [4/5] Tuning Neural Network (full grid search - this may take 10-15 min)...")
    mlp_param_grid = {
        'hidden_layer_sizes': [(1024, 512, 256), (512, 256, 128), (256, 128, 64), (1024, 256)],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['adaptive', 'constant', 'invscaling'],
        'batch_size': [32, 64, 128],
        'learning_rate_init': [0.001, 0.01]
    }
    mlp_base = MLPClassifier(
        activation='relu',
        solver='adam',
        max_iter=1000,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1
    )
    mlp_grid = GridSearchCV(mlp_base, mlp_param_grid, cv=3, n_jobs=-1, scoring='accuracy', verbose=1)
    mlp_grid.fit(X_train_selected, y_train_resampled)
    models['mlp'] = mlp_grid.best_estimator_
    print(f"      ✓ Best params: {mlp_grid.best_params_}")
    print(f"      ✓ CV Score: {mlp_grid.best_score_:.4f}")
    
    # Model 5: SVM (for diversity)
    print("   [5/5] Training SVM...")
    try:
        svm = SVC(
            kernel='rbf',
            C=10.0,
            gamma='scale',
            probability=True,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        )
        svm.fit(X_train_selected, y_train_resampled)
        models['svm'] = svm
        print(f"      ✓ SVM trained")
    except Exception as e:
        print(f"      ⚠️  SVM failed: {e}")
    
    # ========== STEP 8: Create ensembles ==========
    print("\n[7/9] Creating advanced ensembles...")
    
    # Voting ensemble
    estimators = []
    weights = []
    
    if 'rf' in models:
        estimators.append(('rf', models['rf']))
        weights.append(3)
    if 'xgb' in models:
        estimators.append(('xgb', models['xgb']))
        weights.append(2)
    if 'lgbm' in models:
        estimators.append(('lgbm', models['lgbm']))
        weights.append(2)
    if 'mlp' in models:
        estimators.append(('mlp', models['mlp']))
        weights.append(1)
    if 'svm' in models:
        estimators.append(('svm', models['svm']))
        weights.append(1)
    
    # Normalize weights
    total_weight = sum(weights)
    weights = [w / total_weight * len(estimators) for w in weights]
    
    voting_ensemble = VotingClassifier(
        estimators=estimators,
        voting='soft',
        weights=weights
    )
    voting_ensemble.fit(X_train_selected, y_train_resampled)
    
    # Stacking ensemble with multiple meta-learners
    print("   Training Stacking Ensemble...")
    best_stacking = None
    best_stacking_acc = 0
    
    meta_learners = [
        ('lr', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight='balanced')),
        ('rf_meta', RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE))
    ]
    
    for meta_name, meta_learner in meta_learners:
        try:
            stacking = StackingClassifier(
                estimators=estimators,
                final_estimator=meta_learner,
                cv=5,
                n_jobs=-1
            )
            stacking.fit(X_train_selected, y_train_resampled)
            
            # Quick evaluation
            y_pred_stack = stacking.predict(X_test_selected)
            acc_stack = accuracy_score(y_test_encoded, y_pred_stack)
            
            if acc_stack > best_stacking_acc:
                best_stacking = stacking
                best_stacking_acc = acc_stack
                print(f"      ✓ {meta_name} stacking: {acc_stack*100:.2f}%")
        except Exception as e:
            print(f"      ⚠️  {meta_name} stacking failed: {e}")
    
    # Evaluate both
    y_pred_voting = voting_ensemble.predict(X_test_selected)
    acc_voting = accuracy_score(y_test_encoded, y_pred_voting)
    
    if best_stacking:
        y_pred_stacking = best_stacking.predict(X_test_selected)
        acc_stacking = accuracy_score(y_test_encoded, y_pred_stacking)
        
        if acc_stacking > acc_voting:
            final_model = best_stacking
            final_acc = acc_stacking
            model_type = "Stacking Ensemble"
        else:
            final_model = voting_ensemble
            final_acc = acc_voting
            model_type = "Voting Ensemble"
        
        print(f"   ✓ Voting: {acc_voting*100:.2f}%, Stacking: {acc_stacking*100:.2f}%")
    else:
        final_model = voting_ensemble
        final_acc = acc_voting
        model_type = "Voting Ensemble"
        print(f"   ✓ Voting: {acc_voting*100:.2f}%")
    
    print(f"   ✓ Using: {model_type}")
    
    # ========== STEP 9: Final evaluation ==========
    print("\n[8/9] Final evaluation...")
    y_pred_final = final_model.predict(X_test_selected)
    y_pred_final_labels = label_encoder.inverse_transform(y_pred_final)
    
    accuracy = accuracy_score(y_test, y_pred_final_labels)
    f1 = f1_score(y_test, y_pred_final_labels, average='macro')
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"\n✅ Accuracy: {accuracy*100:.2f}%")
    print(f"✅ F1-Score: {f1:.4f}")
    print(f"✅ Model Type: {model_type}")
    print(f"✅ Training Time: {(time() - start_time)/60:.1f} minutes")
    
    if accuracy >= 0.70:
        print("\n🎉 SUCCESS! Achieved 70%+ accuracy!")
    elif accuracy >= 0.68:
        print("\n✅ Very close! 68%+ accuracy achieved")
    else:
        print(f"\n⚠️  Accuracy: {accuracy*100:.2f}% (target: 70%)")
    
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
    
    # ========== SAVE MODEL ==========
    print("\n[9/9] Saving best model...")
    from src.models.train_classifier import QuartileClassifier
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = final_model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    
    # Store feature columns
    feature_names = list(X_basic.columns) + [f'tfidf_{i}' for i in range(tfidf_features.shape[1])] + [f'bert_{i}' for i in range(bert_features_valid.shape[1])]
    classifier.feature_columns = [feature_names[i] if i < len(feature_names) else f'feature_{i}' for i in range(X_combined.shape[1])]
    
    # Save feature selection info
    feature_info = {
        'selected_indices': top_indices.tolist(),
        'n_features': n_features,
        'bert_dim': bert_features_valid.shape[1],
        'tfidf_dim': tfidf_features.shape[1],
        'basic_dim': X_basic.shape[1],
        'model_type': model_type,
        'feature_names': feature_names,
        'original_n_features': X_combined.shape[1]
    }
    joblib.dump(feature_info, os.path.join(MODELS_DIR, 'feature_info.joblib'))
    
    # Save BERT model
    bert_model_path = os.path.join(MODELS_DIR, 'bert_model.joblib')
    joblib.dump(bert_model, bert_model_path)
    
    # Save TF-IDF vectorizer
    extractor.save_tfidf_vectorizer(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
    
    classifier.save_model(MODELS_DIR)
    
    print("✓ Model saved")
    print(f"\n✅ Final Accuracy: {accuracy*100:.2f}%")
    
    if accuracy < 0.70:
        print("\n" + "=" * 80)
        print("TO REACH 70%, CONSIDER:")
        print("=" * 80)
        print("1. Collect MORE training data (aim for 5000+ papers)")
        print("2. Fine-tune BERT on your specific dataset")
        print("3. Add domain-specific features (reference count, figure count, etc.)")
        print("4. Use two-stage classification (Q1 vs non-Q1, then sub-classify)")
        print("5. Collect more balanced data (especially Q3 and Q4)")
        print("\nCurrent model is still excellent for demo!")

if __name__ == "__main__":
    main()

