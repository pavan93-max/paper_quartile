"""
Hyperparameter tuning for the Quartile Classification Model
Uses GridSearchCV to find the best hyperparameters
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
from src.data_processing.journal_parser import JournalQuartileParser
from src.features.feature_extractor import FeatureExtractor
from src.models.train_classifier import QuartileClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

def main():
    print("=" * 70)
    print("HYPERPARAMETER TUNING FOR QUARTILE CLASSIFIER")
    print("=" * 70)
    
    # Step 1: Load data
    print("\n[Step 1/4] Loading data...")
    balanced_path = os.path.join(PROCESSED_DATA_DIR, "labeled_papers_balanced.json")
    
    if not os.path.exists(balanced_path):
        print(f"❌ Error: {balanced_path} not found!")
        print("   Run 'python train_with_enhanced_csv.py' first to create the dataset.")
        return
    
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"✓ Loaded {len(labeled_papers):,} papers")
    
    # Extract features
    print("\n[Step 2/4] Extracting features...")
    extractor = FeatureExtractor()
    feature_list = extractor.extract_features_batch(labeled_papers)
    df_features = pd.DataFrame(feature_list)
    
    # Prepare features
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    X, y = classifier.prepare_features(df_features, filter_invalid=True)
    
    print(f"✓ Prepared {len(X)} samples with {len(X.columns)} features")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"✓ Train set: {len(X_train)} samples")
    print(f"✓ Test set: {len(X_test)} samples")
    
    # Scale features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE for class balancing
    print("\n[Step 3/4] Applying SMOTE for class balancing...")
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train) - 1))
        X_train_scaled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train.values)
        y_train = pd.Series(y_train_resampled)
        print(f"✓ After SMOTE: {len(X_train_scaled)} samples")
    except ImportError:
        print("⚠️  SMOTE not available, using class weights")
    
    # Calculate class weights
    classes = np.unique(y_train.values if isinstance(y_train, pd.Series) else y_train)
    y_train_values = y_train.values if isinstance(y_train, pd.Series) else y_train
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train_values)
    class_weight_dict = dict(zip(classes, class_weights))
    
    # Define hyperparameter grid
    print("\n[Step 4/4] Starting hyperparameter tuning...")
    print("   This may take 30-60 minutes depending on your system...")
    
    param_grid = {
        'n_estimators': [200, 300, 400, 500],
        'max_depth': [15, 20, 25, 30, None],
        'min_samples_split': [2, 3, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None]
    }
    
    # Create base model
    base_model = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight_dict
    )
    
    # Use GridSearchCV with cross-validation
    print("\n   Running GridSearchCV with 3-fold cross-validation...")
    print("   Testing", sum(len(v) for v in param_grid.values()), "parameter combinations...")
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,  # 3-fold cross-validation
        scoring='f1_macro',  # Use macro F1-score for multi-class
        n_jobs=-1,
        verbose=1
    )
    
    # Fit the grid search
    grid_search.fit(X_train_scaled, y_train)
    
    # Get best parameters
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print("\n" + "=" * 70)
    print("TUNING RESULTS")
    print("=" * 70)
    print(f"\nBest Cross-Validation F1-Score (Macro): {best_score:.4f}")
    print(f"\nBest Hyperparameters:")
    for param, value in sorted(best_params.items()):
        print(f"  {param}: {value}")
    
    # Evaluate on test set
    print("\n" + "=" * 70)
    print("TEST SET EVALUATION")
    print("=" * 70)
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\nTest Set Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Test Set F1-Score (Macro): {f1_macro:.4f}")
    print(f"Test Set F1-Score (Weighted): {f1_weighted:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Compare with current model
    print("\n" + "=" * 70)
    print("COMPARISON WITH CURRENT MODEL")
    print("=" * 70)
    
    # Load current model if exists
    current_model_path = os.path.join(MODELS_DIR, 'quartile_classifier.joblib')
    if os.path.exists(current_model_path):
        print("\nLoading current model for comparison...")
        current_classifier = QuartileClassifier()
        current_classifier.load_model(MODELS_DIR)
        
        current_pred = current_classifier.model.predict(X_test_scaled)
        current_accuracy = accuracy_score(y_test, current_pred)
        current_f1_macro = f1_score(y_test, current_pred, average='macro')
        
        print(f"\nCurrent Model:")
        print(f"  Accuracy: {current_accuracy:.4f} ({current_accuracy*100:.2f}%)")
        print(f"  F1-Score (Macro): {current_f1_macro:.4f}")
        
        print(f"\nTuned Model:")
        print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  F1-Score (Macro): {f1_macro:.4f}")
        
        improvement = accuracy - current_accuracy
        if improvement > 0:
            print(f"\n✓ Improvement: +{improvement:.4f} ({improvement*100:.2f}%)")
        elif improvement < 0:
            print(f"\n⚠️  Decrease: {improvement:.4f} ({improvement*100:.2f}%)")
        else:
            print(f"\n→ No change in accuracy")
    
    # Save best model
    print("\n" + "=" * 70)
    print("SAVING BEST MODEL")
    print("=" * 70)
    
    # Create tuned classifier with best parameters
    tuned_classifier = QuartileClassifier(random_state=RANDOM_STATE)
    tuned_classifier.scaler = scaler
    tuned_classifier.model = best_model
    tuned_classifier.label_encoder = classifier.label_encoder
    tuned_classifier.feature_columns = classifier.feature_columns
    
    # Save to a new location first
    tuned_model_dir = os.path.join(MODELS_DIR, 'tuned')
    os.makedirs(tuned_model_dir, exist_ok=True)
    tuned_classifier.save_model(tuned_model_dir)
    
    print(f"\n✓ Best model saved to: {tuned_model_dir}")
    print(f"\nTo use the tuned model:")
    print(f"  1. Backup current model: models/quartile_classifier.joblib")
    print(f"  2. Copy tuned model files from {tuned_model_dir} to {MODELS_DIR}")
    print(f"  3. Or modify code to load from {tuned_model_dir}")
    
    # Save best parameters to file
    params_file = os.path.join(MODELS_DIR, 'best_hyperparameters.json')
    with open(params_file, 'w') as f:
        json.dump(best_params, f, indent=2)
    print(f"\n✓ Best hyperparameters saved to: {params_file}")

if __name__ == "__main__":
    main()

