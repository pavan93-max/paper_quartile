"""
Replace current model with the tuned model and verify accuracy
"""
import os
import shutil
import json
import pandas as pd

from config import MODELS_DIR, PROCESSED_DATA_DIR
from src.models.train_classifier import QuartileClassifier
from src.features.feature_extractor import FeatureExtractor
from sklearn.metrics import accuracy_score, classification_report, f1_score

def main():
    print("=" * 70)
    print("SWITCHING TO TUNED MODEL")
    print("=" * 70)
    
    tuned_model_dir = os.path.join(MODELS_DIR, 'tuned')
    if not os.path.exists(tuned_model_dir):
        print(f"❌ Error: Tuned model not found at {tuned_model_dir}")
        print("   Run 'python hyperparameter_tuning.py' first.")
        return
    
    # Backup current model
    print("\n[1/4] Backing up current model...")
    backup_dir = os.path.join(MODELS_DIR, 'backup')
    os.makedirs(backup_dir, exist_ok=True)
    
    model_files = ['quartile_classifier.joblib', 'scaler.joblib', 'label_encoder.joblib', 'feature_columns.txt']
    for file in model_files:
        src = os.path.join(MODELS_DIR, file)
        dst = os.path.join(backup_dir, file)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"   ✓ Backed up: {file}")
    
    # Copy tuned model to main models directory
    print("\n[2/4] Installing tuned model...")
    for file in model_files:
        src = os.path.join(tuned_model_dir, file)
        dst = os.path.join(MODELS_DIR, file)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"   ✓ Installed: {file}")
    
    # Load and test the tuned model
    print("\n[3/4] Testing tuned model...")
    classifier = QuartileClassifier()
    classifier.load_model(MODELS_DIR)
    print("   ✓ Model loaded successfully")
    
    # Load test data
    print("\n[4/4] Evaluating accuracy on test set...")
    balanced_path = os.path.join(PROCESSED_DATA_DIR, "labeled_papers_balanced.json")
    
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    # Extract features
    extractor = FeatureExtractor()
    feature_list = extractor.extract_features_batch(labeled_papers)
    df_features = pd.DataFrame(feature_list)
    
    # Prepare features
    X, y = classifier.prepare_features(df_features, filter_invalid=True)
    
    # Split data (same split as training)
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE, RANDOM_STATE
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Make predictions
    X_test_scaled = classifier.scaler.transform(X_test)
    y_pred = classifier.model.predict(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print("\n" + "=" * 70)
    print("TUNED MODEL ACCURACY")
    print("=" * 70)
    print(f"\nTest Set Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"F1-Score (Macro): {f1_macro:.4f}")
    print(f"F1-Score (Weighted): {f1_weighted:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Load best hyperparameters
    params_file = os.path.join(MODELS_DIR, 'best_hyperparameters.json')
    if os.path.exists(params_file):
        with open(params_file, 'r') as f:
            best_params = json.load(f)
        print("\n" + "=" * 70)
        print("BEST HYPERPARAMETERS")
        print("=" * 70)
        for param, value in sorted(best_params.items()):
            print(f"  {param}: {value}")
    
    print("\n" + "=" * 70)
    print("✓ TUNED MODEL IS NOW ACTIVE")
    print("=" * 70)
    print("\nThe tuned model is now being used for all predictions.")
    print("Previous model backed up to: models/backup/")
    print("\nTest it with: python example_usage.py")

if __name__ == "__main__":
    main()

