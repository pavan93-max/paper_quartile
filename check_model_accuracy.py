"""
Check and display model accuracy and performance metrics
"""
import os
import sys
import pandas as pd

# Add src to path
sys.path.append(os.path.dirname(__file__))

from src.models.train_classifier import QuartileClassifier
from config import DATASETS_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from sklearn.model_selection import train_test_split

def check_model_accuracy():
    """Load model and check accuracy on test set"""
    
    print("=" * 60)
    print("Model Accuracy Check")
    print("=" * 60)
    
    # Check if model exists
    model_path = os.path.join(MODELS_DIR, 'quartile_classifier.joblib')
    if not os.path.exists(model_path):
        print("\n❌ Model not found!")
        print(f"   Expected at: {model_path}")
        print("\n   Please run 'python run_pipeline.py' first to train the model.")
        return
    
    # Check if dataset exists
    dataset_path = os.path.join(DATASETS_DIR, 'paper_features_dataset.csv')
    if not os.path.exists(dataset_path):
        print("\n❌ Dataset not found!")
        print(f"   Expected at: {dataset_path}")
        print("\n   Please run 'python run_pipeline.py' first to create the dataset.")
        return
    
    print("\n✓ Model found")
    print("✓ Dataset found")
    
    # Load dataset
    print("\n[1/4] Loading dataset...")
    df = pd.read_csv(dataset_path)
    print(f"   Loaded {len(df)} samples")
    
    # Load model
    print("\n[2/4] Loading trained model...")
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.load_model(MODELS_DIR)
    print("   Model loaded successfully")
    
    # Prepare features
    print("\n[3/4] Preparing features...")
    X, y = classifier.prepare_features(df)
    print(f"   {len(X)} samples with {len(X.columns)} features")
    
    # Split data (same as training)
    print("\n[4/4] Splitting data and evaluating...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n   Train set: {len(X_train)} samples")
    print(f"   Test set: {len(X_test)} samples")
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE ON TEST SET")
    print("=" * 60)
    
    results = classifier.evaluate(X_test, y_test)
    
    # Additional statistics
    print("\n" + "=" * 60)
    print("ADDITIONAL STATISTICS")
    print("=" * 60)
    
    # Class distribution
    y_test_labels = results['y_true']
    y_pred_labels = results['y_pred']
    
    print("\nTest Set Distribution:")
    test_dist = pd.Series(y_test_labels).value_counts().sort_index()
    for quartile, count in test_dist.items():
        print(f"  {quartile}: {count} papers ({count/len(y_test_labels)*100:.1f}%)")
    
    print("\nPrediction Distribution:")
    pred_dist = pd.Series(y_pred_labels).value_counts().sort_index()
    for quartile, count in pred_dist.items():
        print(f"  {quartile}: {count} papers ({count/len(y_pred_labels)*100:.1f}%)")
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    from sklearn.metrics import accuracy_score
    for quartile in sorted(set(y_test_labels)):
        mask = y_test_labels == quartile
        if mask.sum() > 0:
            class_acc = accuracy_score(y_test_labels[mask], y_pred_labels[mask])
            print(f"  {quartile}: {class_acc:.2%} ({mask.sum()} samples)")
    
    # Confusion matrix details
    print("\n" + "=" * 60)
    print("CONFUSION MATRIX DETAILS")
    print("=" * 60)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_test_labels, y_pred_labels)
    classes = sorted(set(y_test_labels))
    
    print("\nRows = True labels, Columns = Predicted labels")
    print(f"{'':>8}", end="")
    for cls in classes:
        print(f"{cls:>8}", end="")
    print()
    
    for i, cls in enumerate(classes):
        print(f"{cls:>8}", end="")
        for j in range(len(classes)):
            print(f"{cm[i][j]:>8}", end="")
        print(f"  (Total: {cm[i].sum()})")
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Overall Accuracy: {results['accuracy']:.2%}")
    print(f"Test Samples: {len(y_test_labels)}")
    print(f"Classes: {len(classes)} ({', '.join(classes)})")
    
    # Model info
    print("\n" + "=" * 60)
    print("MODEL INFORMATION")
    print("=" * 60)
    print(f"Model Type: {type(classifier.model).__name__}")
    if hasattr(classifier.model, 'n_estimators'):
        print(f"Number of Trees: {classifier.model.n_estimators}")
    if hasattr(classifier.model, 'max_depth'):
        print(f"Max Depth: {classifier.model.max_depth}")
    print(f"Number of Features: {len(classifier.feature_columns)}")
    
    print("\n✓ Accuracy check complete!")

if __name__ == "__main__":
    try:
        check_model_accuracy()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

