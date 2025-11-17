"""
Analyze class balance and check if Q1 accuracy is due to class imbalance
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from src.models.train_classifier import QuartileClassifier
from src.features.feature_extractor import FeatureExtractor
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import joblib

def main():
    """Analyze class balance and model bias"""
    print("=" * 70)
    print("CLASS BALANCE ANALYSIS")
    print("=" * 70)
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    # Check dataset distribution
    print("\n[1] DATASET DISTRIBUTION")
    print("=" * 70)
    
    quartile_counts = {}
    for paper in labeled_papers:
        q = paper.get('quartile', 'Unknown')
        if q in ['Q1', 'Q2', 'Q3', 'Q4']:
            quartile_counts[q] = quartile_counts.get(q, 0) + 1
    
    total = sum(quartile_counts.values())
    print(f"\nTotal Papers: {total}")
    print(f"\nQuartile Distribution:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = quartile_counts.get(q, 0)
        pct = count / total * 100 if total > 0 else 0
        print(f"  {q}: {count} ({pct:.1f}%)")
    
    # Check if balanced
    max_count = max(quartile_counts.values())
    min_count = min(quartile_counts.values())
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print(f"\nImbalance Ratio: {imbalance_ratio:.2f}:1")
    if imbalance_ratio > 2:
        print("⚠️  Dataset is imbalanced!")
    else:
        print("✓ Dataset is relatively balanced")
    
    # Load model and test
    print("\n[2] MODEL PREDICTION ANALYSIS")
    print("=" * 70)
    
    classifier = QuartileClassifier()
    classifier.load_model(MODELS_DIR)
    
    # Extract features with BERT (matching saved model)
    try:
        from sentence_transformers import SentenceTransformer
        bert_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Extract BERT embeddings
        texts = []
        for paper in labeled_papers:
            title = paper.get('title', '')
            abstract = paper.get('abstract', '')
            combined = f"{title}. {abstract}"
            texts.append(combined)
        
        print("\n   Extracting BERT embeddings...")
        bert_features = bert_model.encode(texts, show_progress_bar=False, batch_size=16)
        
        # Extract basic features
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
        
        # Combine BERT + basic
        import numpy as np
        X = np.hstack([X_basic.values, bert_features_valid])
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        # Make predictions
        X_test_scaled = classifier.scaler.transform(X_test)
        y_pred = classifier.model.predict(X_test_scaled)
        y_pred_labels = classifier.label_encoder.inverse_transform(y_pred)
        y_pred_proba = classifier.model.predict_proba(X_test_scaled)
        
        y_pred = y_pred_labels  # Use labels for confusion matrix
        
    except Exception as e:
        print(f"⚠️  Error using BERT: {e}")
        print("   Using basic features only...")
        # Fallback to basic features
        extractor = FeatureExtractor(use_tfidf=False)
        feature_list = extractor.extract_features_batch(labeled_papers)
        df_features = pd.DataFrame(feature_list)
        
        X = df_features.drop('quartile', axis=1)
        y = df_features['quartile']
        valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
        X = X[valid_mask]
        y = y[valid_mask]
        
        journal_features = [col for col in X.columns if 'journal' in col.lower()]
        if journal_features:
            X = X.drop(columns=journal_features)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        X_test_scaled = classifier.scaler.transform(X_test)
        y_pred = classifier.predict(X_test)
        y_pred_proba = classifier.model.predict_proba(X_test_scaled)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    print("\nConfusion Matrix:")
    print("                 Predicted")
    print("         Q1      Q2      Q3      Q4")
    print("-" * 40)
    for i, actual in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
        row = f"{actual:>3}  "
        for j in range(4):
            row += f"{cm[i][j]:>6}  "
        print(row)
    
    # Prediction distribution
    print("\n[3] PREDICTION DISTRIBUTION")
    print("=" * 70)
    
    pred_counts = {}
    for pred in y_pred:
        pred_counts[pred] = pred_counts.get(pred, 0) + 1
    
    actual_counts = {}
    for actual in y_test:
        actual_counts[actual] = actual_counts.get(actual, 0) + 1
    
    print("\nActual Distribution in Test Set:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = actual_counts.get(q, 0)
        pct = count / len(y_test) * 100
        print(f"  {q}: {count} ({pct:.1f}%)")
    
    print("\nPredicted Distribution:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = pred_counts.get(q, 0)
        pct = count / len(y_pred) * 100
        print(f"  {q}: {count} ({pct:.1f}%)")
    
    # Check bias
    print("\n[4] BIAS ANALYSIS")
    print("=" * 70)
    
    q1_actual_pct = actual_counts.get('Q1', 0) / len(y_test) * 100
    q1_pred_pct = pred_counts.get('Q1', 0) / len(y_pred) * 100
    
    print(f"\nQ1 Actual: {q1_actual_pct:.1f}%")
    print(f"Q1 Predicted: {q1_pred_pct:.1f}%")
    
    if q1_pred_pct > q1_actual_pct * 1.2:
        print("⚠️  Model is OVER-predicting Q1 (bias detected)")
    elif q1_pred_pct < q1_actual_pct * 0.8:
        print("⚠️  Model is UNDER-predicting Q1")
    else:
        print("✓ Model prediction distribution matches actual distribution")
    
    # Per-class accuracy
    print("\n[5] PER-CLASS ACCURACY")
    print("=" * 70)
    
    report = classification_report(y_test, y_pred, output_dict=True)
    
    print(f"\n{'Class':<10} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 60)
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        if q in report:
            prec = report[q]['precision']
            rec = report[q]['recall']
            f1 = report[q]['f1-score']
            sup = int(report[q]['support'])
            print(f"{q:<10} {prec*100:>6.2f}%     {rec*100:>6.2f}%     {f1*100:>6.2f}%     {sup:>6}")
    
    # Check if Q1 accuracy is inflated
    print("\n[6] CONCLUSION")
    print("=" * 70)
    
    q1_recall = report['Q1']['recall']
    q1_precision = report['Q1']['precision']
    
    print(f"\nQ1 Recall (True Positive Rate): {q1_recall*100:.1f}%")
    print(f"Q1 Precision: {q1_precision*100:.1f}%")
    
    if q1_recall > 0.85 and q1_precision < 0.75:
        print("\n⚠️  WARNING: High Q1 recall but lower precision suggests:")
        print("   - Model may be predicting Q1 too often")
        print("   - Some Q2/Q3 papers are being misclassified as Q1")
        print("   - This could be due to class imbalance or model bias")
    elif q1_recall > 0.85 and q1_precision > 0.70:
        print("\n✓ Q1 performance is genuinely good:")
        print("   - High recall: Model finds most Q1 papers")
        print("   - Good precision: Most Q1 predictions are correct")
        print("   - This is a genuine strength, not just bias")
    
    # Check confusion matrix for Q1 over-prediction
    q1_row = cm[0]  # Q1 actual row
    q1_correct = q1_row[0]
    q1_total_actual = sum(q1_row)
    q1_predicted_total = sum([cm[i][0] for i in range(4)])  # Q1 predicted column
    
    print(f"\nQ1 Papers: {q1_total_actual} actual, {q1_predicted_total} predicted")
    if q1_predicted_total > q1_total_actual * 1.2:
        print("⚠️  Model predicts Q1 more often than it appears in test set")
        print("   This suggests some bias towards Q1")
    else:
        print("✓ Model prediction frequency matches actual frequency")

if __name__ == "__main__":
    main()

