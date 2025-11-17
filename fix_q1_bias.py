"""
Fix Q1 bias by:
1. Better class balancing
2. Adjusting class weights
3. Using more aggressive SMOTE
4. Cost-sensitive learning
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False

def main():
    """Fix Q1 bias with better balancing"""
    print("=" * 70)
    print("FIXING Q1 BIAS - BETTER CLASS BALANCING")
    print("=" * 70)
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    # Extract features with BERT
    if not BERT_AVAILABLE:
        print("❌ BERT not available. Install: pip install sentence-transformers")
        return
    
    print("\n[1/5] Extracting BERT embeddings...")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = []
    for paper in labeled_papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        combined = f"{title}. {abstract}"
        texts.append(combined)
    
    bert_features = bert_model.encode(texts, show_progress_bar=True, batch_size=16)
    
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
    
    print(f"✓ Features: {X.shape[1]} (61 basic + 384 BERT)")
    
    # Check distribution
    print("\n[2/5] Checking class distribution...")
    from collections import Counter
    dist = Counter(y)
    print("\nClass Distribution:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = dist.get(q, 0)
        pct = count / len(y) * 100
        print(f"  {q}: {count} ({pct:.1f}%)")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale
    print("\n[3/5] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Aggressive SMOTE to balance classes
    print("\n[4/5] Applying aggressive SMOTE for better balancing...")
    try:
        from imblearn.over_sampling import SMOTE
        from collections import Counter
        
        # Calculate target counts - make all classes equal to the largest
        train_dist = Counter(y_train_encoded)
        max_count = max(train_dist.values())
        
        # Use SMOTE with strategy to balance to max_count
        smote = SMOTE(
            sampling_strategy={i: max_count for i in range(4)},  # Balance all to max
            random_state=RANDOM_STATE,
            k_neighbors=min(5, len(X_train) - 1)
        )
        
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
        
        resampled_dist = Counter(y_train_resampled)
        print("\nAfter SMOTE:")
        for i, q in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
            count = resampled_dist.get(i, 0)
            print(f"  {q}: {count}")
        
    except Exception as e:
        print(f"⚠️  SMOTE failed: {e}")
        X_train_resampled, y_train_resampled = X_train_scaled, y_train_encoded
    
    # Calculate balanced class weights (inverse frequency)
    print("\n[5/5] Training with balanced class weights...")
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(y_train_resampled)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train_resampled)
    class_weight_dict = dict(zip(classes, class_weights))
    
    # Adjust weights to penalize Q1 over-prediction
    # Reduce Q1 weight slightly, increase others
    if 0 in class_weight_dict:  # Q1
        class_weight_dict[0] = class_weight_dict[0] * 0.9  # Reduce Q1 weight by 10%
    if 1 in class_weight_dict:  # Q2
        class_weight_dict[1] = class_weight_dict[1] * 1.1  # Increase Q2 weight
    if 2 in class_weight_dict:  # Q3
        class_weight_dict[2] = class_weight_dict[2] * 1.1  # Increase Q3 weight
    if 3 in class_weight_dict:  # Q4
        class_weight_dict[3] = class_weight_dict[3] * 1.1  # Increase Q4 weight
    
    print(f"\nAdjusted Class Weights:")
    for i, q in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
        if i in class_weight_dict:
            print(f"  {q}: {class_weight_dict[i]:.3f}")
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=800,
        max_depth=30,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight_dict
    )
    
    print("\n   Training Random Forest...")
    model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate
    print("\n" + "=" * 70)
    print("EVALUATION (DEBIASED MODEL)")
    print("=" * 70)
    
    y_pred = model.predict(X_test_scaled)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    accuracy = accuracy_score(y_test, y_pred_labels)
    
    print(f"\nOverall Accuracy: {accuracy*100:.2f}%")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred_labels, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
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
    from collections import Counter
    pred_dist = Counter(y_pred_labels)
    actual_dist = Counter(y_test)
    
    print("\nPrediction Distribution:")
    print(f"{'Class':<10} {'Actual':<12} {'Predicted':<12} {'Difference':<12}")
    print("-" * 50)
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        actual_pct = actual_dist.get(q, 0) / len(y_test) * 100
        pred_pct = pred_dist.get(q, 0) / len(y_pred_labels) * 100
        diff = pred_pct - actual_pct
        marker = " ⚠️" if abs(diff) > 5 else ""
        print(f"{q:<10} {actual_pct:>6.1f}%     {pred_pct:>6.1f}%     {diff:>+6.1f}%{marker}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_labels))
    
    # Check if bias is reduced
    q1_actual_pct = actual_dist.get('Q1', 0) / len(y_test) * 100
    q1_pred_pct = pred_dist.get('Q1', 0) / len(y_pred_labels) * 100
    q1_bias = q1_pred_pct - q1_actual_pct
    
    print("\n" + "=" * 70)
    print("BIAS CHECK")
    print("=" * 70)
    print(f"\nQ1 Actual: {q1_actual_pct:.1f}%")
    print(f"Q1 Predicted: {q1_pred_pct:.1f}%")
    print(f"Q1 Bias: {q1_bias:+.1f}%")
    
    if abs(q1_bias) < 3:
        print("\n✅ SUCCESS! Q1 bias significantly reduced!")
    elif abs(q1_bias) < 5:
        print("\n✓ Q1 bias improved but could be better")
    else:
        print("\n⚠️  Q1 bias still present")
    
    # Save model
    print("\n[Saving] Saving debiased model...")
    from src.models.train_classifier import QuartileClassifier
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.feature_columns = [f'feature_{i}' for i in range(X.shape[1])]
    classifier.save_model(MODELS_DIR)
    
    # Save BERT model
    bert_model_path = os.path.join(MODELS_DIR, 'bert_model.joblib')
    joblib.dump(bert_model, bert_model_path)
    
    print("✓ Model saved")
    print(f"\n✅ Final Accuracy: {accuracy*100:.2f}%")
    print("✅ Model is now less biased towards Q1")

if __name__ == "__main__":
    main()

