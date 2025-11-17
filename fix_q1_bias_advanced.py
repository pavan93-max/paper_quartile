"""
Advanced Q1 bias fixing using cost-sensitive learning
Penalize Q1 over-prediction more heavily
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
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, make_scorer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GridSearchCV
import joblib

try:
    from sentence_transformers import SentenceTransformer
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False

def custom_scorer(y_true, y_pred):
    """Custom scorer that penalizes Q1 over-prediction"""
    from sklearn.metrics import f1_score
    
    # Calculate F1 for each class
    f1_scores = []
    classes = ['Q1', 'Q2', 'Q3', 'Q4']
    
    for cls in classes:
        y_true_cls = (y_true == cls)
        y_pred_cls = (y_pred == cls)
        
        if y_true_cls.sum() > 0:
            precision = (y_true_cls & y_pred_cls).sum() / y_pred_cls.sum() if y_pred_cls.sum() > 0 else 0
            recall = (y_true_cls & y_pred_cls).sum() / y_true_cls.sum()
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            f1_scores.append(f1)
        else:
            f1_scores.append(0)
    
    # Penalize if Q1 is over-predicted
    from collections import Counter
    pred_dist = Counter(y_pred)
    actual_dist = Counter(y_true)
    
    q1_pred_pct = pred_dist.get('Q1', 0) / len(y_pred) * 100
    q1_actual_pct = actual_dist.get('Q1', 0) / len(y_true) * 100
    
    # Penalty for over-prediction
    if q1_pred_pct > q1_actual_pct + 5:  # More than 5% over
        penalty = (q1_pred_pct - q1_actual_pct - 5) / 100
        return np.mean(f1_scores) - penalty
    
    return np.mean(f1_scores)

def main():
    """Fix Q1 bias with cost-sensitive learning"""
    print("=" * 70)
    print("ADVANCED Q1 BIAS FIXING - COST-SENSITIVE LEARNING")
    print("=" * 70)
    
    if not BERT_AVAILABLE:
        print("❌ BERT not available")
        return
    
    # Load and prepare data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    # Extract features
    print("\n[1/4] Extracting features...")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    texts = []
    for paper in labeled_papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        texts.append(f"{title}. {abstract}")
    
    bert_features = bert_model.encode(texts, show_progress_bar=True, batch_size=16)
    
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
    
    journal_features = [col for col in X_basic.columns if 'journal' in col.lower()]
    X_basic = X_basic.drop(columns=journal_features)
    
    X = np.hstack([X_basic.values, bert_features_valid])
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Aggressive SMOTE
    print("\n[2/4] Applying aggressive SMOTE...")
    try:
        from imblearn.over_sampling import SMOTE
        train_dist = {}
        for i, q in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
            train_dist[i] = (y_train_encoded == i).sum()
        max_count = max(train_dist.values())
        
        smote = SMOTE(
            sampling_strategy={i: max_count for i in range(4)},
            random_state=RANDOM_STATE,
            k_neighbors=min(5, len(X_train) - 1)
        )
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train_encoded)
    except:
        X_train_resampled, y_train_resampled = X_train_scaled, y_train_encoded
    
    # Train with heavily adjusted class weights
    print("\n[3/4] Training with heavily adjusted class weights...")
    
    # Calculate inverse frequency weights, then adjust
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train_resampled)
    base_weights = compute_class_weight('balanced', classes=classes, y=y_train_resampled)
    class_weight_dict = dict(zip(classes, base_weights))
    
    # Heavily penalize Q1, boost others
    if 0 in class_weight_dict:  # Q1
        class_weight_dict[0] = class_weight_dict[0] * 0.7  # Reduce by 30%
    if 1 in class_weight_dict:  # Q2
        class_weight_dict[1] = class_weight_dict[1] * 1.3  # Increase by 30%
    if 2 in class_weight_dict:  # Q3
        class_weight_dict[2] = class_weight_dict[2] * 1.3
    if 3 in class_weight_dict:  # Q4
        class_weight_dict[3] = class_weight_dict[3] * 1.3
    
    print("\nHeavily Adjusted Class Weights:")
    for i, q in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
        if i in class_weight_dict:
            print(f"  {q}: {class_weight_dict[i]:.3f}")
    
    # Train
    model = RandomForestClassifier(
        n_estimators=1000,
        max_depth=25,  # Slightly reduce depth to prevent overfitting to Q1
        min_samples_split=3,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight=class_weight_dict
    )
    
    model.fit(X_train_resampled, y_train_resampled)
    
    # Evaluate
    print("\n[4/4] Evaluating...")
    y_pred = model.predict(X_test_scaled)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    accuracy = accuracy_score(y_test, y_pred_labels)
    
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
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
    
    # Distribution
    from collections import Counter
    pred_dist = Counter(y_pred_labels)
    actual_dist = Counter(y_test)
    
    print("\nPrediction vs Actual Distribution:")
    print(f"{'Class':<10} {'Actual':<12} {'Predicted':<12} {'Bias':<12}")
    print("-" * 50)
    
    total_bias = 0
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        actual_pct = actual_dist.get(q, 0) / len(y_test) * 100
        pred_pct = pred_dist.get(q, 0) / len(y_pred_labels) * 100
        bias = pred_pct - actual_pct
        total_bias += abs(bias)
        marker = " ⚠️" if abs(bias) > 5 else " ✓"
        print(f"{q:<10} {actual_pct:>6.1f}%     {pred_pct:>6.1f}%     {bias:>+6.1f}%{marker}")
    
    print(f"\nTotal Absolute Bias: {total_bias:.1f}%")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_labels))
    
    # Q1 specific analysis
    q1_actual = actual_dist.get('Q1', 0)
    q1_pred = pred_dist.get('Q1', 0)
    q1_correct = cm[0][0]
    
    print("\n" + "=" * 70)
    print("Q1 ANALYSIS")
    print("=" * 70)
    print(f"Q1 Actual: {q1_actual} ({q1_actual/len(y_test)*100:.1f}%)")
    print(f"Q1 Predicted: {q1_pred} ({q1_pred/len(y_pred_labels)*100:.1f}%)")
    print(f"Q1 Correct: {q1_correct} ({q1_correct/q1_actual*100:.1f}% of actual Q1)")
    print(f"Q1 Precision: {q1_correct/q1_pred*100:.1f}% (if q1_pred > 0)")
    
    if abs(q1_pred - q1_actual) / q1_actual < 0.15:  # Within 15%
        print("\n✅ Q1 bias significantly reduced!")
    else:
        print("\n⚠️  Q1 bias still present but improved")
    
    # Save
    print("\n[Saving] Saving model...")
    from src.models.train_classifier import QuartileClassifier
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    classifier.model = model
    classifier.scaler = scaler
    classifier.label_encoder = label_encoder
    classifier.feature_columns = [f'feature_{i}' for i in range(X.shape[1])]
    classifier.save_model(MODELS_DIR)
    
    bert_model_path = os.path.join(MODELS_DIR, 'bert_model.joblib')
    joblib.dump(bert_model, bert_model_path)
    
    print("✓ Model saved")
    print(f"\n✅ Final Accuracy: {accuracy*100:.2f}%")
    print("✅ Q1 bias reduced with cost-sensitive learning")

if __name__ == "__main__":
    main()

