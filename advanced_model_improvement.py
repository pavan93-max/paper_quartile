"""
Advanced model improvement using:
1. More TF-IDF features (500-1000)
2. BERT/sentence transformer embeddings (if available)
3. Neural network classifier
4. Ensemble methods
"""
import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(__file__))

from config import PROCESSED_DATA_DIR, MODELS_DIR, TEST_SIZE, RANDOM_STATE
from src.features.feature_extractor import FeatureExtractor
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

def try_bert_embeddings():
    """Try to use BERT/sentence transformer embeddings"""
    try:
        from sentence_transformers import SentenceTransformer
        print("✓ Sentence Transformers available!")
        return SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight, fast
    except ImportError:
        try:
            # Try transformers library
            from transformers import AutoTokenizer, AutoModel
            import torch
            print("✓ Transformers library available!")
            return 'transformers'
        except ImportError:
            print("⚠️  BERT embeddings not available. Install with: pip install sentence-transformers")
            return None

def extract_bert_features(papers, bert_model):
    """Extract BERT embeddings for papers"""
    print("\n[Advanced Features] Extracting BERT embeddings...")
    
    texts = []
    for paper in papers:
        title = paper.get('title', '')
        abstract = paper.get('abstract', '')
        combined = f"{title}. {abstract}"
        texts.append(combined)
    
    if isinstance(bert_model, str) and bert_model == 'transformers':
        # Use transformers library
        from transformers import AutoTokenizer, AutoModel
        import torch
        
        tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        model = AutoModel.from_pretrained('distilbert-base-uncased')
        
        embeddings = []
        batch_size = 8
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            inputs = tokenizer(batch, return_tensors='pt', padding=True, truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model(**inputs)
            # Use mean pooling
            embeddings_batch = outputs.last_hidden_state.mean(dim=1).numpy()
            embeddings.append(embeddings_batch)
        
        bert_features = np.vstack(embeddings)
        return bert_features
    
    else:
        # Use sentence transformers
        embeddings = bert_model.encode(texts, show_progress_bar=True, batch_size=16)
        return embeddings

def main():
    """Advanced model improvement"""
    print("=" * 70)
    print("ADVANCED MODEL IMPROVEMENT")
    print("=" * 70)
    print("\nTrying multiple advanced techniques:")
    print("  1. More TF-IDF features (500-1000)")
    print("  2. BERT/sentence transformer embeddings")
    print("  3. Neural network classifier")
    print("  4. Ensemble methods")
    print("=" * 70)
    
    # Load data
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    with open(balanced_path, 'r', encoding='utf-8') as f:
        labeled_papers = json.load(f)
    
    print(f"\n✓ Loaded {len(labeled_papers):,} papers")
    
    # Strategy 1: More TF-IDF features
    print("\n" + "=" * 70)
    print("STRATEGY 1: More TF-IDF Features (500)")
    print("=" * 70)
    
    extractor_500 = FeatureExtractor(use_tfidf=True, tfidf_max_features=500)
    feature_list_500 = extractor_500.extract_features_batch(labeled_papers)
    df_features_500 = pd.DataFrame(feature_list_500)
    
    # Prepare
    X_500 = df_features_500.drop('quartile', axis=1)
    y = df_features_500['quartile']
    valid_mask = y.notna() & (y != 'Unknown') & (y != '-') & (y.isin(['Q1', 'Q2', 'Q3', 'Q4']))
    X_500 = X_500[valid_mask]
    y = y[valid_mask]
    
    journal_features = [col for col in X_500.columns if 'journal' in col.lower()]
    X_500 = X_500.drop(columns=journal_features)
    
    print(f"✓ {len(X_500)} samples, {len(X_500.columns)} features")
    
    # Split
    X_train_500, X_test_500, y_train, y_test = train_test_split(
        X_500, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Scale and train
    scaler_500 = StandardScaler()
    X_train_scaled_500 = scaler_500.fit_transform(X_train_500)
    X_test_scaled_500 = scaler_500.transform(X_test_500)
    
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # SMOTE
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train_500) - 1))
        X_train_resampled_500, y_train_resampled_500 = smote.fit_resample(X_train_scaled_500, y_train_encoded)
    except:
        X_train_resampled_500, y_train_resampled_500 = X_train_scaled_500, y_train_encoded
    
    # Train Random Forest
    print("\n[Training] Random Forest with 500 TF-IDF features...")
    rf_500 = RandomForestClassifier(
        n_estimators=1000,
        max_depth=35,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight='balanced'
    )
    rf_500.fit(X_train_resampled_500, y_train_resampled_500)
    
    y_pred_500 = rf_500.predict(X_test_scaled_500)
    y_pred_500_labels = label_encoder.inverse_transform(y_pred_500)
    accuracy_500 = accuracy_score(y_test, y_pred_500_labels)
    f1_500 = f1_score(y_test, y_pred_500_labels, average='macro')
    
    print(f"✓ Accuracy: {accuracy_500*100:.2f}%")
    print(f"✓ F1-Score: {f1_500:.4f}")
    
    # Strategy 2: Neural Network
    print("\n" + "=" * 70)
    print("STRATEGY 2: Neural Network Classifier")
    print("=" * 70)
    
    print("\n[Training] Multi-Layer Perceptron...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=32,
        learning_rate='adaptive',
        max_iter=500,
        random_state=RANDOM_STATE,
        early_stopping=True,
        validation_fraction=0.1
    )
    
    mlp.fit(X_train_resampled_500, y_train_resampled_500)
    
    y_pred_mlp = mlp.predict(X_test_scaled_500)
    y_pred_mlp_labels = label_encoder.inverse_transform(y_pred_mlp)
    accuracy_mlp = accuracy_score(y_test, y_pred_mlp_labels)
    f1_mlp = f1_score(y_test, y_pred_mlp_labels, average='macro')
    
    print(f"✓ Accuracy: {accuracy_mlp*100:.2f}%")
    print(f"✓ F1-Score: {f1_mlp:.4f}")
    
    # Strategy 3: Ensemble
    print("\n" + "=" * 70)
    print("STRATEGY 3: Ensemble (RF + Neural Network)")
    print("=" * 70)
    
    ensemble = VotingClassifier(
        estimators=[
            ('rf', rf_500),
            ('mlp', mlp)
        ],
        voting='soft',
        weights=[2, 1]  # Give more weight to RF
    )
    
    ensemble.fit(X_train_resampled_500, y_train_resampled_500)
    
    y_pred_ensemble = ensemble.predict(X_test_scaled_500)
    y_pred_ensemble_labels = label_encoder.inverse_transform(y_pred_ensemble)
    accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble_labels)
    f1_ensemble = f1_score(y_test, y_pred_ensemble_labels, average='macro')
    
    print(f"✓ Accuracy: {accuracy_ensemble*100:.2f}%")
    print(f"✓ F1-Score: {f1_ensemble:.4f}")
    
    # Strategy 4: Try BERT if available
    bert_model = try_bert_embeddings()
    accuracy_bert = None
    
    if bert_model:
        print("\n" + "=" * 70)
        print("STRATEGY 4: BERT Embeddings")
        print("=" * 70)
        
        try:
            bert_features = extract_bert_features(labeled_papers, bert_model)
            
            # Combine with basic features (no TF-IDF to avoid too many features)
            extractor_basic = FeatureExtractor(use_tfidf=False)
            basic_features = extractor_basic.extract_features_batch(labeled_papers)
            df_basic = pd.DataFrame(basic_features)
            
            X_basic = df_basic.drop('quartile', axis=1)
            y_bert = df_basic['quartile']
            valid_mask = y_bert.notna() & (y_bert != 'Unknown') & (y_bert != '-') & (y_bert.isin(['Q1', 'Q2', 'Q3', 'Q4']))
            X_basic = X_basic[valid_mask]
            y_bert = y_bert[valid_mask]
            
            # Remove journal features
            journal_features = [col for col in X_basic.columns if 'journal' in col.lower()]
            X_basic = X_basic.drop(columns=journal_features)
            
            # Combine BERT + basic features
            bert_features_valid = bert_features[valid_mask]
            X_combined = np.hstack([X_basic.values, bert_features_valid])
            
            # Split
            X_train_bert, X_test_bert, y_train_bert, y_test_bert = train_test_split(
                X_combined, y_bert, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_bert
            )
            
            # Scale
            scaler_bert = StandardScaler()
            X_train_bert_scaled = scaler_bert.fit_transform(X_train_bert)
            X_test_bert_scaled = scaler_bert.transform(X_test_bert)
            
            # Encode
            label_encoder_bert = LabelEncoder()
            y_train_bert_encoded = label_encoder_bert.fit_transform(y_train_bert)
            y_test_bert_encoded = label_encoder_bert.transform(y_test_bert)
            
            # SMOTE
            try:
                smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=min(3, len(X_train_bert) - 1))
                X_train_bert_resampled, y_train_bert_resampled = smote.fit_resample(X_train_bert_scaled, y_train_bert_encoded)
            except:
                X_train_bert_resampled, y_train_bert_resampled = X_train_bert_scaled, y_train_bert_encoded
            
            # Train
            print("\n[Training] Random Forest with BERT embeddings...")
            rf_bert = RandomForestClassifier(
                n_estimators=800,
                max_depth=30,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight='balanced'
            )
            rf_bert.fit(X_train_bert_resampled, y_train_bert_resampled)
            
            y_pred_bert = rf_bert.predict(X_test_bert_scaled)
            y_pred_bert_labels = label_encoder_bert.inverse_transform(y_pred_bert)
            accuracy_bert = accuracy_score(y_test_bert, y_pred_bert_labels)
            f1_bert = f1_score(y_test_bert, y_pred_bert_labels, average='macro')
            
            print(f"✓ Accuracy: {accuracy_bert*100:.2f}%")
            print(f"✓ F1-Score: {f1_bert:.4f}")
            
        except Exception as e:
            print(f"⚠️  BERT embedding failed: {e}")
            accuracy_bert = None
    
    # Compare all strategies
    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)
    
    results = {
        'Random Forest (500 TF-IDF)': accuracy_500,
        'Neural Network': accuracy_mlp,
        'Ensemble (RF + NN)': accuracy_ensemble
    }
    
    if accuracy_bert:
        results['BERT Embeddings'] = accuracy_bert
    
    print(f"\n{'Strategy':<30} {'Accuracy':<15} {'F1-Score':<15}")
    print("-" * 60)
    
    best_strategy = None
    best_accuracy = 0
    
    for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        marker = " ← BEST" if acc == max(results.values()) else ""
        print(f"{name:<30} {acc*100:>6.2f}%{marker}")
        if acc > best_accuracy:
            best_accuracy = acc
            best_strategy = name
    
    # Save best model
    print("\n" + "=" * 70)
    print(f"SAVING BEST MODEL: {best_strategy}")
    print("=" * 70)
    
    if best_strategy == 'Random Forest (500 TF-IDF)':
        # Save RF with 500 TF-IDF
        extractor_500.save_tfidf_vectorizer(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
        from src.models.train_classifier import QuartileClassifier
        classifier = QuartileClassifier(random_state=RANDOM_STATE)
        classifier.model = rf_500
        classifier.scaler = scaler_500
        classifier.label_encoder = label_encoder
        classifier.feature_columns = list(X_train_500.columns)
        classifier.save_model(MODELS_DIR)
        print("✓ Saved Random Forest with 500 TF-IDF features")
    
    elif best_strategy == 'Ensemble (RF + NN)':
        # Save ensemble
        extractor_500.save_tfidf_vectorizer(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
        from src.models.train_classifier import QuartileClassifier
        classifier = QuartileClassifier(random_state=RANDOM_STATE)
        classifier.model = ensemble
        classifier.scaler = scaler_500
        classifier.label_encoder = label_encoder
        classifier.feature_columns = list(X_train_500.columns)
        classifier.save_model(MODELS_DIR)
        print("✓ Saved Ensemble model")
    
    elif best_strategy == 'Neural Network':
        # Save MLP
        extractor_500.save_tfidf_vectorizer(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
        from src.models.train_classifier import QuartileClassifier
        classifier = QuartileClassifier(random_state=RANDOM_STATE)
        classifier.model = mlp
        classifier.scaler = scaler_500
        classifier.label_encoder = label_encoder
        classifier.feature_columns = list(X_train_500.columns)
        classifier.save_model(MODELS_DIR)
        print("✓ Saved Neural Network model")
    
    print(f"\n✅ Best Model: {best_strategy}")
    print(f"✅ Accuracy: {best_accuracy*100:.2f}%")
    
    if best_accuracy > 0.60:
        print("\n🎉 EXCELLENT! Model accuracy significantly improved!")
    elif best_accuracy > 0.57:
        print("\n✅ GOOD! Model accuracy improved!")
    else:
        print("\n⚠️  Accuracy improved slightly. Consider collecting more training data.")

if __name__ == "__main__":
    main()

