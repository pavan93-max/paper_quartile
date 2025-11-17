"""
Train pipeline using the enhanced merged_journals_from_parquet.csv dataset
"""
import os
import sys
import json
import pandas as pd

sys.path.append(os.path.dirname(__file__))

from config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, DATASETS_DIR, MODELS_DIR,
    TEST_SIZE, RANDOM_STATE
)
from src.data_processing.journal_parser import JournalQuartileParser
from src.data_processing.paper_mapper import PaperJournalMapper
from src.features.feature_extractor import FeatureExtractor
from src.models.train_classifier import QuartileClassifier
from sklearn.model_selection import train_test_split

def main():
    print("=" * 70)
    print("Training Pipeline with Enhanced Journal Database")
    print("=" * 70)
    
    # Step 1: Create journal database from enhanced CSV
    print("\n[Step 1/5] Creating enhanced journal database from CSV...")
    enhanced_csv = "data/sjrdata/merged_journals_from_parquet.csv"
    
    if not os.path.exists(enhanced_csv):
        print(f"❌ Error: {enhanced_csv} not found!")
        return
    
    # Create journal database
    parser = JournalQuartileParser(enhanced_csv)
    journal_db_path = os.path.join(PROCESSED_DATA_DIR, "journal_quartile_db.json")
    
    # Read CSV and build database
    df = pd.read_csv(enhanced_csv, sep=';', encoding='utf-8')
    print(f"   Loaded {len(df):,} journals from enhanced CSV")
    
    journal_db = parser.build_journal_db(df)
    parser.save_db(journal_db, journal_db_path)
    print(f"✓ Enhanced journal database created: {len(journal_db['journals']):,} journals")
    
    # Show quartile distribution
    if 'SJR Best Quartile' in df.columns:
        q_dist = df['SJR Best Quartile'].value_counts()
        print("\n   Quartile Distribution:")
        for q in ['Q1', 'Q2', 'Q3', 'Q4']:
            count = q_dist.get(q, 0)
            if count > 0:
                print(f"     {q}: {count:,} ({count/len(df)*100:.1f}%)")
    
    # Step 2: Load labeled papers (use balanced dataset if available)
    print("\n[Step 2/5] Loading labeled papers...")
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    labeled_path = f"{PROCESSED_DATA_DIR}/labeled_papers.json"
    
    # Prefer balanced dataset if available
    if os.path.exists(balanced_path):
        with open(balanced_path, 'r', encoding='utf-8') as f:
            labeled_only = json.load(f)
        print(f"✓ Loaded {len(labeled_only):,} labeled papers (BALANCED dataset)")
    elif os.path.exists(labeled_path):
        with open(labeled_path, 'r', encoding='utf-8') as f:
            labeled_only = json.load(f)
        print(f"✓ Loaded {len(labeled_only):,} labeled papers")
    else:
        print(f"⚠️  No labeled papers found.")
        print("   Run 'python run_pipeline.py' first to collect and label papers.")
        return
    
    # Show distribution
    q_dist = {}
    for paper in labeled_only:
        q = paper.get('quartile', 'Unknown')
        q_dist[q] = q_dist.get(q, 0) + 1
    
    print("\n   Quartile Distribution:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = q_dist.get(q, 0)
        if count > 0:
            pct = count / len(labeled_only) * 100
            print(f"     {q}: {count} ({pct:.1f}%)")
    
    # Step 3: Extract features
    print("\n[Step 3/5] Extracting features from papers...")
    extractor = FeatureExtractor()
    feature_list = extractor.extract_features_batch(labeled_only)
    
    df_features = pd.DataFrame(feature_list)
    dataset_path = f"{DATASETS_DIR}/paper_features_dataset.csv"
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    df_features.to_csv(dataset_path, index=False)
    print(f"✓ Extracted features for {len(df_features)} papers")
    print(f"   Features: {len(df_features.columns) - 1} (excluding quartile)")
    
    # Step 4: Train model
    print("\n[Step 4/5] Training classification model...")
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    X, y = classifier.prepare_features(df_features, filter_invalid=True)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\n   Train set: {len(X_train)} samples")
    print(f"   Test set: {len(X_test)} samples")
    
    # Train with SMOTE for better class balancing
    classifier.train(X_train, y_train, model_type='random_forest', use_smote=True)
    
    # Step 5: Evaluate and save
    print("\n[Step 5/5] Evaluating model...")
    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)
    results = classifier.evaluate(X_test, y_test)
    
    # Save model
    classifier.save_model(MODELS_DIR)
    
    print("\n" + "=" * 70)
    print("✓ Pipeline completed successfully!")
    print("=" * 70)
    print(f"\nModel Accuracy: {results['accuracy']:.2%}")
    print(f"Total Papers Labeled: {len(labeled_only)}")
    print(f"Enhanced Database: {len(journal_db['journals']):,} journals")
    
    print("\nNext steps:")
    print("  1. Test predictions: python example_usage.py")
    print("  2. Start API: python src/api/prediction_api.py")
    print("  3. Check accuracy: python check_model_accuracy.py")

if __name__ == "__main__":
    main()

