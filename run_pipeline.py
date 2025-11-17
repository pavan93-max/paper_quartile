"""
Main pipeline script to build the complete dataset and train the model
"""
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(__file__))

from config import (
    SCIMAGO_CSV, JOURNAL_DB_PATH, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
    DATASETS_DIR, MODELS_DIR, ARXIV_MAX_PAPERS, PUBMED_MAX_PAPERS, CROSSREF_MAX_PAPERS
)

def main():
    print("=" * 60)
    print("Research Paper Quartile Classification Pipeline")
    print("=" * 60)
    
    # Step 1: Parse SCImago data
    print("\n[Step 1/5] Parsing SCImago journal data...")
    from src.data_processing.journal_parser import JournalQuartileParser
    
    if not os.path.exists(SCIMAGO_CSV):
        print(f"Error: {SCIMAGO_CSV} not found!")
        return
    
    parser = JournalQuartileParser(SCIMAGO_CSV)
    journal_db = parser.process(JOURNAL_DB_PATH)
    print("✓ Journal database created")
    
    # Step 2: Collect papers
    print("\n[Step 2/5] Collecting papers from arXiv, PubMed, and CrossRef...")
    from src.data_processing.paper_collector import PaperCollector
    
    collector = PaperCollector()
    
    all_papers = []
    
    # Collect from arXiv
    print("\n  Collecting from arXiv...")
    arxiv_papers = collector.collect_arxiv_papers(max_results=ARXIV_MAX_PAPERS)
    all_papers.extend(arxiv_papers)
    
    # Collect from PubMed
    print("\n  Collecting from PubMed...")
    pubmed_papers = collector.collect_pubmed_papers(max_results=PUBMED_MAX_PAPERS)
    all_papers.extend(pubmed_papers)
    
    # Collect from CrossRef
    print("\n  Collecting from CrossRef...")
    crossref_papers = collector.collect_crossref_papers(max_results=CROSSREF_MAX_PAPERS)
    all_papers.extend(crossref_papers)
    
    # Save collected papers
    papers_path = f"{RAW_DATA_DIR}/collected_papers.json"
    collector.save_papers(all_papers, papers_path)
    print(f"✓ Collected {len(all_papers)} papers")
    
    # Step 3: Map papers to journals
    print("\n[Step 3/5] Mapping papers to journals and assigning quartiles...")
    from src.data_processing.paper_mapper import PaperJournalMapper
    
    mapper = PaperJournalMapper(JOURNAL_DB_PATH)
    labeled_papers = mapper.process_papers(all_papers)
    labeled_only = mapper.filter_labeled_papers(labeled_papers)
    
    # Save to both regular and balanced paths (balanced is preferred)
    labeled_path = f"{PROCESSED_DATA_DIR}/labeled_papers.json"
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    os.makedirs(os.path.dirname(labeled_path), exist_ok=True)
    import json
    with open(labeled_path, 'w', encoding='utf-8') as f:
        json.dump(labeled_only, f, indent=2, ensure_ascii=False)
    # Also save as balanced (will be used by training script)
    with open(balanced_path, 'w', encoding='utf-8') as f:
        json.dump(labeled_only, f, indent=2, ensure_ascii=False)
    print(f"✓ Mapped {len(labeled_only)} papers to journals")
    
    # Step 4: Extract features
    print("\n[Step 4/5] Extracting features from papers...")
    from src.features.feature_extractor import FeatureExtractor
    import pandas as pd
    
    extractor = FeatureExtractor()
    feature_list = extractor.extract_features_batch(labeled_only)
    
    df = pd.DataFrame(feature_list)
    dataset_path = f"{DATASETS_DIR}/paper_features_dataset.csv"
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    df.to_csv(dataset_path, index=False)
    print(f"✓ Extracted features for {len(df)} papers")
    print(f"  Features: {len(df.columns) - 1} (excluding quartile)")
    
    # Step 5: Train model
    print("\n[Step 5/5] Training classification model...")
    from src.models.train_classifier import QuartileClassifier
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE, RANDOM_STATE
    
    classifier = QuartileClassifier(random_state=RANDOM_STATE)
    X, y = classifier.prepare_features(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # Train with improved class balancing
    classifier.train(X_train, y_train, model_type='random_forest', use_smote=False)
    results = classifier.evaluate(X_test, y_test)
    classifier.save_model(MODELS_DIR)
    print("✓ Model trained and saved")
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  1. Review the model performance above")
    print(f"  2. Start the API: python src/api/prediction_api.py")
    print(f"  3. Test predictions using the /predict endpoint")

if __name__ == "__main__":
    main()

