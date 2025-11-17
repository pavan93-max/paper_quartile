"""
Configuration file for Research Paper Quartile Classification System
"""
import os

DATA_DIR = "data"
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = "models"
DATASETS_DIR = os.path.join(DATA_DIR, "datasets")
TFIDF_VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")

SCIMAGO_CSV = "scimagojr 2024 US.csv"
JOURNAL_DB_PATH = os.path.join(PROCESSED_DATA_DIR, "journal_quartile_db.json")

ENHANCED_JOURNAL_DB_PATH = os.path.join(PROCESSED_DATA_DIR, "journal_quartile_db_enhanced.json")

ARXIV_MAX_PAPERS = 1000
PUBMED_MAX_PAPERS = 1000
CROSSREF_MAX_PAPERS = 500

MIN_ABSTRACT_LENGTH = 50
MIN_TITLE_LENGTH = 10

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

API_HOST = "0.0.0.0"
API_PORT = 5000

