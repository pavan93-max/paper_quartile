"""
Extract features from research papers for classification
"""
import re
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

class FeatureExtractor:
    """Extract features from research papers"""
    
    def __init__(self, use_tfidf: bool = True, tfidf_max_features: int = 100, tfidf_path: Optional[str] = None):
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()
        
        self.use_tfidf = use_tfidf
        self.tfidf_vectorizer = None
        self.tfidf_max_features = tfidf_max_features
        
        # Initialize or load TF-IDF vectorizer
        if use_tfidf:
            if tfidf_path and os.path.exists(tfidf_path):
                # Load existing vectorizer
                self.tfidf_vectorizer = joblib.load(tfidf_path)
                self.tfidf_max_features = len(self.tfidf_vectorizer.get_feature_names_out()) if hasattr(self.tfidf_vectorizer, 'get_feature_names_out') else tfidf_max_features
            else:
                # Create new vectorizer
                self.tfidf_vectorizer = TfidfVectorizer(
                    max_features=tfidf_max_features,
                    ngram_range=(1, 2),  # Unigrams and bigrams
                    min_df=2,  # Ignore terms that appear in less than 2 documents
                    max_df=0.95,  # Ignore terms that appear in more than 95% of documents
                    stop_words='english',
                    lowercase=True,
                    strip_accents='unicode'
                )
    
    def extract_text_features(self, text: str) -> Dict:
        """Extract basic text features"""
        if not text or pd.isna(text):
            text = ""
        
        text = str(text)
        
        # Word count
        words = word_tokenize(text.lower())
        word_count = len(words)
        
        # Character count
        char_count = len(text)
        
        # Sentence count
        sentences = sent_tokenize(text)
        sentence_count = len(sentences)
        
        # Average word length
        avg_word_length = np.mean([len(w) for w in words]) if words else 0
        
        # Average sentence length
        avg_sentence_length = np.mean([len(s.split()) for s in sentences]) if sentences else 0
        
        # Stop word ratio
        stop_word_count = sum(1 for w in words if w.lower() in self.stop_words)
        stop_word_ratio = stop_word_count / word_count if word_count > 0 else 0
        
        # Unique word ratio
        unique_words = len(set(words))
        unique_word_ratio = unique_words / word_count if word_count > 0 else 0
        
        # Punctuation count
        punctuation_count = len(re.findall(r'[^\w\s]', text))
        
        # Number count
        number_count = len(re.findall(r'\d+', text))
        
        # Uppercase ratio
        uppercase_count = sum(1 for c in text if c.isupper())
        uppercase_ratio = uppercase_count / char_count if char_count > 0 else 0
        
        # Research quality indicators (more predictive features)
        # Technical/academic terminology
        technical_terms = ['algorithm', 'method', 'approach', 'framework', 'model', 'system',
                          'analysis', 'evaluation', 'experiment', 'result', 'performance',
                          'propose', 'introduce', 'develop', 'implement', 'evaluate']
        technical_count = sum(1 for term in technical_terms if term in text.lower())
        technical_ratio = technical_count / word_count if word_count > 0 else 0
        
        # Citation indicators (suggests thorough research)
        citation_patterns = r'\d+\)|\[?\d+\]?|et al\.|references|cited'
        citation_count = len(re.findall(citation_patterns, text.lower()))
        
        # Methodology keywords (indicates rigorous research)
        method_keywords = ['dataset', 'baseline', 'benchmark', 'comparison', 'state-of-the-art',
                          'sota', 'accuracy', 'precision', 'recall', 'f1-score', 'metric']
        method_count = sum(1 for kw in method_keywords if kw in text.lower())
        
        # Complexity indicators (longer, more complex = potentially higher quality)
        avg_syllables_per_word = np.mean([self._count_syllables(w) for w in words[:100]]) if words else 0  # Limit for performance
        complex_word_ratio = sum(1 for w in words if len(w) > 6) / word_count if word_count > 0 else 0
        
        return {
            'word_count': word_count,
            'char_count': char_count,
            'sentence_count': sentence_count,
            'avg_word_length': avg_word_length,
            'avg_sentence_length': avg_sentence_length,
            'stop_word_ratio': stop_word_ratio,
            'unique_word_ratio': unique_word_ratio,
            'punctuation_count': punctuation_count,
            'number_count': number_count,
            'uppercase_ratio': uppercase_ratio,
            # New quality indicators
            'technical_term_ratio': technical_ratio,
            'citation_count': citation_count,
            'methodology_count': method_count,
            'avg_syllables_per_word': avg_syllables_per_word,
            'complex_word_ratio': complex_word_ratio,
        }
    
    def _count_syllables(self, word: str) -> int:
        """Simple syllable counter"""
        word = word.lower()
        if len(word) <= 3:
            return 1
        vowels = 'aeiouy'
        count = 0
        prev_was_vowel = False
        for char in word:
            is_vowel = char in vowels
            if is_vowel and not prev_was_vowel:
                count += 1
            prev_was_vowel = is_vowel
        if word.endswith('e'):
            count -= 1
        return max(1, count)
    
    def extract_title_features(self, title: str) -> Dict:
        """Extract features from paper title"""
        if not title:
            title = ""
        
        title = str(title)
        features = self.extract_text_features(title)
        
        # Title-specific features
        features['title_length'] = len(title)
        features['title_word_count'] = len(title.split())
        
        # Check for common patterns
        features['has_colon'] = ':' in title
        features['has_question'] = '?' in title
        features['has_exclamation'] = '!' in title
        
        return features
    
    def extract_abstract_features(self, abstract: str) -> Dict:
        """Extract features from abstract"""
        if not abstract:
            abstract = ""
        
        abstract = str(abstract)
        features = self.extract_text_features(abstract)
        
        # Abstract-specific features
        features['abstract_length'] = len(abstract)
        features['abstract_word_count'] = len(abstract.split())
        
        # Check for common sections
        features['has_background'] = any(word in abstract.lower() for word in ['background', 'introduction'])
        features['has_method'] = any(word in abstract.lower() for word in ['method', 'approach', 'algorithm'])
        features['has_result'] = any(word in abstract.lower() for word in ['result', 'finding', 'outcome'])
        features['has_conclusion'] = any(word in abstract.lower() for word in ['conclusion', 'summary', 'discussion'])
        
        return features
    
    def extract_metadata_features(self, paper: Dict) -> Dict:
        """Extract features from paper metadata"""
        features = {}
        
        # Author count
        authors = paper.get('authors', [])
        features['author_count'] = len(authors) if authors else 0
        
        # Journal features (if available)
        sjr_score = 0.0
        h_index = 0
        
        # Check if journal info is already in paper
        if 'sjr_score' in paper and paper['sjr_score']:
            sjr_score = float(paper['sjr_score'])
        if 'h_index' in paper and paper['h_index']:
            h_index = int(paper['h_index'])
        
        # If not found, try to match journal from journal name
        journal_matched = False
        if sjr_score == 0.0 and h_index == 0:
            journal_name = paper.get('journal') or paper.get('journal_ref')
            if journal_name:
                # Try to find journal in database
                try:
                    from config import JOURNAL_DB_PATH
                    from src.data_processing.journal_parser import JournalQuartileParser
                    
                    parser = JournalQuartileParser("")
                    journal_db = parser.load_db(JOURNAL_DB_PATH)
                    journal_info = parser.find_journal_by_title(journal_name, journal_db)
                    
                    if journal_info:
                        sjr_score = float(journal_info.get('sjr_score', 0))
                        h_index = int(journal_info.get('h_index', 0))
                        journal_matched = True
                except:
                    pass  # If matching fails, use defaults
            
            # NOTE: Removed fallback journal matching for unpublished papers
            # The goal is to predict quartile WITHOUT journal info, so we don't infer journals
        
        features['journal_sjr_score'] = sjr_score
        features['journal_h_index'] = h_index
        features['journal_matched'] = 1 if journal_matched or (sjr_score > 0 or h_index > 0) else 0
        
        # Source
        source = paper.get('source', 'unknown')
        features['source_arxiv'] = 1 if source == 'arxiv' else 0
        features['source_pubmed'] = 1 if source == 'pubmed' else 0
        features['source_crossref'] = 1 if source == 'crossref' else 0
        
        # Has DOI
        features['has_doi'] = 1 if paper.get('doi') else 0
        
        return features
    
    def extract_all_features(self, paper: Dict, fit_tfidf: bool = False, texts_for_fitting: Optional[List[str]] = None) -> Dict:
        """Extract all features from a paper"""
        features = {}
        
        # Title features
        title = paper.get('title', '')
        title_features = self.extract_title_features(title)
        for key, value in title_features.items():
            features[f'title_{key}'] = value
        
        # Abstract features
        abstract = paper.get('abstract', '')
        abstract_features = self.extract_abstract_features(abstract)
        for key, value in abstract_features.items():
            features[f'abstract_{key}'] = value
        
        # Metadata features
        metadata_features = self.extract_metadata_features(paper)
        features.update(metadata_features)
        
        # Combined text features (title + abstract)
        combined_text = f"{title} {abstract}"
        combined_features = self.extract_text_features(combined_text)
        for key, value in combined_features.items():
            features[f'combined_{key}'] = value
        
        # Add TF-IDF embeddings if enabled
        if self.use_tfidf and self.tfidf_vectorizer is not None:
            # Fit TF-IDF if needed (during training)
            if fit_tfidf and texts_for_fitting is not None:
                self.tfidf_vectorizer.fit(texts_for_fitting)
            
            # Transform the combined text
            if combined_text.strip():
                try:
                    tfidf_features = self.tfidf_vectorizer.transform([combined_text]).toarray()[0]
                    # Add TF-IDF features
                    for i, tfidf_val in enumerate(tfidf_features):
                        features[f'tfidf_{i}'] = float(tfidf_val)
                except:
                    # If vectorizer not fitted yet, add zeros
                    for i in range(self.tfidf_max_features):
                        features[f'tfidf_{i}'] = 0.0
            else:
                # Empty text - add zeros
                for i in range(self.tfidf_max_features):
                    features[f'tfidf_{i}'] = 0.0
        
        return features
    
    def extract_features_batch(self, papers: List[Dict]) -> List[Dict]:
        """Extract features for a batch of papers"""
        feature_list = []
        
        # Prepare texts for TF-IDF fitting
        if self.use_tfidf and self.tfidf_vectorizer is not None:
            texts = []
            for paper in papers:
                title = paper.get('title', '')
                abstract = paper.get('abstract', '')
                combined_text = f"{title} {abstract}"
                texts.append(combined_text)
            
            # Fit TF-IDF on all texts
            if texts:
                self.tfidf_vectorizer.fit(texts)
        
        # Extract features for each paper
        for paper in papers:
            features = self.extract_all_features(paper, fit_tfidf=False)
            # Add quartile label if available
            if 'quartile' in paper:
                features['quartile'] = paper['quartile']
            feature_list.append(features)
        
        return feature_list
    
    def save_tfidf_vectorizer(self, path: str):
        """Save TF-IDF vectorizer for later use"""
        if self.tfidf_vectorizer is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            joblib.dump(self.tfidf_vectorizer, path)
    
    def load_tfidf_vectorizer(self, path: str):
        """Load TF-IDF vectorizer"""
        if os.path.exists(path):
            self.tfidf_vectorizer = joblib.load(path)

if __name__ == "__main__":
    import json
    import os
    import pandas as pd
    from config import PROCESSED_DATA_DIR, DATASETS_DIR
    
    # Load labeled papers
    papers_path = f"{PROCESSED_DATA_DIR}/labeled_papers.json"
    
    if not os.path.exists(papers_path):
        print(f"Error: {papers_path} not found. Please run paper_mapper.py first.")
        exit(1)
    
    with open(papers_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
    
    # Extract features
    extractor = FeatureExtractor()
    print(f"Extracting features from {len(papers)} papers...")
    
    feature_list = extractor.extract_features_batch(papers)
    
    # Convert to DataFrame
    df = pd.DataFrame(feature_list)
    
    # Save dataset
    output_path = f"{DATASETS_DIR}/paper_features_dataset.csv"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)
    print(f"\nSaved feature dataset with {len(df)} samples and {len(df.columns)} features to {output_path}")
    print(f"\nFeature columns: {list(df.columns)}")
    print(f"\nQuartile distribution:")
    print(df['quartile'].value_counts())

