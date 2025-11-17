"""
Parse SCImago CSV and create journal-quartile mapping database
"""
import pandas as pd
import json
import os
from typing import Dict, List, Optional
import re

class JournalQuartileParser:
    """Parse SCImago data and create searchable journal-quartile mapping"""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.journal_db = {}
        
    def parse_csv(self) -> pd.DataFrame:
        """Parse SCImago CSV file"""
        print(f"Reading SCImago CSV from {self.csv_path}...")
        df = pd.read_csv(self.csv_path, sep=';', encoding='utf-8')
        print(f"Loaded {len(df)} journals from SCImago data")
        return df
    
    def normalize_issn(self, issn: str) -> List[str]:
        """Normalize ISSN numbers (remove dashes, handle multiple)"""
        if pd.isna(issn) or issn == '':
            return []
        
        # Split by comma if multiple ISSNs
        issns = [i.strip() for i in str(issn).split(',')]
        # Remove dashes and normalize
        normalized = []
        for issn_val in issns:
            # Remove dashes and spaces
            clean = re.sub(r'[-\s]', '', issn_val)
            if len(clean) == 8:  # Valid ISSN format
                normalized.append(clean)
        return normalized
    
    def normalize_title(self, title: str) -> str:
        """Normalize journal title for matching"""
        if pd.isna(title):
            return ""
        # Lowercase, remove special chars, normalize spaces
        normalized = re.sub(r'[^\w\s]', '', str(title).lower())
        normalized = re.sub(r'\s+', ' ', normalized).strip()
        return normalized
    
    def build_journal_db(self, df: pd.DataFrame) -> Dict:
        """Build searchable database from SCImago data"""
        journal_db = {
            'by_issn': {},
            'by_title': {},
            'by_normalized_title': {},
            'journals': []
        }
        
        for _, row in df.iterrows():
            try:
                journal_info = {
                    'title': str(row['Title']) if pd.notna(row['Title']) else '',
                    'normalized_title': self.normalize_title(row['Title'] if pd.notna(row['Title']) else ''),
                    'issn_list': self.normalize_issn(row['Issn'] if pd.notna(row['Issn']) else ''),
                    'quartile': str(row['SJR Best Quartile']) if pd.notna(row['SJR Best Quartile']) else 'Unknown',
                    'sjr_score': float(str(row['SJR']).replace(',', '.')) if pd.notna(row['SJR']) else 0.0,
                    'h_index': int(float(row['H index'])) if pd.notna(row['H index']) else 0,
                    'publisher': str(row['Publisher']) if pd.notna(row['Publisher']) else '',
                    'categories': str(row['Categories']) if pd.notna(row['Categories']) else '',
                    'areas': str(row['Areas']) if pd.notna(row['Areas']) else '',
                    'type': str(row['Type']) if pd.notna(row['Type']) else '',
                }
                
                journal_id = len(journal_db['journals'])
                journal_info['id'] = journal_id
                journal_db['journals'].append(journal_info)
                
                # Index by ISSN
                for issn in journal_info['issn_list']:
                    if issn not in journal_db['by_issn']:
                        journal_db['by_issn'][issn] = []
                    journal_db['by_issn'][issn].append(journal_id)
                
                # Index by exact title
                title_key = journal_info['title'].lower().strip()
                if title_key not in journal_db['by_title']:
                    journal_db['by_title'][title_key] = []
                journal_db['by_title'][title_key].append(journal_id)
                
                # Index by normalized title
                norm_title = journal_info['normalized_title']
                if norm_title and norm_title not in journal_db['by_normalized_title']:
                    journal_db['by_normalized_title'][norm_title] = []
                journal_db['by_normalized_title'][norm_title].append(journal_id)
                
            except (KeyError, ValueError, TypeError) as e:
                print(f"Warning: Error processing row {len(journal_db['journals'])}: {e}")
                continue
        
        print(f"Built database with {len(journal_db['journals'])} journals")
        print(f"  - {len(journal_db['by_issn'])} unique ISSNs")
        print(f"  - {len(journal_db['by_title'])} unique titles")
        
        return journal_db
    
    def find_journal_by_issn(self, issn: str, journal_db: Dict) -> Optional[Dict]:
        """Find journal by ISSN"""
        normalized_issn = re.sub(r'[-\s]', '', str(issn))
        if normalized_issn in journal_db['by_issn']:
            journal_ids = journal_db['by_issn'][normalized_issn]
            if journal_ids:
                return journal_db['journals'][journal_ids[0]]
        return None
    
    def find_journal_by_title(self, title: str, journal_db: Dict) -> Optional[Dict]:
        """Find journal by title (fuzzy matching with improved matching)"""
        if not title or not title.strip():
            return None
        
        # Try exact match first
        title_lower = title.lower().strip()
        if title_lower in journal_db['by_title']:
            journal_ids = journal_db['by_title'][title_lower]
            if journal_ids:
                return journal_db['journals'][journal_ids[0]]
        
        # Try normalized match
        normalized = self.normalize_title(title)
        if normalized and normalized in journal_db['by_normalized_title']:
            journal_ids = journal_db['by_normalized_title'][normalized]
            if journal_ids:
                return journal_db['journals'][journal_ids[0]]
        
        # Try partial match (if normalized title is substantial)
        if len(normalized) >= 5:  # Only if normalized title is meaningful
            for norm_title, journal_ids in journal_db['by_normalized_title'].items():
                if normalized in norm_title or norm_title in normalized:
                    if len(normalized) >= len(norm_title) * 0.5:  # At least 50% match
                        return journal_db['journals'][journal_ids[0]]
        
        # Try word-based matching (for abbreviations like "NAACL")
        title_words = set(normalized.split()) if normalized else set()
        if len(title_words) >= 2:  # At least 2 words
            best_match = None
            best_score = 0
            for journal_info in journal_db['journals']:
                journal_norm = journal_info.get('normalized_title', '')
                if not journal_norm:
                    continue
                journal_words = set(journal_norm.split())
                # Calculate word overlap
                common_words = title_words.intersection(journal_words)
                if common_words:
                    score = len(common_words) / max(len(title_words), len(journal_words))
                    if score > best_score and score >= 0.3:  # At least 30% word overlap
                        best_score = score
                        best_match = journal_info
            
            if best_match:
                return best_match
        
        # Try acronym matching (e.g., "NAACL" might match journals with "North American" in title)
        if len(title_lower) <= 10 and title_lower.isupper():  # Likely an acronym
            title_words = set(title_lower)
            for journal_info in journal_db['journals']:
                journal_title = journal_info.get('title', '').lower()
                # Check if acronym letters appear in journal title
                if all(letter in journal_title for letter in title_lower if letter.isalpha()):
                    # Additional check: see if it's a reasonable match
                    journal_words = set(journal_title.split())
                    if any(word.startswith(title_lower[0]) for word in journal_words):
                        return journal_info
        
        return None
    
    def save_db(self, journal_db: Dict, output_path: str):
        """Save journal database to JSON"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(journal_db, f, indent=2, ensure_ascii=False)
        print(f"Saved journal database to {output_path}")
    
    def load_db(self, db_path: str) -> Dict:
        """Load journal database from JSON"""
        with open(db_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def process(self, output_path: str):
        """Main processing pipeline"""
        df = self.parse_csv()
        journal_db = self.build_journal_db(df)
        self.save_db(journal_db, output_path)
        return journal_db

if __name__ == "__main__":
    import sys
    from config import SCIMAGO_CSV, JOURNAL_DB_PATH
    
    parser = JournalQuartileParser(SCIMAGO_CSV)
    journal_db = parser.process(JOURNAL_DB_PATH)
    
    # Test lookup
    print("\n=== Testing Journal Lookup ===")
    test_issn = "15424863"
    journal = parser.find_journal_by_issn(test_issn, journal_db)
    if journal:
        print(f"Found by ISSN {test_issn}: {journal['title']} - {journal['quartile']}")
    
    test_title = "Cell"
    journal = parser.find_journal_by_title(test_title, journal_db)
    if journal:
        print(f"Found by title '{test_title}': {journal['title']} - {journal['quartile']}")

