"""
Map papers to journals and assign quartile labels
"""
import json
import os
import sys
from typing import Dict, List, Optional

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.data_processing.journal_parser import JournalQuartileParser

class PaperJournalMapper:
    """Map papers to journals and assign quartile labels"""
    
    def __init__(self, journal_db_path: str):
        self.parser = JournalQuartileParser("")
        self.journal_db = self.parser.load_db(journal_db_path)
    
    def map_paper_to_journal(self, paper: Dict) -> Optional[Dict]:
        """Map a paper to a journal and return journal info with quartile"""
        journal_info = None
        
        # Try mapping by ISSN first (most reliable)
        if 'issn' in paper and paper['issn']:
            journal_info = self.parser.find_journal_by_issn(paper['issn'], self.journal_db)
        
        # Try mapping by journal name
        if not journal_info:
            journal_name = None
            if 'journal' in paper and paper['journal']:
                journal_name = paper['journal']
            elif 'journal_ref' in paper and paper['journal_ref']:
                journal_name = paper['journal_ref']
            
            if journal_name:
                journal_info = self.parser.find_journal_by_title(journal_name, self.journal_db)
        
        return journal_info
    
    def assign_quartile(self, paper: Dict) -> Optional[str]:
        """Assign quartile label to a paper"""
        journal_info = self.map_paper_to_journal(paper)
        if journal_info:
            return journal_info.get('quartile', None)
        return None
    
    def process_papers(self, papers: List[Dict]) -> List[Dict]:
        """Process papers and add quartile labels"""
        labeled_papers = []
        mapped_count = 0
        
        print(f"Mapping {len(papers)} papers to journals...")
        
        for paper in papers:
            journal_info = self.map_paper_to_journal(paper)
            
            if journal_info:
                paper['journal_mapped'] = journal_info['title']
                paper['quartile'] = journal_info['quartile']
                paper['sjr_score'] = journal_info['sjr_score']
                paper['h_index'] = journal_info['h_index']
                paper['journal_categories'] = journal_info['categories']
                paper['journal_areas'] = journal_info['areas']
                mapped_count += 1
            else:
                paper['quartile'] = None
                paper['journal_mapped'] = None
            
            labeled_papers.append(paper)
        
        print(f"Mapped {mapped_count}/{len(papers)} papers to journals ({mapped_count/len(papers)*100:.1f}%)")
        
        # Print quartile distribution
        quartile_counts = {}
        for paper in labeled_papers:
            q = paper.get('quartile')
            # Handle None values
            if q is None:
                q = 'Unknown'
            quartile_counts[q] = quartile_counts.get(q, 0) + 1
        
        print("\nQuartile distribution:")
        # Sort: Q1, Q2, Q3, Q4 first, then Unknown
        sorted_items = sorted(quartile_counts.items(), key=lambda x: (
            0 if x[0].startswith('Q') else 1,  # Q quartiles first
            x[0]  # Then alphabetically
        ))
        for q, count in sorted_items:
            print(f"  {q}: {count}")
        
        return labeled_papers
    
    def filter_labeled_papers(self, papers: List[Dict]) -> List[Dict]:
        """Filter papers that have quartile labels"""
        return [p for p in papers if p.get('quartile') is not None and p.get('quartile') != 'Unknown']

if __name__ == "__main__":
    from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, JOURNAL_DB_PATH
    
    # Load collected papers
    papers_path = f"{RAW_DATA_DIR}/collected_papers.json"
    
    if not os.path.exists(papers_path):
        print(f"Error: {papers_path} not found. Please run paper_collector.py first.")
        exit(1)
    
    with open(papers_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
    
    # Map papers to journals
    mapper = PaperJournalMapper(JOURNAL_DB_PATH)
    labeled_papers = mapper.process_papers(papers)
    
    # Filter to only labeled papers
    labeled_only = mapper.filter_labeled_papers(labeled_papers)
    
    # Save labeled dataset
    output_path = f"{PROCESSED_DATA_DIR}/labeled_papers.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(labeled_only, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved {len(labeled_only)} labeled papers to {output_path}")

