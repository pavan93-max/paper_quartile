"""
Collect more training data, especially for Q2, Q3, Q4 classes
"""
import os
import sys
import json

sys.path.append(os.path.dirname(__file__))

from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, ARXIV_MAX_PAPERS, PUBMED_MAX_PAPERS, CROSSREF_MAX_PAPERS
from src.data_processing.paper_collector import PaperCollector
from src.data_processing.paper_mapper import PaperJournalMapper

def main():
    print("=" * 70)
    print("COLLECTING MORE TRAINING DATA")
    print("=" * 70)
    
    # Load existing data to check distribution
    balanced_path = f"{PROCESSED_DATA_DIR}/labeled_papers_balanced.json"
    if os.path.exists(balanced_path):
        with open(balanced_path, 'r', encoding='utf-8') as f:
            existing_papers = json.load(f)
        
        # Check quartile distribution
        from collections import Counter
        q_dist = Counter(p.get('quartile') for p in existing_papers)
        print(f"\nCurrent distribution:")
        for q in ['Q1', 'Q2', 'Q3', 'Q4']:
            count = q_dist.get(q, 0)
            pct = count / len(existing_papers) * 100 if existing_papers else 0
            print(f"  {q}: {count} ({pct:.1f}%)")
    
    # Collect more papers
    print("\n[1/3] Collecting papers from all sources...")
    collector = PaperCollector()
    
    all_papers = []
    
    # Increase collection limits for more data
    print("  Collecting from arXiv...")
    arxiv_papers = collector.collect_arxiv_papers(max_results=ARXIV_MAX_PAPERS * 2)
    all_papers.extend(arxiv_papers)
    print(f"    Collected {len(arxiv_papers)} papers from arXiv")
    
    print("  Collecting from PubMed...")
    pubmed_papers = collector.collect_pubmed_papers(max_results=PUBMED_MAX_PAPERS * 2)
    all_papers.extend(pubmed_papers)
    print(f"    Collected {len(pubmed_papers)} papers from PubMed")
    
    print("  Collecting from CrossRef...")
    crossref_papers = collector.collect_crossref_papers(max_results=CROSSREF_MAX_PAPERS * 2)
    all_papers.extend(crossref_papers)
    print(f"    Collected {len(crossref_papers)} papers from CrossRef")
    
    print(f"\n✓ Total collected: {len(all_papers)} papers")
    
    # Map to journals
    print("\n[2/3] Mapping papers to journals...")
    from config import JOURNAL_DB_PATH
    mapper = PaperJournalMapper(JOURNAL_DB_PATH)
    labeled_papers = mapper.process_papers(all_papers)
    labeled_only = mapper.filter_labeled_papers(labeled_papers)
    
    print(f"✓ Mapped {len(labeled_only)} papers to journals")
    
    # Check new distribution
    from collections import Counter
    q_dist_new = Counter(p.get('quartile') for p in labeled_only)
    print(f"\nNew distribution:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = q_dist_new.get(q, 0)
        pct = count / len(labeled_only) * 100 if labeled_only else 0
        print(f"  {q}: {count} ({pct:.1f}%)")
    
    # Merge with existing data
    print("\n[3/3] Merging with existing data...")
    if os.path.exists(balanced_path):
        with open(balanced_path, 'r', encoding='utf-8') as f:
            existing_papers = json.load(f)
        
        # Combine and deduplicate by title
        existing_titles = {p.get('title', '').lower() for p in existing_papers}
        new_papers = [p for p in labeled_only if p.get('title', '').lower() not in existing_titles]
        
        combined_papers = existing_papers + new_papers
        print(f"  Added {len(new_papers)} new papers")
        print(f"  Total papers: {len(combined_papers)}")
    else:
        combined_papers = labeled_only
    
    # Save
    with open(balanced_path, 'w', encoding='utf-8') as f:
        json.dump(combined_papers, f, indent=2, ensure_ascii=False)
    
    # Final distribution
    q_dist_final = Counter(p.get('quartile') for p in combined_papers)
    print(f"\nFinal distribution:")
    for q in ['Q1', 'Q2', 'Q3', 'Q4']:
        count = q_dist_final.get(q, 0)
        pct = count / len(combined_papers) * 100 if combined_papers else 0
        print(f"  {q}: {count} ({pct:.1f}%)")
    
    print("\n✓ Data collection complete!")
    print(f"  Saved to: {balanced_path}")

if __name__ == "__main__":
    main()

