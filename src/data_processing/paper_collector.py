"""
Collect research papers from arXiv, PubMed, and CrossRef
"""
import arxiv
import requests
import time
import json
from typing import List, Dict, Optional
from tqdm import tqdm
import xml.etree.ElementTree as ET

class PaperCollector:
    """Collect papers from various sources"""
    
    def __init__(self):
        self.papers = []
    
    def collect_arxiv_papers(self, max_results: int = 100, categories: List[str] = None) -> List[Dict]:
        """Collect papers from arXiv"""
        if categories is None:
            categories = ['cs.AI', 'cs.LG', 'cs.CV', 'cs.CL', 'stat.ML', 
                         'q-bio', 'q-fin', 'physics', 'math']
        
        papers = []
        print(f"Collecting up to {max_results} papers from arXiv...")
        
        # Collect from multiple categories
        papers_per_category = max_results // len(categories)
        
        for category in categories:
            try:
                search = arxiv.Search(
                    query=f'cat:{category}',
                    max_results=papers_per_category,
                    sort_by=arxiv.SortCriterion.SubmittedDate
                )
                
                for paper in search.results():
                    paper_data = {
                        'source': 'arxiv',
                        'arxiv_id': paper.entry_id.split('/')[-1],
                        'title': paper.title,
                        'abstract': paper.summary,
                        'authors': [author.name for author in paper.authors],
                        'published': paper.published.isoformat() if paper.published else None,
                        'categories': paper.categories,
                        'journal_ref': paper.journal_ref if hasattr(paper, 'journal_ref') else None,
                        'doi': paper.doi if hasattr(paper, 'doi') else None,
                        'url': paper.entry_id,
                    }
                    papers.append(paper_data)
                    
                    if len(papers) >= max_results:
                        break
                
                time.sleep(1)  # Rate limiting
                
            except Exception as e:
                print(f"Error collecting from {category}: {e}")
                continue
        
        print(f"Collected {len(papers)} papers from arXiv")
        return papers[:max_results]
    
    def collect_pubmed_papers(self, max_results: int = 100, query: str = "machine learning") -> List[Dict]:
        """Collect papers from PubMed"""
        papers = []
        print(f"Collecting up to {max_results} papers from PubMed...")
        
        base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        
        # Search
        search_url = f"{base_url}esearch.fcgi"
        search_params = {
            'db': 'pubmed',
            'term': query,
            'retmax': max_results,
            'retmode': 'json'
        }
        
        try:
            response = requests.get(search_url, params=search_params, timeout=30)
            search_data = response.json()
            pmids = search_data.get('esearchresult', {}).get('idlist', [])
            
            if not pmids:
                print("No PubMed results found")
                return papers
            
            # Fetch details in batches
            batch_size = 50
            for i in range(0, min(len(pmids), max_results), batch_size):
                batch_pmids = pmids[i:i+batch_size]
                fetch_url = f"{base_url}efetch.fcgi"
                fetch_params = {
                    'db': 'pubmed',
                    'id': ','.join(batch_pmids),
                    'retmode': 'xml'
                }
                
                try:
                    fetch_response = requests.get(fetch_url, params=fetch_params, timeout=30)
                    root = ET.fromstring(fetch_response.content)
                    
                    for article in root.findall('.//PubmedArticle'):
                        try:
                            pmid = article.find('.//PMID').text
                            title_elem = article.find('.//ArticleTitle')
                            title = title_elem.text if title_elem is not None else "No title"
                            
                            abstract_elem = article.find('.//AbstractText')
                            abstract = abstract_elem.text if abstract_elem is not None else ""
                            
                            authors = []
                            for author in article.findall('.//Author'):
                                last_name = author.find('LastName')
                                first_name = author.find('ForeName')
                                if last_name is not None and first_name is not None:
                                    authors.append(f"{first_name.text} {last_name.text}")
                            
                            journal_elem = article.find('.//Journal/Title')
                            journal = journal_elem.text if journal_elem is not None else None
                            
                            issn_elem = article.find('.//ISSN')
                            issn = issn_elem.text if issn_elem is not None else None
                            
                            doi_elem = article.find('.//ELocationID[@EIdType="doi"]')
                            doi = doi_elem.text if doi_elem is not None else None
                            
                            paper_data = {
                                'source': 'pubmed',
                                'pmid': pmid,
                                'title': title,
                                'abstract': abstract,
                                'authors': authors,
                                'journal': journal,
                                'issn': issn,
                                'doi': doi,
                                'url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                            }
                            papers.append(paper_data)
                        except Exception as e:
                            continue
                    
                    time.sleep(0.5)  # Rate limiting
                    
                except Exception as e:
                    print(f"Error fetching PubMed batch: {e}")
                    continue
            
            print(f"Collected {len(papers)} papers from PubMed")
            
        except Exception as e:
            print(f"Error collecting from PubMed: {e}")
        
        return papers[:max_results]
    
    def collect_crossref_papers(self, max_results: int = 100, query: str = "machine learning") -> List[Dict]:
        """Collect papers from CrossRef"""
        papers = []
        print(f"Collecting up to {max_results} papers from CrossRef...")
        
        base_url = "https://api.crossref.org/works"
        params = {
            'query': query,
            'rows': min(max_results, 100),  # API limit
            'filter': 'type:journal-article',
            'sort': 'relevance'
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=30)
            data = response.json()
            
            items = data.get('message', {}).get('items', [])
            
            for item in items:
                try:
                    title = item.get('title', ['No title'])[0] if item.get('title') else "No title"
                    abstract = ""
                    if 'abstract' in item:
                        abstract = item['abstract']
                    elif 'container-title' in item:
                        # Sometimes abstract is nested
                        pass
                    
                    authors = []
                    if 'author' in item:
                        for author in item['author']:
                            given = author.get('given', '')
                            family = author.get('family', '')
                            authors.append(f"{given} {family}".strip())
                    
                    journal = item.get('container-title', ['Unknown'])[0] if item.get('container-title') else "Unknown"
                    issn_list = item.get('ISSN', [])
                    issn = issn_list[0] if issn_list else None
                    doi = item.get('DOI', '')
                    
                    paper_data = {
                        'source': 'crossref',
                        'title': title,
                        'abstract': abstract,
                        'authors': authors,
                        'journal': journal,
                        'issn': issn,
                        'doi': doi,
                        'published': item.get('published-print', {}).get('date-parts', [[None]])[0] if item.get('published-print') else None,
                        'url': f"https://doi.org/{doi}" if doi else None,
                    }
                    papers.append(paper_data)
                    
                except Exception as e:
                    continue
            
            print(f"Collected {len(papers)} papers from CrossRef")
            
        except Exception as e:
            print(f"Error collecting from CrossRef: {e}")
        
        return papers[:max_results]
    
    def save_papers(self, papers: List[Dict], output_path: str):
        """Save collected papers to JSON"""
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(papers, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(papers)} papers to {output_path}")

if __name__ == "__main__":
    from config import RAW_DATA_DIR, ARXIV_MAX_PAPERS, PUBMED_MAX_PAPERS, CROSSREF_MAX_PAPERS
    
    collector = PaperCollector()
    
    # Collect from all sources
    all_papers = []
    
    arxiv_papers = collector.collect_arxiv_papers(max_results=ARXIV_MAX_PAPERS)
    all_papers.extend(arxiv_papers)
    
    pubmed_papers = collector.collect_pubmed_papers(max_results=PUBMED_MAX_PAPERS)
    all_papers.extend(pubmed_papers)
    
    crossref_papers = collector.collect_crossref_papers(max_results=CROSSREF_MAX_PAPERS)
    all_papers.extend(crossref_papers)
    
    # Save
    output_path = f"{RAW_DATA_DIR}/collected_papers.json"
    collector.save_papers(all_papers, output_path)
    
    print(f"\nTotal papers collected: {len(all_papers)}")

