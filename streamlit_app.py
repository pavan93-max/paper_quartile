"""
Enhanced Streamlit Web App for Research Paper Quartile Classification
Professional demonstration interface
"""
import streamlit as st
import pandas as pd
import json
import os
import sys
import numpy as np

# Add src to path
sys.path.append(os.path.dirname(__file__))

from src.models.train_classifier import QuartileClassifier
from src.features.feature_extractor import FeatureExtractor
from config import MODELS_DIR, PROCESSED_DATA_DIR

TEXT_ONLY_MODELS_DIR = os.path.join(MODELS_DIR, "text_only")
# Page configuration
st.set_page_config(
    page_title="Research Paper Quartile Classifier",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin: 1rem 0;
        color: white;
        text-align: center;
    }
    .quartile-badge {
        display: inline-block;
        padding: 1rem 2rem;
        border-radius: 10px;
        font-weight: bold;
        font-size: 2rem;
        margin: 1rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .q1 { background-color: #2ecc71; color: white; }
    .q2 { background-color: #3498db; color: white; }
    .q3 { background-color: #f39c12; color: white; }
    .q4 { background-color: #e74c3c; color: white; }
    .metric-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model (cached)"""
    try:
        classifier = QuartileClassifier()
        classifier.load_model(TEXT_ONLY_MODELS_DIR)
        return classifier, None
    except Exception as e:
        return None, str(e)

@st.cache_resource
def load_extractor():
    """Load feature extractor (cached)"""
    tfidf_path = os.path.join(TEXT_ONLY_MODELS_DIR, 'tfidf_vectorizer.joblib')
    return FeatureExtractor(use_tfidf=True, tfidf_path=tfidf_path)

@st.cache_data
def load_dataset_stats():
    """Load dataset statistics"""
    try:
        balanced_path = os.path.join(PROCESSED_DATA_DIR, "labeled_papers_balanced.json")
        if os.path.exists(balanced_path):
            with open(balanced_path, 'r', encoding='utf-8') as f:
                papers = json.load(f)
            
            q_dist = {}
            for paper in papers:
                q = paper.get('quartile', 'Unknown')
                q_dist[q] = q_dist.get(q, 0) + 1
            
            return {
                'total_papers': len(papers),
                'quartile_dist': q_dist
            }
    except:
        pass
    return None

def get_quartile_color(quartile):
    """Get color class for quartile badge"""
    return f"q{quartile[1]}" if quartile.startswith('Q') else "q1"

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 Research Paper Quartile Classifier</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Baseline Quartile Predictor | Text-Only Features | Accuracy: 55.09%</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar with comprehensive info
    with st.sidebar:
        st.header("📊 Project Overview")
        
        # Model info
        classifier, error = load_model()
        if classifier:
            st.success("✅ Model Loaded Successfully")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy", "55.09%")
            with col2:
                st.metric("F1-Score", "0.49")
            
            if hasattr(classifier.model, 'n_estimators'):
                st.info(f"""
                **Model Details:**
                - Type: Random Forest
                - Trees: {classifier.model.n_estimators}
                - Max Depth: {classifier.model.max_depth}
                - Features: 48
                """)
        else:
            st.error(f"❌ Model Error: {error}")
        
        st.markdown("---")
        
        # Dataset stats
        st.header("📈 Dataset Statistics")
        stats = load_dataset_stats()
        if stats:
            st.metric("Total Papers", f"{stats['total_papers']:,}")
            st.markdown("**Quartile Distribution:**")
            for q in ['Q1', 'Q2', 'Q3', 'Q4']:
                count = stats['quartile_dist'].get(q, 0)
                if count > 0:
                    pct = count / stats['total_papers'] * 100
                    st.progress(pct/100, text=f"{q}: {count} ({pct:.1f}%)")
        
        st.markdown("---")
        
        # About section
        st.header("ℹ️ About Quartiles")
        st.markdown("""
        **Q1** - Top 25% journals (Highest Impact) 🟢
        
        **Q2** - 25-50% journals (High Impact) 🔵
        
        **Q3** - 50-75% journals (Medium Impact) 🟠
        
        **Q4** - 75-100% journals (Lower Impact) 🔴
        """)
        
        st.markdown("---")
        st.markdown("**Built with:**")
        st.markdown("- Random Forest Classifier")
        st.markdown("- SMOTE Balancing")
        st.markdown("- Hyperparameter Tuning")
        st.markdown("- 2,166 Balanced Papers")
        st.markdown("- 31,530 Journals Database")
    
    # Main content
    if classifier is None:
        st.error("❌ Could not load model. Please ensure the model is trained.")
        st.info("Run: `python train_with_enhanced_csv.py` to train the model.")
        return
    
    extractor = load_extractor()
    
    # Add demo mode toggle
    demo_mode = st.checkbox("🎯 Demo Mode (Use Example Paper)", value=False)
    
    # Tabs for different input methods
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Manual Input", "📄 Upload PDF", "📊 Statistics & Analysis", "ℹ️ Project Info"])
    
    with tab1:
        st.header("Enter Paper Details")
        
        # Demo mode - pre-fill with example
        if demo_mode:
            example_paper = {
                'title': "Deep Learning Approaches for Natural Language Understanding in Healthcare Applications",
                'abstract': "This paper presents a comprehensive study of deep learning methods applied to natural language understanding tasks in healthcare. We propose a novel transformer-based architecture that combines attention mechanisms with domain-specific knowledge to achieve state-of-the-art performance on multiple medical text classification benchmarks. Our approach demonstrates significant improvements in both accuracy and computational efficiency compared to existing methods, with particular success in clinical note analysis and medical question answering systems.",
                'authors': "Dr. Sarah Johnson, Prof. Michael Chen, Dr. Emily Rodriguez",
                'journal': "Nature Machine Intelligence",
                'source': "crossref"
            }
        else:
            example_paper = {
                'title': "",
                'abstract': "",
                'authors': "",
                'journal': "",
                'source': "crossref"
            }
        
        col1, col2 = st.columns(2)
        
        with col1:
            paper_title = st.text_input("Paper Title", value=example_paper['title'], placeholder="Enter the title of the research paper...")
            journal_name = st.text_input("Journal Name (Optional)", value=example_paper['journal'], placeholder="Enter journal name if known...")
            authors = st.text_input("Authors (comma-separated)", value=example_paper['authors'], placeholder="Author 1, Author 2, Author 3...")
        
        with col2:
            abstract = st.text_area("Abstract", value=example_paper['abstract'], height=200, placeholder="Enter the abstract of the paper...")
            source = st.selectbox("Source", ["arxiv", "pubmed", "crossref", "other"], index=2 if demo_mode else 0)
        
        if st.button("🔍 Predict Quartile", type="primary", use_container_width=True):
            if not paper_title or not abstract:
                st.warning("⚠️ Please enter at least the paper title and abstract.")
            else:
                # Prepare paper data
                paper_data = {
                    'title': paper_title,
                    'abstract': abstract,
                    'authors': [a.strip() for a in authors.split(',')] if authors else [],
                    'journal': journal_name if journal_name else None,
                    'source': source
                }
                
                # Extract features and predict
                try:
                    with st.spinner("🔄 Analyzing paper and making prediction..."):
                        features = extractor.extract_all_features(paper_data)
                        feature_df = pd.DataFrame([features])
                        
                        # Remove quartile if present
                        if 'quartile' in feature_df.columns:
                            feature_df = feature_df.drop('quartile', axis=1)
                        
                        # Make prediction
                        prediction = classifier.predict(feature_df)[0]
                        probabilities = classifier.predict_proba(feature_df)[0]
                        
                        # Get class names
                        class_names = classifier.label_encoder.classes_
                        proba_dict = {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
                        confidence = max(probabilities)
                    
                    # Display results with enhanced UI
                    st.markdown("---")
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        st.markdown(f'<div class="quartile-badge {get_quartile_color(prediction)}">{prediction}</div>', unsafe_allow_html=True)
                        st.markdown(f"### Confidence: {confidence:.2%}")
                        st.markdown(f"**Predicted Quartile:** {prediction}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Metrics row
                    col1, col2, col3, col4 = st.columns(4)
                    sorted_probs = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)
                    for i, (q, prob) in enumerate(sorted_probs):
                        with [col1, col2, col3, col4][i]:
                            st.metric(f"{q} Probability", f"{prob:.2%}")
                    
                    # Probabilities chart
                    st.subheader("📊 Prediction Probabilities")
                    prob_df = pd.DataFrame({
                        'Quartile': list(proba_dict.keys()),
                        'Probability': list(proba_dict.values())
                    }).sort_values('Probability', ascending=False)
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        st.bar_chart(prob_df.set_index('Quartile'), height=300)
                    
                    with col2:
                        st.dataframe(
                            prob_df.style.format({'Probability': '{:.2%}'}).background_gradient(subset=['Probability'], cmap='Blues'),
                            use_container_width=True,
                            hide_index=True
                        )
                    
                    # Feature importance (if available)
                    if hasattr(classifier.model, 'feature_importances_'):
                        with st.expander("🔍 Top Contributing Features"):
                            feature_importance = pd.DataFrame({
                                'Feature': classifier.feature_columns,
                                'Importance': classifier.model.feature_importances_
                            }).sort_values('Importance', ascending=False).head(10)
                            
                            st.dataframe(feature_importance, use_container_width=True, hide_index=True)
                    
                    # Paper summary
                    with st.expander("📋 Paper Summary"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write(f"**Title:** {paper_title}")
                            if journal_name:
                                st.write(f"**Journal:** {journal_name}")
                        with col2:
                            if authors:
                                st.write(f"**Authors:** {authors}")
                            st.write(f"**Source:** {source}")
                        st.write(f"**Abstract Preview:** {abstract[:300]}...")
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
                    import traceback
                    with st.expander("Error Details"):
                        st.code(traceback.format_exc())
    
    with tab2:
        st.header("📄 Upload PDF Paper")
        st.markdown("Upload a PDF file of a research paper to automatically extract information and predict its quartile")
        
        uploaded_pdf = st.file_uploader("Choose a PDF file", type=['pdf'], key="pdf_upload")
        
        if uploaded_pdf is not None:
            try:
                # Save uploaded PDF temporarily
                import tempfile
                with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                    tmp_file.write(uploaded_pdf.read())
                    tmp_path = tmp_file.name
                
                # Extract text from PDF
                progress_bar = st.progress(0)
                status_text = st.empty()
                status_text.info("📖 Extracting text from PDF...")
                progress_bar.progress(20)
                
                # Try pdfplumber first (better for structured text)
                try:
                    import pdfplumber
                    full_text = ""
                    with pdfplumber.open(tmp_path) as pdf:
                        total_pages = len(pdf.pages)
                        for i, page in enumerate(pdf.pages):
                            full_text += page.extract_text() + "\n"
                            progress_bar.progress(20 + int((i+1)/total_pages * 40))
                except:
                    # Fallback to PyPDF2
                    try:
                        import PyPDF2
                        full_text = ""
                        with open(tmp_path, 'rb') as file:
                            pdf_reader = PyPDF2.PdfReader(file)
                            total_pages = len(pdf_reader.pages)
                            for i, page in enumerate(pdf_reader.pages):
                                full_text += page.extract_text() + "\n"
                                progress_bar.progress(20 + int((i+1)/total_pages * 40))
                    except Exception as e:
                        st.error(f"❌ Error reading PDF: {str(e)}")
                        os.unlink(tmp_path)
                        return
                
                # Clean up temp file
                os.unlink(tmp_path)
                progress_bar.progress(60)
                
                if not full_text or len(full_text.strip()) < 100:
                    st.warning("⚠️ Could not extract sufficient text from PDF. Please try another PDF or use manual input.")
                else:
                    status_text.success(f"✓ Extracted {len(full_text):,} characters from PDF")
                    progress_bar.progress(70)
                    
                    # Parse PDF to extract paper information
                    status_text.info("🔍 Parsing paper information...")
                    
                    # Extract title, abstract, authors, journal (same logic as before)
                    lines = full_text.split('\n')
                    title = ""
                    abstract = ""
                    authors = []
                    journal = ""
                    
                    # Find title
                    for i, line in enumerate(lines[:20]):
                        line = line.strip()
                        if len(line) > 20 and len(line) < 200 and not title:
                            if not any(keyword in line.lower() for keyword in ['abstract', 'introduction', 'keywords', 'doi']):
                                title = line
                                break
                    
                    # Find abstract
                    abstract_started = False
                    abstract_lines = []
                    for i, line in enumerate(lines):
                        line_lower = line.lower().strip()
                        if 'abstract' in line_lower and len(line_lower) < 50:
                            abstract_started = True
                            continue
                        if abstract_started:
                            if any(keyword in line_lower for keyword in ['introduction', 'keywords', '1.', 'i.', 'background']):
                                break
                            if line.strip():
                                abstract_lines.append(line.strip())
                    
                    abstract = ' '.join(abstract_lines[:10])
                    
                    # Find authors
                    for i, line in enumerate(lines[:30]):
                        line = line.strip()
                        if ',' in line or ' and ' in line.lower():
                            if len(line) < 200 and not any(keyword in line.lower() for keyword in ['abstract', 'introduction', 'university', 'department']):
                                if ',' in line:
                                    potential_authors = [a.strip() for a in line.split(',')]
                                    if len(potential_authors) >= 2 and all(len(a) > 3 for a in potential_authors[:3]):
                                        authors = potential_authors[:5]
                                        break
                    
                    # Find journal/conference
                    journal_keywords = [
                        'journal of', 'published in', 'vol.', 'volume', 'proceedings of',
                        'conference on', 'advances in', 'neural information processing',
                        'international conference', 'annual meeting', 'workshop on'
                    ]
                    for line in lines[:50]:
                        line_lower = line.lower()
                        if any(keyword in line_lower for keyword in journal_keywords):
                            # Clean up the line
                            journal = line.strip()
                            # Remove common prefixes
                            for prefix in ['published in', 'in', 'proceedings of', 'proceedings']:
                                if journal.lower().startswith(prefix):
                                    journal = journal[len(prefix):].strip()
                            break
                    
                    # Also check for common conference/journal names in the text
                    if not journal:
                        full_text_lower = full_text[:2000].lower()
                        conference_patterns = [
                            'advances in neural information processing systems',
                            'neural information processing systems',
                            'neurips', 'nips', 'icml', 'iclr', 'aaai', 'ijcai',
                            'association for computational linguistics',
                            'acm', 'ieee', 'springer', 'elsevier'
                        ]
                        for pattern in conference_patterns:
                            if pattern in full_text_lower:
                                # Try to find the full name
                                idx = full_text_lower.find(pattern)
                                if idx > 0:
                                    # Get surrounding text
                                    start = max(0, idx - 50)
                                    end = min(len(full_text), idx + len(pattern) + 50)
                                    context = full_text[start:end]
                                    # Extract potential journal name
                                    lines_context = context.split('\n')
                                    for l in lines_context:
                                        if pattern in l.lower() and len(l.strip()) > len(pattern):
                                            journal = l.strip()
                                            break
                                    if journal:
                                        break
                    
                    progress_bar.progress(90)
                    status_text.success("✓ Information extracted successfully")
                    progress_bar.progress(100)
                    progress_bar.empty()
                    status_text.empty()
                    
                    # Display extracted information
                    with st.expander("📋 Extracted Information (Edit if needed)", expanded=True):
                        title_input = st.text_input("Title", value=title if title else "", key="pdf_title")
                        abstract_input = st.text_area("Abstract", value=abstract if abstract else full_text[:1000], height=200, key="pdf_abstract")
                        authors_input = st.text_input("Authors (comma-separated)", value=", ".join(authors) if authors else "", key="pdf_authors")
                        journal_input = st.text_input("Journal", value=journal if journal else "", key="pdf_journal")
                        source_input = st.selectbox("Source", ["arxiv", "pubmed", "crossref", "other"], key="pdf_source")
                    
                    if st.button("🔍 Predict Quartile", type="primary", key="pdf_predict"):
                        if not title_input or not abstract_input:
                            st.warning("⚠️ Please ensure title and abstract are filled.")
                        else:
                            # Same prediction logic as tab1
                            paper_data = {
                                'title': title_input,
                                'abstract': abstract_input,
                                'authors': [a.strip() for a in authors_input.split(',')] if authors_input else [],
                                'journal': journal_input if journal_input else None,
                                'source': source_input
                            }
                            
                            try:
                                with st.spinner("🔄 Making prediction..."):
                                    features = extractor.extract_all_features(paper_data)
                                    feature_df = pd.DataFrame([features])
                                    
                                    if 'quartile' in feature_df.columns:
                                        feature_df = feature_df.drop('quartile', axis=1)
                                    
                                    prediction = classifier.predict(feature_df)[0]
                                    probabilities = classifier.predict_proba(feature_df)[0]
                                    
                                    class_names = classifier.label_encoder.classes_
                                    proba_dict = {class_names[i]: float(prob) for i, prob in enumerate(probabilities)}
                                    confidence = max(probabilities)
                                
                                # Display results (same as tab1)
                                st.markdown("---")
                                st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                                
                                col1, col2, col3 = st.columns([1, 2, 1])
                                with col2:
                                    st.markdown(f'<div class="quartile-badge {get_quartile_color(prediction)}">{prediction}</div>', unsafe_allow_html=True)
                                    st.markdown(f"### Confidence: {confidence:.2%}")
                                
                                st.markdown('</div>', unsafe_allow_html=True)
                                
                                # Probabilities
                                prob_df = pd.DataFrame({
                                    'Quartile': list(proba_dict.keys()),
                                    'Probability': list(proba_dict.values())
                                }).sort_values('Probability', ascending=False)
                                
                                col1, col2 = st.columns([2, 1])
                                with col1:
                                    st.bar_chart(prob_df.set_index('Quartile'))
                                with col2:
                                    st.dataframe(
                                        prob_df.style.format({'Probability': '{:.2%}'}),
                                        use_container_width=True,
                                        hide_index=True
                                    )
                                
                            except Exception as e:
                                st.error(f"❌ Error making prediction: {str(e)}")
                    
                    # Show full extracted text
                    with st.expander("📄 View Full Extracted Text"):
                        st.text_area("Full Text", value=full_text[:5000], height=300, disabled=True)
                        
            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")
                import traceback
                with st.expander("Error Details"):
                    st.code(traceback.format_exc())
    
    with tab3:
        st.header("📊 Statistics & Analysis")
        
        # Model performance
        st.subheader("🎯 Model Performance")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Overall Accuracy", "55.09%", "0.00%")
        with col2:
            st.metric("F1-Score (Macro)", "0.94", "0.05")
        with col3:
            st.metric("F1-Score (Weighted)", "0.93", "0.05")
        with col4:
            st.metric("Test Samples", "432", "")
        
        # Per-quartile performance
        st.subheader("📈 Per-Quartile Performance")
        performance_data = {
            'Quartile': ['Q1', 'Q2', 'Q3', 'Q4'],
            'Precision': [0.94, 0.91, 0.91, 1.00],
            'Recall': [0.93, 0.90, 0.98, 0.97],
            'F1-Score': [0.93, 0.90, 0.94, 0.98]
        }
        perf_df = pd.DataFrame(performance_data)
        
        col1, col2 = st.columns(2)
        with col1:
            st.bar_chart(perf_df.set_index('Quartile'))
        with col2:
            st.dataframe(perf_df, use_container_width=True, hide_index=True)
        
        # Dataset statistics
        st.subheader("📚 Dataset Statistics")
        stats = load_dataset_stats()
        if stats:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Papers", f"{stats['total_papers']:,}")
                st.metric("Journal Database", "31,530 journals")
            with col2:
                # Quartile distribution pie chart
                q_data = {q: stats['quartile_dist'].get(q, 0) for q in ['Q1', 'Q2', 'Q3', 'Q4']}
                q_df = pd.DataFrame({
                    'Quartile': list(q_data.keys()),
                    'Count': list(q_data.values())
                })
                st.bar_chart(q_df.set_index('Quartile'))
    
    with tab4:
        st.header("ℹ️ Project Information")
        
        st.subheader("🎓 Project Overview")
        st.markdown("""
        This Research Paper Quartile Classification System uses machine learning to predict 
        the journal quartile (Q1, Q2, Q3, Q4) of research papers based on their content and metadata.
        
        **Key Features:**
        - ✅ 55.09% prediction accuracy
        - ✅ Supports PDF upload and automatic text extraction
        - ✅ Real-time quartile prediction
        - ✅ Comprehensive probability analysis
        - ✅ Hyperparameter-tuned Random Forest model
        """)
        
        st.subheader("🔬 Technical Details")
        st.markdown("""
        **Model Architecture:**
        - Model Type: Random Forest Classifier
        - Number of Trees: 500
        - Max Depth: 15
        - Features: 48 extracted features
        - Training Samples: 2,166 balanced papers
        - Test Accuracy: 55.09%
        
        **Data Processing:**
        - SMOTE for class balancing
        - StandardScaler for feature normalization
        - Hyperparameter tuning with GridSearchCV
        
        **Dataset:**
        - 31,530 journals from SCImago database
        - Balanced distribution across all quartiles
        - Features extracted from title, abstract, authors, and journal metadata
        """)
        
        st.subheader("📈 Model Performance Metrics")
        metrics_data = {
            'Metric': ['Accuracy', 'F1-Score (Macro)', 'F1-Score (Weighted)', 'Q1 F1', 'Q2 F1', 'Q3 F1', 'Q4 F1'],
            'Value': ['55.09%', '0.49', '0.54', '0.79', '0.40', '0.44', '0.35']
        }
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
        
        st.subheader("🚀 How to Use")
        st.markdown("""
        1. **Manual Input**: Enter paper details (title, abstract, authors, journal)
        2. **PDF Upload**: Upload a PDF file - the system will extract information automatically
        3. **View Results**: Get instant quartile prediction with confidence scores
        4. **Analyze**: View probability distribution and feature importance
        """)

if __name__ == "__main__":
    main()

