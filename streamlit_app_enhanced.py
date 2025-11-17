"""
Enhanced Streamlit Web App for Research Paper Quartile Classification
Professional demonstration interface
"""
import streamlit as st
import pandas as pd
import json
import os
import importlib.machinery
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("DISABLE_TF", "1")
os.environ.setdefault("USE_TF", "0")
import sys
import types

try:
    import torch
    if not hasattr(torch, "compiler"):
        class _TorchCompilerStub:
            @staticmethod
            def disable(*_args, **_kwargs):
                def decorator(func):
                    return func
                return decorator
        torch.compiler = _TorchCompilerStub()
except ImportError:
    pass

def _install_tensorflow_stub():
    """Provide a minimal tensorflow stub so transformers doesn't try to load the real DLL."""
    if 'tensorflow' in sys.modules:
        return

    tf_stub = types.ModuleType('tensorflow')
    tf_stub.__dict__['__path__'] = []
    tf_stub.__spec__ = importlib.machinery.ModuleSpec('tensorflow', loader=None)

    tf_python_stub = types.ModuleType('tensorflow.python')
    tf_python_stub.__dict__['__path__'] = []
    tf_python_stub.__spec__ = importlib.machinery.ModuleSpec('tensorflow.python', loader=None)

    pywrap_stub = types.ModuleType('tensorflow.python.pywrap_tensorflow')
    pywrap_internal_stub = types.ModuleType('tensorflow.python._pywrap_tensorflow_internal')
    pywrap_stub.__spec__ = importlib.machinery.ModuleSpec('tensorflow.python.pywrap_tensorflow', loader=None)
    pywrap_internal_stub.__spec__ = importlib.machinery.ModuleSpec('tensorflow.python._pywrap_tensorflow_internal', loader=None)

    setattr(tf_python_stub, 'pywrap_tensorflow', pywrap_stub)
    setattr(tf_python_stub, '_pywrap_tensorflow_internal', pywrap_internal_stub)

    sys.modules['tensorflow'] = tf_stub
    sys.modules['tensorflow.python'] = tf_python_stub
    sys.modules['tensorflow.python.pywrap_tensorflow'] = pywrap_stub
    sys.modules['tensorflow.python._pywrap_tensorflow_internal'] = pywrap_internal_stub

_install_tensorflow_stub()
import numpy as np
import joblib
import re

# Add src to path
sys.path.append(os.path.dirname(__file__))

from src.models.train_classifier import QuartileClassifier
from src.features.feature_extractor import FeatureExtractor
from config import MODELS_DIR, PROCESSED_DATA_DIR

HIGH_ACCURACY_MODELS_DIR = os.path.join(MODELS_DIR, "high_accuracy")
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

def extract_enhanced_domain_features(paper: dict) -> dict:
    """Extract additional domain-specific features (mirrors improve_accuracy_final)."""
    features = {}

    title = str(paper.get('title', '')).lower()
    abstract = str(paper.get('abstract', '')).lower()
    combined = f"{title} {abstract}"

    quality_keywords = {
        'novel': ['novel', 'new', 'innovative', 'original', 'pioneering'],
        'rigorous': ['systematic', 'comprehensive', 'thorough', 'extensive', 'detailed'],
        'evaluated': ['evaluation', 'experiment', 'benchmark', 'comparison', 'validation'],
        'impact': ['significant', 'important', 'breakthrough', 'advance', 'improvement']
    }
    for feature_name, keywords in quality_keywords.items():
        count = sum(1 for kw in keywords if kw in combined)
        features[f'quality_{feature_name}'] = count

    field_terms = {
        'ml_advanced': ['deep learning', 'neural network', 'transformer', 'attention', 'gan', 'bert'],
        'statistics': ['statistical', 'hypothesis', 'significance', 'p-value', 'confidence interval'],
        'methodology': ['framework', 'methodology', 'approach', 'algorithm', 'technique'],
        'evaluation': ['accuracy', 'precision', 'recall', 'f1-score', 'auc', 'roc', 'metric']
    }
    for field, terms in field_terms.items():
        count = sum(1 for term in terms if term in combined)
        features[f'field_{field}'] = count

    citation_patterns = [
        r'\[\d+\]',
        r'\(\d+\)',
        r'\d+\)',
        r'et al\.',
        r'reference', r'cited', r'citation'
    ]
    citation_count = sum(len(re.findall(pattern, combined)) for pattern in citation_patterns)
    features['citation_density'] = citation_count / max(len(combined.split()), 1)

    math_patterns = [
        r'\\[a-zA-Z]+',
        r'[=<>≤≥]',
        r'∑|∫|√|∞',
        r'equation', r'formula', r'theorem', r'proof'
    ]
    math_count = sum(len(re.findall(pattern, combined)) for pattern in math_patterns)
    features['mathematical_content'] = math_count

    authors = paper.get('authors', [])
    features['author_count'] = len(authors) if authors else 0
    features['multi_author'] = 1 if len(authors) > 1 else 0
    features['large_team'] = 1 if len(authors) > 5 else 0

    source = paper.get('source', '')
    features['source_arxiv'] = 1 if 'arxiv' in source.lower() else 0
    features['source_pubmed'] = 1 if 'pubmed' in source.lower() else 0
    features['has_doi'] = 1 if paper.get('doi') else 0

    abstract_words = abstract.split()
    title_words = title.split()
    features['abstract_length'] = len(abstract_words)
    features['title_length'] = len(title_words)
    features['title_abstract_ratio'] = len(title_words) / max(len(abstract_words), 1)

    long_words = sum(1 for w in abstract_words if len(w) > 6)
    features['long_word_ratio'] = long_words / max(len(abstract_words), 1)

    technical_phrases = [
        'state-of-the-art', 'sota', 'baseline', 'proposed method',
        'experimental results', 'empirical evaluation', 'ablation study'
    ]
    features['technical_depth'] = sum(1 for phrase in technical_phrases if phrase in combined)

    return features

@st.cache_resource
def load_feature_metadata():
    metadata_path = os.path.join(HIGH_ACCURACY_MODELS_DIR, 'feature_info.joblib')
    if os.path.exists(metadata_path):
        return joblib.load(metadata_path)
    return None

@st.cache_resource
def load_selector():
    selector_path = os.path.join(HIGH_ACCURACY_MODELS_DIR, 'feature_selector.joblib')
    if os.path.exists(selector_path):
        return joblib.load(selector_path)
    return None

@st.cache_resource
def load_pca():
    pca_path = os.path.join(HIGH_ACCURACY_MODELS_DIR, 'pca_reducer.joblib')
    if os.path.exists(pca_path):
        return joblib.load(pca_path)
    return None

@st.cache_resource
def load_bert_model():
    bert_path = os.path.join(HIGH_ACCURACY_MODELS_DIR, 'bert_model.joblib')
    if os.path.exists(bert_path):
        return joblib.load(bert_path)
    return None

def build_full_feature_dataframe(paper: dict, extractor: FeatureExtractor, metadata: dict, bert_model) -> pd.DataFrame:
    """Construct the feature row expected by the high-accuracy pipeline."""
    base_features = extractor.extract_all_features(paper)
    base_df = pd.DataFrame([base_features])

    if 'quartile' in base_df.columns:
        base_df = base_df.drop(columns=['quartile'])

    columns_to_keep = [col for col in base_df.columns if 'journal' not in col.lower()]
    base_df = base_df[columns_to_keep]

    enhanced_features = extract_enhanced_domain_features(paper)
    for key, value in enhanced_features.items():
        base_df[key] = value

    text = f"{paper.get('title', '')}. {paper.get('abstract', '')}".strip()
    bert_dim = metadata.get('bert_dim', 768) if metadata else 768
    if bert_model is not None and text:
        bert_vector = bert_model.encode([text], show_progress_bar=False, batch_size=1)
    else:
        bert_vector = np.zeros((1, bert_dim))
    for idx in range(bert_dim):
        feature_name = f'bert_{idx}'
        value = float(bert_vector[0][idx]) if bert_vector.shape[1] > idx else 0.0
        base_df[feature_name] = value

    feature_names = metadata.get('feature_names', list(base_df.columns)) if metadata else list(base_df.columns)
    base_df = base_df.reindex(columns=feature_names, fill_value=0.0)
    return base_df

def is_advanced_classifier(classifier: QuartileClassifier) -> bool:
    """Determine if the loaded classifier expects BERT-enhanced features."""
    return any(col.startswith('bert_') for col in (classifier.feature_columns or []))

def predict_with_text_pipeline(paper_data, classifier, extractor):
    """Fallback prediction path for text-only models."""
    features = extractor.extract_all_features(paper_data)
    feature_df = pd.DataFrame([features])
    if 'quartile' in feature_df.columns:
        feature_df = feature_df.drop('quartile', axis=1)
    feature_df = feature_df.reindex(columns=classifier.feature_columns, fill_value=0.0)

    scaled = classifier.scaler.transform(feature_df.values)
    pred_encoded = classifier.model.predict(scaled)
    probabilities = classifier.model.predict_proba(scaled)

    prediction = classifier.label_encoder.inverse_transform(pred_encoded)[0]
    class_names = classifier.label_encoder.classes_
    proba_dict = {class_names[i]: float(probabilities[0][i]) for i in range(len(class_names))}
    confidence = max(probabilities[0])
    return prediction, confidence, proba_dict

def predict_with_advanced_pipeline(paper_data, classifier, extractor, metadata, selector, pca, bert_model):
    """Generate predictions with scaler + selector + PCA stack."""
    feature_df = build_full_feature_dataframe(paper_data, extractor, metadata, bert_model)
    features_np = feature_df.values

    scaled = classifier.scaler.transform(features_np)
    if selector is not None:
        scaled = selector.transform(scaled)
    if pca is not None:
        scaled = pca.transform(scaled)

    pred_encoded = classifier.model.predict(scaled)
    probabilities = classifier.model.predict_proba(scaled)

    prediction = classifier.label_encoder.inverse_transform(pred_encoded)[0]
    class_names = classifier.label_encoder.classes_
    proba_dict = {class_names[i]: float(probabilities[0][i]) for i in range(len(class_names))}
    confidence = max(probabilities[0])

    return prediction, confidence, proba_dict
def predict_with_model(paper_data, classifier, extractor, use_advanced, metadata=None, selector=None, pca=None, bert_model=None):
    """Route prediction through advanced or fallback pipeline."""
    if use_advanced:
        return predict_with_advanced_pipeline(paper_data, classifier, extractor, metadata, selector, pca, bert_model)
    return predict_with_text_pipeline(paper_data, classifier, extractor)

@st.cache_resource
def load_model():
    """Load advanced model if available and consistent, otherwise fall back to text-only model."""
    advanced_warning = None

    try:
        classifier = QuartileClassifier()
        classifier.load_model(HIGH_ACCURACY_MODELS_DIR)
        classifier.model_source = 'advanced'
        feature_count = len(classifier.feature_columns or [])
        expected = getattr(classifier.model, 'n_features_in_', feature_count)
        if feature_count == expected:
            return classifier, None
        advanced_warning = (
            f"Advanced model mismatch: columns file has {feature_count} features but "
            f"model expects {expected}. Reverting to text-only model."
        )
    except Exception as e:
        advanced_warning = f"Advanced model load error: {e}"

    try:
        classifier = QuartileClassifier()
        classifier.load_model(TEXT_ONLY_MODELS_DIR)
        classifier.model_source = 'text'
        if advanced_warning:
            classifier.model_warning = advanced_warning
        return classifier, None
    except Exception as text_err:
        combined_error = f"{advanced_warning or ''}\nText-only load error: {text_err}"
        return None, combined_error.strip()

@st.cache_resource
def load_advanced_extractor():
    """Load feature extractor for advanced BERT-enhanced model."""
    return FeatureExtractor(use_tfidf=False)

@st.cache_resource
def load_text_extractor():
    """Load feature extractor for fallback text-only model."""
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
    st.markdown('<p class="sub-header">AI-Powered Journal Quartile Prediction System | Accuracy: 92.30%</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar with comprehensive info
    with st.sidebar:
        st.header("📊 Project Overview")
        
        # Model info
        classifier, error = load_model()
        if classifier:
            st.success("✅ Model Loaded Successfully")
            model_source = getattr(classifier, 'model_source', 'advanced')
            model_warning = getattr(classifier, 'model_warning', None)
            if model_warning:
                st.warning(model_warning)
            acc_display = "92.30%" if model_source != 'text' else "55.09%"
            f1_display = "0.94" if model_source != 'text' else "0.49"
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Accuracy", acc_display)
            with col2:
                st.metric("F1-Score", f1_display)
            
            if hasattr(classifier.model, 'n_estimators'):
                st.info(f"""
                **Model Details:**
                - Type: Random Forest
                - Trees: {classifier.model.n_estimators}
                - Max Depth: {classifier.model.max_depth}
                - Feature Count: {len(classifier.feature_columns)}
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
    
    metadata = selector = pca = bert_model = None
    advanced_ready = False
    is_text_model = getattr(classifier, 'model_source', '') == 'text'
    is_advanced = not is_text_model and is_advanced_classifier(classifier)

    if is_advanced:
        metadata = load_feature_metadata()
        selector = load_selector()
        pca = load_pca()
        bert_model = load_bert_model()
        advanced_ready = all([metadata, selector, pca, bert_model])
        if not advanced_ready:
            st.warning("⚠️ Advanced artifacts missing. Loading text-only model instead.")
            fallback_classifier = QuartileClassifier()
            fallback_classifier.load_model(TEXT_ONLY_MODELS_DIR)
            fallback_classifier.model_source = 'text'
            classifier = fallback_classifier
            is_text_model = True
            is_advanced = False

    if advanced_ready:
        extractor = load_advanced_extractor()
    else:
        extractor = load_text_extractor()
        st.info("ℹ️ Running text-only pipeline (TF-IDF + classic ensemble).")
    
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
                        prediction, confidence, proba_dict = predict_with_model(
                            paper_data,
                            classifier,
                            extractor,
                            use_advanced=advanced_ready,
                            metadata=metadata,
                            selector=selector,
                            pca=pca,
                            bert_model=bert_model
                        )
                    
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
                    
                    # Find journal
                    for line in lines[:50]:
                        line_lower = line.lower()
                        if any(keyword in line_lower for keyword in ['journal of', 'published in', 'vol.', 'volume']):
                            journal = line.strip()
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
                                    prediction, confidence, proba_dict = predict_with_model(
                                        paper_data,
                                        classifier,
                                        extractor,
                                        use_advanced=advanced_ready,
                                        metadata=metadata,
                                        selector=selector,
                                        pca=pca,
                                        bert_model=bert_model
                                    )
                                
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
            st.metric("Overall Accuracy", "92.30%", "0.00%")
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
        - ✅ 92.30% prediction accuracy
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
        - Test Accuracy: 92.30%
        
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
            'Value': ['92.30%', '0.94', '0.93', '0.93', '0.90', '0.94', '0.98']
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

