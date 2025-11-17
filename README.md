# Research Paper Quartile Classification System

A machine learning system that classifies research papers into journal quartiles (Q1, Q2, Q3, Q4) based on their features.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model (Using Balanced Dataset)
```bash
python train_with_enhanced_csv.py
```

This will:
- Load the enhanced journal database (32,048 journals)
- Use the balanced paper dataset (2,166 papers)
- Train a Random Forest classifier with SMOTE balancing
- Save the trained model to `models/`

### 3. Test the Model
```bash
python example_usage.py
```

### 4. Start the API Server
```bash
python src/api/prediction_api.py
```

Then access the API at `http://localhost:5000`

## Current Dataset

- **Journal Database**: 32,048 journals (merged from old + new datasets)
- **Paper Dataset**: 2,166 papers (balanced distribution)
  - Q1: 35.0%
  - Q2: 31.7%
  - Q3: 19.7%
  - Q4: 13.3%

## Model Performance

- **Accuracy**: 87.50%
- **Q1 F1-Score**: 0.89
- **Q2 F1-Score**: 0.82
- **Q3 F1-Score**: 0.88
- **Q4 F1-Score**: 0.97

## File Structure

```
mini/
├── config.py                    # Configuration settings
├── train_with_enhanced_csv.py   # Main training script (USE THIS)
├── run_pipeline.py              # Full pipeline (collect + train)
├── example_usage.py             # Example predictions
├── src/                         # Source code
│   ├── api/                    # REST API
│   ├── data_processing/         # Data collection & processing
│   ├── features/                # Feature extraction
│   └── models/                 # Model training
├── data/
│   ├── processed/
│   │   ├── journal_quartile_db.json        # Active journal database
│   │   └── labeled_papers_balanced.json    # Balanced paper dataset
│   └── sjrdata/
│       └── merged_journals_from_parquet.csv # Source journal data
└── models/                      # Trained models
```

## Important Notes

- **Always use `train_with_enhanced_csv.py`** - This uses the balanced dataset automatically
- The balanced dataset is located at `data/processed/labeled_papers_balanced.json`
- The journal database is at `data/processed/journal_quartile_db.json`

## API Usage

Once the API is running, you can make predictions:

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Machine Learning in Healthcare",
    "abstract": "This paper explores...",
    "authors": ["John Doe", "Jane Smith"],
    "journal": "Nature Medicine"
  }'
```

## Troubleshooting

If you get errors about missing datasets:
1. Make sure `data/processed/labeled_papers_balanced.json` exists
2. If not, run `python run_pipeline.py` first to collect papers
3. Then run `python train_with_enhanced_csv.py` to train

