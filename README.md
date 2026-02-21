# ML Security Analysis Project

Complete implementation of 10 machine learning algorithms (items 41-50) on company security dataset.

## Dataset Overview
- **Source**: `data/Data.csv`
- **Records**: 45 companies
- **Sectors**: Banking, Hospitality, Health Care
- **Target Variables**:
  - `Security_Invest`: Security investment amount (thousand $)
  - `Stock_Market`: Stock market entry (Yes/No)

## Quick Start (2 minutes)

### Prerequisites
- Python 3.9+
- Existing virtual environment from `telecom-support-nlp` project

### Execution Steps
# 1. Clone this project structure (if not already copied)
cp -r ../telecom-support-nlp ml-security-analysis
cd ml-security-analysis

# 2. Replace data file
cp /path/to/Data.csv data/

# 3. In PyCharm:
- Open project folder
- Settings → Project → Python Interpreter
- Add → Existing environment → Select ../telecom-support-nlp/.venv/bin/python

# 4. Run full pipeline
python main.py

# 5. Or run quick demo
python demo_simple.py

## 6. Project Structure
bash
```
ml-security-analysis/
├── data/
│   └── Data.csv                  # 45 companies dataset
├── src/
│   ├── data_loader.py            # CSV loading & validation
│   ├── preprocessing.py          # Feature engineering & encoding
│   ├── model.py                  # All 10 ML algorithms (41-50)
│   ├── utils.py                  # Result saving & model persistence
│   └── visualization.py          # Publication-quality figures
├── reports/
│   ├── executive_summary.txt     # Human-readable results summary
│   └── figures/
│       ├── fig_41_linear_reg.png
│       ├── fig_42_multi_linear.png
│       ├── fig_43_logistic.png
│       ├── fig_44_multi_logistic.png
│       ├── fig_45_48_knn.png
│       ├── fig_49_decision_tree.png
│       └── fig_50_random_forest.png
├── outputs/
│   └── best_model.joblib         # Random Forest (92.31% accuracy)
├── main.py                       # Full pipeline execution
├── demo_simple.py                # Quick 10-second demo
├── requirements.txt              # Dependencies (same as telecom project)
└── README.md                     # This file
```