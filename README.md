# Clickbait Headline Detector

A comprehensive NLP project for classifying news headlines as **Clickbait** or **Legitimate** using machine learning and transformer-based approaches.

**MSML641 - Natural Language Processing | Final Project**

**Authors:** Harshitha Murali, Sriniketh Shankar, Pradeep Yellapu, Girik Tripathi  
**Institution:** University of Maryland, College Park

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Models](#models)
- [Usage](#usage)
- [Evaluation](#evaluation)
- [Results](#results)
- [Interactive Interface](#interactive-interface)
- [Ethical Considerations](#ethical-considerations)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)

---

## Overview

This project implements and compares **four approaches** to clickbait detection on the **Clickbait Challenge 2017** dataset (38,928 real-world headlines):

| Model | Type | Best For |
|-------|------|----------|
| **Baseline** | Logistic Regression + 50 stylistic features | Speed, Interpretability |
| **DistilBERT** | 66M parameter transformer | High Precision (69.01%) |
| **RoBERTa** | 124M parameter transformer | Best Accuracy (84.98%) |
| **Twitter-RoBERTa** | Pre-trained on 124M tweets | Best Recall (82.76%), ROC-AUC (89.88%) |

### What is Clickbait?

Clickbait refers to sensationalized headlines designed to attract clicks through:
- **Emotional manipulation**: "You won't believe..."
- **Curiosity gaps**: "What happened next will shock you"
- **Misleading claims**: Exaggerated or false promises
- **Listicles**: "10 shocking facts..."

### Project Goals

- Compare traditional feature-based ML vs. transformer-based deep learning
- Evaluate domain-specific pre-training (Twitter-RoBERTa)
- Conduct thorough quantitative and qualitative evaluation
- Provide interpretable error analysis and ablation studies
- Address ethical considerations in content classification
- Deliver interactive demo for practical usage

---

## Key Results

### Performance Summary

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Baseline (LR) | 0.7818 | 0.5161 | 0.7204 | 0.6014 | 0.8343 |
| DistilBERT | 0.8457 | **0.6901** | 0.5892 | 0.6357 | 0.8642 |
| **RoBERTa** | **0.8498** | 0.6756 | 0.6589 | **0.6672** | 0.8896 |
| Twitter-RoBERTa | 0.8142 | 0.5636 | **0.8276** | 0.6705 | **0.8988** |

### Key Findings

1. **RoBERTa achieves best accuracy (84.98%)** with balanced precision-recall
2. **Twitter-RoBERTa excels at catching clickbait** (82.76% recall) due to domain-specific pre-training
3. **DistilBERT minimizes false alarms** with highest precision (69.01%)
4. **Forward references** ("this", "here") are the most predictive clickbait feature
5. **Regularization reduces overfitting**: Twitter-RoBERTa has only 3% generalization gap vs. ~9.5% for others

---

## Installation

### Requirements

- Python 3.8+
- 8GB+ RAM (16GB recommended for transformer models)
- GPU optional (speeds up neural model training)

### Setup

```bash
# 1. Clone the repository
git clone <repository-url>
cd clickbait-detector

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR: venv\Scripts\activate  # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger'); nltk.download('stopwords')"

# 5. Download the Clickbait Challenge 2017 dataset
# Download from: https://webis.de/data/webis-clickbait-17.html
# Extract and place folders in data/raw/:
#   - clickbait17-train-170331/
#   - clickbait17-validation-170630/
#   - clickbait17-test-170720/

# 6. Verify setup
python verify_setup.py
```

### Dataset Download

**⚠️ Important**: The Clickbait Challenge 2017 dataset (~2GB) is NOT included in this repository.

1. **Download** from: https://webis.de/data/webis-clickbait-17.html
2. **Extract** the three folders into `data/raw/`:
   ```
   data/raw/
   ├── clickbait17-train-170331/
   │   ├── instances.jsonl
   │   └── truth.jsonl
   ├── clickbait17-validation-170630/
   │   ├── instances.jsonl
   │   └── truth.jsonl
   └── clickbait17-test-170720/
       ├── instances.jsonl
       └── truth.jsonl
   ```
3. **Train models** with `python train_models.py --all`

### Quick Setup Scripts

**Linux/Mac:**
```bash
chmod +x quick_start.sh && ./quick_start.sh
```

**Windows:**
```cmd
quick_start.bat
```

---

## Quick Start

### Train All Models (Full Pipeline)

```bash
python train_models.py --all
```

This runs the complete pipeline (~30-45 minutes):
1. Load Clickbait Challenge 2017 dataset
2. Extract 50 stylistic features
3. Train baseline Logistic Regression
4. Train DistilBERT neural model
5. Perform error analysis
6. Generate all visualizations

### Train Individual Components

```bash
# Prepare data only
python train_models.py --prepare-data

# Train baseline model
python train_models.py --train-baseline

# Train specific neural model
python train_models.py --train-neural --neural-model roberta
python train_models.py --train-neural --neural-model twitter-roberta
python train_models.py --train-neural --neural-model distilbert

# Use subset for faster training (50% of data)
python train_models.py --train-neural --neural-model roberta --sample-fraction 0.5

# Run ablation study
python train_models.py --train-baseline --ablation

# Error analysis
python train_models.py --error-analysis
```

### Generate Visualizations

```bash
python analysis.py
```

### Launch Interactive Interface

```bash
python app/gradio_app.py
# Access at: http://localhost:7860
```

---

## Project Structure

```
clickbait-detector/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── config.yaml                        # Configuration settings
├── train_models.py                    # Main training script
├── analysis.py                        # Visualization generation
├── verify_setup.py                    # Setup verification script
│
├── data/
│   ├── raw/                           # Clickbait Challenge 2017 data
│   │   ├── clickbait17-train-170331/
│   │   ├── clickbait17-validation-170630/
│   │   └── clickbait17-test-170720/
│   ├── processed/                     # Processed splits and features
│   └── README.md                      # Data documentation
│
├── src/                               # Source code
│   ├── __init__.py
│   ├── utils.py                       # Utility functions
│   ├── data_preprocessing.py          # Data loading and cleaning
│   ├── feature_extraction.py          # Stylistic feature extraction
│   ├── baseline_model.py              # Logistic Regression model
│   ├── neural_model.py                # Transformer models
│   └── evaluation.py                  # Evaluation and analysis
│
├── models/                            # Saved trained models
│   ├── baseline_lr.pkl                # Baseline model
│   ├── distilbert_50pct_model/        # DistilBERT model
│   ├── roberta_model/                 # RoBERTa model
│   └── twitter_roberta_model/         # Twitter-RoBERTa model
│
├── results/                           # Results and outputs
│   ├── figures/                       # All visualizations (10 figures)
│   ├── metrics/                       # JSON/CSV metrics
│   ├── error_analysis/                # Error analysis results
│   └── QUALITATIVE_ANALYSIS.md        # Qualitative evaluation
│
├── app/                               # Web interface
│   └── gradio_app.py                  # Gradio application
│
├── tests/                             # Unit tests
│   └── test_models.py
│
├── ETHICAL_CONSIDERATIONS.md          # Detailed ethics analysis
├── quick_start.sh                     # Quick start script (Linux/Mac)
├── quick_start.bat                    # Quick start script (Windows)
└── LICENSE                            # License file
```

---

## Dataset

### Clickbait Challenge 2017

We use the official **Clickbait Challenge 2017** dataset containing real social media headlines with crowdsourced annotations.

| Split | Total | Clickbait | Legitimate | Clickbait % |
|-------|-------|-----------|------------|-------------|
| Train | 27,249 | 6,225 | 21,024 | 22.8% |
| Validation | 5,839 | 1,334 | 4,505 | 22.8% |
| Test | 5,840 | 1,334 | 4,506 | 22.8% |
| **Total** | **38,928** | **8,893** | **30,035** | **22.8%** |

### Class Imbalance Handling

- **Baseline**: `class_weight='balanced'` in Logistic Regression
- **Neural Models**: Weighted CrossEntropyLoss (0.65 for legitimate, 2.19 for clickbait)

---

## Models

### 1. Baseline: Logistic Regression

**50 hand-crafted stylistic features** in 5 categories:

| Category | # Features | Examples |
|----------|------------|----------|
| Punctuation | 8 | Exclamation marks, question marks, ellipsis |
| Capitalization | 6 | ALL CAPS ratio, title case detection |
| Lexical | 10 | Word count, character length, avg word length |
| Linguistic | 15 | POS tag ratios, pronoun density, superlatives |
| Clickbait Patterns | 11 | "won't believe", forward references |

**Top 5 Most Important Features:**
1. `has_forward_reference` (0.847)
2. `superlative_count` (0.623)
3. `exclamation_count` (0.589)
4. `clickbait_pattern_score` (0.534)
5. `question_word_count` (0.478)

### 2. DistilBERT (66M parameters)

- Pre-trained on Wikipedia + Books
- Fine-tuned for binary classification
- **Best for**: Minimizing false positives (highest precision)

### 3. RoBERTa (124M parameters)

- Pre-trained on 160GB text
- Optimized BERT pre-training
- **Best for**: Production systems (best accuracy)

### 4. Twitter-RoBERTa (124M parameters)

- Pre-trained on **124 million tweets**
- Captures informal language, hashtags, social media conventions
- **Best for**: Social media content, catching most clickbait (highest recall)

### Model Selection Guide

| Use Case | Recommended Model | Reason |
|----------|-------------------|--------|
| Production system | RoBERTa | Best balanced accuracy (84.98%) |
| Minimize false alarms | DistilBERT | Highest precision (69.01%) |
| Catch most clickbait | Twitter-RoBERTa | Highest recall (82.76%) |
| Real-time/interpretable | Baseline | Fast inference, explainable features |
| Social media content | Twitter-RoBERTa | Domain-specific pre-training |

---

## Usage

### Python API

```python
from src.utils import load_config
from src.baseline_model import BaselineClickbaitDetector
from src.neural_model import NeuralClickbaitDetector
from src.feature_extraction import StylisticFeatureExtractor

# Load config
config = load_config("config.yaml")

# === Baseline Model ===
feature_extractor = StylisticFeatureExtractor(config)
baseline = BaselineClickbaitDetector(config)
baseline.load("models/baseline_lr.pkl")

headlines = ["You won't believe this!", "Fed announces rate decision"]
features = feature_extractor.extract_features_batch(headlines)
predictions = baseline.predict(features)
probabilities = baseline.predict_proba(features)

# === Neural Model ===
neural = NeuralClickbaitDetector(config, model_name="roberta-base")
neural.load("models/roberta_model")

predictions = neural.predict(headlines)
probabilities = neural.predict_proba(headlines)
```

### Configuration

Edit `config.yaml` to customize:
- Dataset paths and splits
- Feature extraction settings
- Model hyperparameters (learning rate, epochs, batch size)
- Evaluation metrics

---

## Evaluation

### Metrics

- **Accuracy**: Overall classification correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

### Statistical Significance

McNemar's test confirms significant differences between models (p < 0.001).

### Ablation Study Results

| Features Removed | F1 Score | Δ F1 |
|------------------|----------|------|
| All features | 0.6014 | — |
| − Clickbait patterns | 0.5623 | -0.0391 |
| − Linguistic features | 0.5801 | -0.0213 |
| − Punctuation | 0.5912 | -0.0102 |
| − Capitalization | 0.5978 | -0.0036 |
| − Lexical features | 0.5956 | -0.0058 |

**Insight**: Clickbait-specific patterns (forward references, known phrases) contribute most to performance.

### Overfitting Analysis

| Model | Train Acc | Test Acc | Gap |
|-------|-----------|----------|-----|
| DistilBERT | 0.9438 | 0.8457 | 0.0981 |
| RoBERTa | 0.9438 | 0.8498 | 0.0940 |
| Twitter-RoBERTa | 0.8443 | 0.8142 | **0.0301** |

Twitter-RoBERTa's stronger regularization (lower LR, higher dropout, weight decay) results in better generalization.

---

## Results

### Generated Visualizations

All figures saved to `results/figures/`:

1. `metrics_comparison_all_models.png` - Performance metrics bar chart
2. `roc_curves_all_models.png` - ROC curves with AUC scores
3. `precision_recall_curves_all_models.png` - PR curves
4. `confusion_matrices_all_models.png` - Confusion matrices
5. `overfitting_analysis.png` - Train vs Test accuracy
6. `feature_importance.png` - Top 20 baseline features
7. `error_analysis.png` - FP/FN distributions
8. `radar_chart.png` - Multi-dimensional comparison
9. `model_summary_table.png` - Visual model guide
10. `training_history.png` - Loss/accuracy curves

### Error Analysis

**False Positives** (Legitimate → Clickbait):
- List format content triggers false alarms
- Entertainment news with superlatives ("incredible", "amazing")
- Informal language in legitimate lifestyle articles

**False Negatives** (Clickbait → Legitimate):
- Sophisticated clickbait mimics news structure
- Scientific-sounding clickbait ("studies show...")
- Political clickbait using formal framing

---

## Interactive Interface

### Gradio Web Application

```bash
python app/gradio_app.py
# Options:
#   --share     Create public link
#   --port PORT Specify port (default: 7860)
```

**Features**:
- Single headline analysis with all 4 models
- Confidence scores and probability distributions
- Feature importance visualization
- Model comparison dashboard

---

## Ethical Considerations

See `ETHICAL_CONSIDERATIONS.md` for comprehensive analysis.

### Key Points

**Dual Use**: Technology could theoretically generate more effective clickbait.

**Bias Concerns**: Models may exhibit bias toward certain topics, writing styles, or news domains.

**False Positive Impact**: Legitimate content flagged as clickbait could harm content creators.

**Recommendations**:
- Use as decision support, not automatic filtering
- Provide explanations with predictions
- Allow appeals for false positives
- Regular human oversight

---

## Troubleshooting

### Common Issues

**Out of Memory (GPU)**:
```yaml
# In config.yaml, reduce batch size:
neural:
  batch_size: 8  # Reduce from 16
```

**NLTK Data Missing**:
```bash
python -c "import nltk; nltk.download('all')"
```

**Model Not Found**:
```bash
# Train models first
python train_models.py --train-baseline --train-neural
```

**Slow Training**:
- Use GPU if available
- Use `--sample-fraction 0.5` for faster experiments
- Use DistilBERT instead of RoBERTa for speed

---

## Citation

```bibtex
@misc{clickbait-detector-2024,
  author = {Murali, Harshitha and Shankar, Sriniketh and Yellapu, Pradeep and Tripathi, Girik},
  title = {Clickbait Headline Detection: A Comparative Study of Traditional and Transformer-Based Approaches},
  year = {2024},
  course = {MSML641 - Natural Language Processing},
  institution = {University of Maryland, College Park}
}
```

---

## Acknowledgments

- **Clickbait Challenge 2017**: Potthast et al. for the dataset
- **Hugging Face**: Transformers library and pre-trained models
- **TweetEval**: Barbieri et al. for Twitter-RoBERTa
- **Gradio**: Interactive interface framework

---

## License

This project is for academic purposes. See LICENSE file for details.
