# Data Directory

This directory contains the **Clickbait Challenge 2017** dataset used for training and evaluating the clickbait detection models.

## ⚠️ Dataset Not Included

The dataset is NOT included in this repository due to size (~2GB). You must download it separately.

### Download Instructions

1. **Download** from: https://webis.de/data/webis-clickbait-17.html
2. **Extract** the ZIP files
3. **Place** the three folders in `data/raw/`:
   - `clickbait17-train-170331/`
   - `clickbait17-validation-170630/`
   - `clickbait17-test-170720/`
4. **Run** `python train_models.py --prepare-data` to preprocess

## Directory Structure

```
data/
├── raw/                                    # Original Clickbait Challenge 2017 data
│   ├── clickbait17-train-170331/          # Training set
│   │   ├── instances.jsonl                # Headlines and metadata
│   │   ├── truth.jsonl                    # Labels
│   │   └── media/                         # Images (not used)
│   ├── clickbait17-validation-170630/     # Validation set
│   │   ├── instances.jsonl
│   │   ├── truth.jsonl
│   │   └── media/
│   └── clickbait17-test-170720/           # Test set
│       ├── instances.jsonl
│       ├── truth.jsonl
│       └── media/
│
└── processed/                              # Processed and feature-extracted data
    ├── train.csv                          # Processed training set
    ├── val.csv                            # Processed validation set
    ├── test.csv                           # Processed test set
    ├── features_train.csv                 # Extracted stylistic features (train)
    ├── features_val.csv                   # Extracted stylistic features (val)
    └── features_test.csv                  # Extracted stylistic features (test)
```

## Dataset: Clickbait Challenge 2017

### Source

- **Official Website**: https://webis.de/data/clickbait-challenge-2017.html
- **Citation**: Potthast et al. (2017). "A Stylometric Inquiry into Hyperpartisan and Fake News"
- **License**: Academic use

### Statistics

| Split | Total | Clickbait | Legitimate | Clickbait % |
|-------|-------|-----------|------------|-------------|
| Train | 27,249 | 6,225 | 21,024 | 22.8% |
| Validation | 5,839 | 1,334 | 4,505 | 22.8% |
| Test | 5,840 | 1,334 | 4,506 | 22.8% |
| **Total** | **38,928** | **8,893** | **30,035** | **22.8%** |

### Data Format

#### Raw Data (`instances.jsonl`)

Each line contains a JSON object with:
- `id`: Unique identifier
- `postText`: The headline/post text (what we use for classification)
- `targetTitle`: Title of the linked article
- `targetDescription`: Description of the linked article
- `targetKeywords`: Keywords
- `targetParagraphs`: Article paragraphs
- `targetCaptions`: Image captions

#### Raw Labels (`truth.jsonl`)

Each line contains:
- `id`: Matches instance id
- `truthMean`: Average clickbait score (0-1)
- `truthMedian`: Median clickbait score
- `truthMode`: Mode clickbait score
- `truthClass`: Binary classification ("clickbait" or "no-clickbait")

#### Processed Data (`train.csv`, `val.csv`, `test.csv`)

Simplified format with two columns:
- `headline`: Cleaned headline text
- `label`: Binary label (0 = Legitimate, 1 = Clickbait)

### Class Imbalance

The dataset has a ~23% clickbait rate (imbalanced). This is handled by:

- **Baseline Model**: `class_weight='balanced'` in Logistic Regression
- **Neural Models**: Weighted CrossEntropyLoss
  - Legitimate weight: 0.65
  - Clickbait weight: 2.19

## Feature Extraction

The `features_*.csv` files contain 50 hand-crafted stylistic features:

### Feature Categories

| Category | # Features | Examples |
|----------|------------|----------|
| Punctuation | 8 | exclamation_count, question_count, ellipsis_count |
| Capitalization | 6 | uppercase_ratio, all_caps_word_count |
| Lexical | 10 | word_count, char_length, avg_word_length |
| Linguistic | 15 | noun_ratio, verb_ratio, pronoun_count |
| Clickbait Patterns | 11 | clickbait_keyword_count, forward_reference_count |

### Top Predictive Features

1. `has_forward_reference` - Highest correlation with clickbait
2. `superlative_count` - Words like "best", "worst", "most"
3. `exclamation_count` - Emotional punctuation
4. `clickbait_pattern_score` - Known clickbait phrases
5. `question_word_count` - "What", "Why", "How" questions

## Preprocessing Pipeline

When you run `python train_models.py --prepare-data`:

1. **Load JSONL files** from raw directories
2. **Extract headlines** from `postText` field
3. **Clean text**:
   - Normalize whitespace
   - Remove URLs
   - Strip leading/trailing spaces
4. **Convert labels** from `truthClass` to binary (0/1)
5. **Filter invalid entries**:
   - Remove empty headlines
   - Remove headlines < 3 words or > 100 words
   - Remove duplicates
6. **Save** to `processed/` directory

## Using the Data

### Load Processed Data

```python
import pandas as pd

train_df = pd.read_csv('data/processed/train.csv')
val_df = pd.read_csv('data/processed/val.csv')
test_df = pd.read_csv('data/processed/test.csv')

print(f"Training: {len(train_df)} samples")
print(f"Validation: {len(val_df)} samples")
print(f"Test: {len(test_df)} samples")
```

### Load Features

```python
from src.feature_extraction import load_features

X_train, y_train = load_features('data/processed/features_train.csv')
X_test, y_test = load_features('data/processed/features_test.csv')

print(f"Feature shape: {X_train.shape}")  # (27249, 50)
```

## References

- Potthast, M., Kiesel, J., Reinartz, K., Bevendorff, J., & Stein, B. (2018). A Stylometric Inquiry into Hyperpartisan and Fake News. ACL 2018.
- Clickbait Challenge 2017: https://www.clickbait-challenge.org/

---

**Note**: The `media/` folders contain images associated with posts but are not used in this text-only classification project.
