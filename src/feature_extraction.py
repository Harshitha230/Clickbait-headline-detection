"""
Feature extraction for clickbait detection.
Includes stylistic, lexical, and linguistic features.
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from collections import Counter
import string

try:
    import nltk
    from nltk import pos_tag, word_tokenize
    from nltk.corpus import stopwords
except ImportError:
    print("Warning: NLTK not fully loaded. Some features may not work.")

from .utils import setup_logging

logger = setup_logging()


class StylisticFeatureExtractor:
    """
    Extracts stylistic features from headlines for clickbait detection.
    """

    def __init__(self, config: Dict):
        """
        Initialize the feature extractor.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.clickbait_keywords = config['features']['clickbait_keywords']

        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)

        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)

        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)

        self.stop_words = set(stopwords.words('english'))

    def extract_punctuation_features(self, headline: str) -> Dict[str, float]:
        """
        Extract punctuation-related features.

        Args:
            headline: Headline text

        Returns:
            Dictionary of punctuation features
        """
        features = {}

        # Count specific punctuation marks
        features['exclamation_count'] = headline.count('!')
        features['question_count'] = headline.count('?')
        features['ellipsis_count'] = headline.count('...')
        features['quotation_count'] = headline.count('"') + headline.count("'")

        # Ratios
        length = len(headline) if len(headline) > 0 else 1
        features['exclamation_ratio'] = features['exclamation_count'] / length
        features['question_ratio'] = features['question_count'] / length
        features['total_punct_ratio'] = sum(1 for c in headline if c in string.punctuation) / length

        # Multiple punctuation
        features['multiple_exclamation'] = 1 if '!!' in headline else 0
        features['multiple_question'] = 1 if '??' in headline else 0
        features['mixed_punct'] = 1 if '!?' in headline or '?!' in headline else 0

        # Ends with punctuation
        features['ends_with_exclamation'] = 1 if headline.strip().endswith('!') else 0
        features['ends_with_question'] = 1 if headline.strip().endswith('?') else 0

        return features

    def extract_capitalization_features(self, headline: str) -> Dict[str, float]:
        """
        Extract capitalization-related features.

        Args:
            headline: Headline text

        Returns:
            Dictionary of capitalization features
        """
        features = {}

        words = headline.split()
        letters = [c for c in headline if c.isalpha()]

        # Basic capitalization ratios
        if len(letters) > 0:
            features['uppercase_ratio'] = sum(1 for c in letters if c.isupper()) / len(letters)
        else:
            features['uppercase_ratio'] = 0.0

        # Fully capitalized words
        if len(words) > 0:
            capitalized_words = sum(1 for word in words if word.isupper() and len(word) > 1)
            features['all_caps_word_ratio'] = capitalized_words / len(words)
            features['all_caps_word_count'] = capitalized_words
        else:
            features['all_caps_word_ratio'] = 0.0
            features['all_caps_word_count'] = 0

        # Title case detection
        title_case_words = sum(1 for word in words if word and word[0].isupper())
        features['title_case_ratio'] = title_case_words / len(words) if len(words) > 0 else 0.0

        # All uppercase
        features['is_all_uppercase'] = 1 if headline.isupper() else 0

        return features

    def extract_lexical_features(self, headline: str) -> Dict[str, float]:
        """
        Extract lexical features (word and character level).

        Args:
            headline: Headline text

        Returns:
            Dictionary of lexical features
        """
        features = {}

        words = headline.split()

        # Length features
        features['char_length'] = len(headline)
        features['word_count'] = len(words)
        features['avg_word_length'] = np.mean([len(word) for word in words]) if words else 0.0

        # Number presence
        features['contains_number'] = 1 if any(char.isdigit() for char in headline) else 0
        features['starts_with_number'] = 1 if headline and headline[0].isdigit() else 0
        features['number_count'] = sum(1 for word in words if any(c.isdigit() for c in word))

        # Digits at the start (common in listicles: "10 Things...")
        digit_match = re.match(r'(\d+)', headline)
        features['leading_number'] = int(digit_match.group(1)) if digit_match else 0

        return features

    def extract_linguistic_features(self, headline: str) -> Dict[str, float]:
        """
        Extract linguistic features using POS tagging.

        Args:
            headline: Headline text

        Returns:
            Dictionary of linguistic features
        """
        features = {}

        try:
            # Tokenize and POS tag
            tokens = word_tokenize(headline.lower())
            pos_tags = pos_tag(tokens)

            # Count POS tags
            pos_counts = Counter(tag for word, tag in pos_tags)
            total_tags = len(pos_tags) if len(pos_tags) > 0 else 1

            # Key POS ratios
            features['noun_ratio'] = (pos_counts['NN'] + pos_counts['NNS'] +
                                     pos_counts['NNP'] + pos_counts['NNPS']) / total_tags
            features['verb_ratio'] = (pos_counts['VB'] + pos_counts['VBD'] +
                                     pos_counts['VBG'] + pos_counts['VBN'] +
                                     pos_counts['VBP'] + pos_counts['VBZ']) / total_tags
            features['adj_ratio'] = (pos_counts['JJ'] + pos_counts['JJR'] +
                                    pos_counts['JJS']) / total_tags
            features['adv_ratio'] = (pos_counts['RB'] + pos_counts['RBR'] +
                                    pos_counts['RBS']) / total_tags

            # Personal pronouns (you, your, we)
            personal_pronouns = ['you', 'your', 'we', 'our', 'yours']
            features['personal_pronoun_count'] = sum(1 for word in tokens if word in personal_pronouns)
            features['has_personal_pronoun'] = 1 if features['personal_pronoun_count'] > 0 else 0

            # Forward-referencing pronouns (this, these, that)
            forward_ref = ['this', 'these', 'that', 'those']
            features['forward_reference_count'] = sum(1 for word in tokens if word in forward_ref)
            features['has_forward_reference'] = 1 if features['forward_reference_count'] > 0 else 0

            # Superlatives and comparatives
            features['superlative_count'] = pos_counts['JJS'] + pos_counts['RBS']
            features['comparative_count'] = pos_counts['JJR'] + pos_counts['RBR']

            # Question words
            question_words = ['who', 'what', 'when', 'where', 'why', 'how', 'which']
            features['question_word_count'] = sum(1 for word in tokens if word in question_words)
            features['has_question_word'] = 1 if features['question_word_count'] > 0 else 0

            # Stopword ratio
            features['stopword_ratio'] = sum(1 for word in tokens if word in self.stop_words) / total_tags

        except Exception as e:
            logger.warning(f"Error in linguistic feature extraction: {e}")
            # Return zero features if extraction fails
            features = {
                'noun_ratio': 0.0, 'verb_ratio': 0.0, 'adj_ratio': 0.0, 'adv_ratio': 0.0,
                'personal_pronoun_count': 0, 'has_personal_pronoun': 0,
                'forward_reference_count': 0, 'has_forward_reference': 0,
                'superlative_count': 0, 'comparative_count': 0,
                'question_word_count': 0, 'has_question_word': 0,
                'stopword_ratio': 0.0
            }

        return features

    def extract_clickbait_patterns(self, headline: str) -> Dict[str, float]:
        """
        Extract features based on known clickbait patterns.

        Args:
            headline: Headline text

        Returns:
            Dictionary of pattern features
        """
        features = {}

        headline_lower = headline.lower()

        # Check for clickbait keywords
        features['clickbait_keyword_count'] = sum(
            1 for keyword in self.clickbait_keywords if keyword in headline_lower
        )
        features['has_clickbait_keyword'] = 1 if features['clickbait_keyword_count'] > 0 else 0

        # Specific pattern checks
        patterns = {
            'you_wont_believe': r'you\s+(won\'t|wont|will not)\s+believe',
            'will_shock': r'will\s+shock',
            'what_happened_next': r'what\s+happened\s+next',
            'number_will': r'\d+\s+\w+\s+will',
            'this_is_why': r'this\s+is\s+why',
            'the_reason': r'the\s+reason',
            'make_you': r'make\s+you',
            'need_to_see': r'need\s+to\s+(see|know)',
            'wait_until': r'wait\s+until',
            'find_out': r'find\s+out',
        }

        for pattern_name, pattern in patterns.items():
            features[f'pattern_{pattern_name}'] = 1 if re.search(pattern, headline_lower) else 0

        # Emotional/sensational words
        emotional_words = [
            'shocking', 'amazing', 'incredible', 'unbelievable', 'stunning',
            'mind-blowing', 'jaw-dropping', 'devastating', 'heartbreaking',
            'hilarious', 'terrifying', 'surprising'
        ]
        features['emotional_word_count'] = sum(
            1 for word in emotional_words if word in headline_lower
        )

        return features

    def extract_all_features(self, headline: str) -> Dict[str, float]:
        """
        Extract all stylistic features from a headline.

        Args:
            headline: Headline text

        Returns:
            Dictionary of all features
        """
        features = {}

        features.update(self.extract_punctuation_features(headline))
        features.update(self.extract_capitalization_features(headline))
        features.update(self.extract_lexical_features(headline))
        features.update(self.extract_linguistic_features(headline))
        features.update(self.extract_clickbait_patterns(headline))

        return features

    def extract_features_batch(self, headlines: List[str]) -> pd.DataFrame:
        """
        Extract features for a batch of headlines.

        Args:
            headlines: List of headline texts

        Returns:
            DataFrame with features for all headlines
        """
        logger.info(f"Extracting features for {len(headlines)} headlines...")

        features_list = []
        for headline in headlines:
            features = self.extract_all_features(headline)
            features_list.append(features)

        df = pd.DataFrame(features_list)
        logger.info(f"Extracted {len(df.columns)} features")

        return df

    def get_feature_names(self) -> List[str]:
        """
        Get list of all feature names.

        Returns:
            List of feature names
        """
        # Extract features from a dummy headline to get feature names
        dummy_features = self.extract_all_features("This is a sample headline!")
        return list(dummy_features.keys())


def save_features(features_df: pd.DataFrame, labels: np.ndarray, filepath: str) -> None:
    """
    Save extracted features and labels.

    Args:
        features_df: DataFrame with features
        labels: Array of labels
        filepath: Path to save file
    """
    df = features_df.copy()
    df['label'] = labels
    df.to_csv(filepath, index=False)
    logger.info(f"Saved features to {filepath}")


def load_features(filepath: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load extracted features and labels.

    Args:
        filepath: Path to features file

    Returns:
        Tuple of (features_df, labels)
    """
    df = pd.read_csv(filepath)
    labels = df['label'].values
    features_df = df.drop('label', axis=1)
    logger.info(f"Loaded features from {filepath}")
    return features_df, labels
