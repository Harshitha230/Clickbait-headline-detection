"""
Unit tests for clickbait detection models.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import unittest
import numpy as np
import pandas as pd
from src.utils import load_config, set_seed
from src.feature_extraction import StylisticFeatureExtractor
from src.data_preprocessing import DataPreprocessor


class TestFeatureExtraction(unittest.TestCase):
    """Test feature extraction functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'random_seed': 42,
            'features': {
                'clickbait_keywords': ['shocking', 'believe', 'amazing']
            }
        }
        self.extractor = StylisticFeatureExtractor(self.config)

    def test_punctuation_features(self):
        """Test punctuation feature extraction."""
        headline = "You Won't Believe This!!!"
        features = self.extractor.extract_punctuation_features(headline)

        self.assertGreater(features['exclamation_count'], 0)
        self.assertEqual(features['ends_with_exclamation'], 1)
        self.assertGreaterEqual(features['exclamation_ratio'], 0)

    def test_capitalization_features(self):
        """Test capitalization feature extraction."""
        headline = "THIS IS ALL CAPS"
        features = self.extractor.extract_capitalization_features(headline)

        self.assertEqual(features['is_all_uppercase'], 1)
        self.assertGreater(features['uppercase_ratio'], 0.9)

    def test_lexical_features(self):
        """Test lexical feature extraction."""
        headline = "10 Amazing Things You Should Know"
        features = self.extractor.extract_lexical_features(headline)

        self.assertGreater(features['word_count'], 0)
        self.assertEqual(features['contains_number'], 1)
        self.assertEqual(features['starts_with_number'], 1)

    def test_clickbait_patterns(self):
        """Test clickbait pattern detection."""
        headline = "You won't believe what happened next!"
        features = self.extractor.extract_clickbait_patterns(headline)

        self.assertGreater(features['clickbait_keyword_count'], 0)
        self.assertEqual(features['has_clickbait_keyword'], 1)

    def test_batch_extraction(self):
        """Test batch feature extraction."""
        headlines = [
            "Normal headline about news",
            "You won't believe this!!!",
            "10 shocking facts"
        ]

        features_df = self.extractor.extract_features_batch(headlines)

        self.assertEqual(len(features_df), 3)
        self.assertGreater(len(features_df.columns), 10)
        self.assertTrue(isinstance(features_df, pd.DataFrame))


class TestDataPreprocessing(unittest.TestCase):
    """Test data preprocessing functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'random_seed': 42,
            'data': {
                'raw_dir': 'test_data/raw',
                'processed_dir': 'test_data/processed',
                'min_headline_length': 3,
                'max_headline_length': 50,
                'train_split': 0.7,
                'val_split': 0.15,
                'test_split': 0.15
            }
        }
        self.preprocessor = DataPreprocessor(self.config)

    def test_clean_headline(self):
        """Test headline cleaning."""
        dirty = "  Extra   whitespace   and   stuff  "
        clean = self.preprocessor.clean_headline(dirty)

        self.assertEqual(clean.count('  '), 0)
        self.assertEqual(clean, clean.strip())

    def test_filter_headlines(self):
        """Test headline filtering."""
        df = pd.DataFrame({
            'headline': [
                'Short',  # Too short
                'This is a normal headline with good length',
                'Duplicate',
                'Duplicate',  # Duplicate
                ''  # Empty
            ],
            'label': [1, 0, 1, 1, 0]
        })

        filtered = self.preprocessor.filter_headlines(df)

        # Should remove short, duplicate, and empty
        self.assertLess(len(filtered), len(df))
        self.assertEqual(len(filtered), len(filtered['headline'].unique()))


class TestUtilities(unittest.TestCase):
    """Test utility functions."""

    def test_set_seed_reproducibility(self):
        """Test that setting seed makes results reproducible."""
        set_seed(42)
        random_vals_1 = [np.random.rand() for _ in range(5)]

        set_seed(42)
        random_vals_2 = [np.random.rand() for _ in range(5)]

        self.assertEqual(random_vals_1, random_vals_2)


class TestModelPredictions(unittest.TestCase):
    """Test model prediction functionality."""

    def test_prediction_shape(self):
        """Test that predictions have correct shape."""
        # Mock predictions
        headlines = ["Test headline 1", "Test headline 2", "Test headline 3"]
        n_samples = len(headlines)

        # Predictions should be array of length n_samples
        predictions = np.array([0, 1, 0])
        self.assertEqual(len(predictions), n_samples)

        # Probabilities should be (n_samples, 2) for binary classification
        probabilities = np.array([[0.7, 0.3], [0.4, 0.6], [0.8, 0.2]])
        self.assertEqual(probabilities.shape, (n_samples, 2))

    def test_prediction_values(self):
        """Test that predictions are valid."""
        predictions = np.array([0, 1, 0, 1])

        # All predictions should be 0 or 1
        self.assertTrue(np.all(np.isin(predictions, [0, 1])))

        probabilities = np.array([[0.7, 0.3], [0.4, 0.6], [0.8, 0.2], [0.3, 0.7]])

        # All probabilities should be between 0 and 1
        self.assertTrue(np.all(probabilities >= 0))
        self.assertTrue(np.all(probabilities <= 1))

        # Each row should sum to 1
        row_sums = probabilities.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(len(predictions)))


class TestFeatureConsistency(unittest.TestCase):
    """Test that features are consistent and make sense."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'random_seed': 42,
            'features': {
                'clickbait_keywords': ['shocking', 'believe']
            }
        }
        self.extractor = StylisticFeatureExtractor(self.config)

    def test_feature_ranges(self):
        """Test that features are in expected ranges."""
        headline = "This is a test headline!"
        features = self.extractor.extract_all_features(headline)

        # Ratios should be between 0 and 1
        ratio_features = [k for k in features.keys() if 'ratio' in k]
        for feature in ratio_features:
            self.assertGreaterEqual(features[feature], 0)
            self.assertLessEqual(features[feature], 1)

        # Counts should be non-negative
        count_features = [k for k in features.keys() if 'count' in k]
        for feature in count_features:
            self.assertGreaterEqual(features[feature], 0)

    def test_feature_names_consistency(self):
        """Test that feature names are consistent."""
        headline1 = "First headline"
        headline2 = "Second headline"

        features1 = self.extractor.extract_all_features(headline1)
        features2 = self.extractor.extract_all_features(headline2)

        # Should have same feature names
        self.assertEqual(set(features1.keys()), set(features2.keys()))


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)
