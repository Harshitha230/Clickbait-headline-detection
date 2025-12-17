"""
Data acquisition and preprocessing for clickbait detection.
Uses the Clickbait Challenge 2017 dataset.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import re

from .utils import ensure_dir, save_json, load_json, setup_logging

logger = setup_logging()


class DataPreprocessor:
    """
    Handles data loading, cleaning, and preprocessing for clickbait detection.
    Uses the Clickbait Challenge 2017 dataset.
    """

    def __init__(self, config: Dict):
        """
        Initialize the data preprocessor.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.raw_dir = config['data']['raw_dir']
        self.processed_dir = config['data']['processed_dir']
        self.min_length = config['data']['min_headline_length']
        self.max_length = config['data']['max_headline_length']
        self.seed = config['random_seed']

        ensure_dir(self.raw_dir)
        ensure_dir(self.processed_dir)

        # Clickbait Challenge 2017 folder names
        self.clickbait17_folders = {
            'train': 'clickbait17-train-170331',
            'validation': 'clickbait17-validation-170630',
            'test': 'clickbait17-test-170720'
        }

    def _load_clickbait17_split(self, split_name: str) -> pd.DataFrame:
        """
        Load a single split from the Clickbait Challenge 2017 dataset.

        Args:
            split_name: One of 'train', 'validation', or 'test'

        Returns:
            DataFrame with 'headline' and 'label' columns
        """
        folder_name = self.clickbait17_folders[split_name]
        folder_path = os.path.join(self.raw_dir, folder_name)

        instances_path = os.path.join(folder_path, 'instances.jsonl')
        truth_path = os.path.join(folder_path, 'truth.jsonl')

        if not os.path.exists(instances_path) or not os.path.exists(truth_path):
            raise FileNotFoundError(
                f"Clickbait Challenge 2017 data not found at {folder_path}. "
                f"Please download and place the data in {self.raw_dir}"
            )

        # Load instances (headlines)
        instances = {}
        with open(instances_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                post_id = item['id']
                # Get the headline from postText (it's a list, take the first element)
                if item.get('postText') and len(item['postText']) > 0:
                    headline = item['postText'][0]
                else:
                    # Fallback to targetTitle if postText is empty
                    headline = item.get('targetTitle', '')
                instances[post_id] = headline

        # Load labels (truth)
        labels = {}
        with open(truth_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                post_id = item['id']
                # truthClass is "clickbait" or "no-clickbait"
                label = 1 if item['truthClass'] == 'clickbait' else 0
                labels[post_id] = label

        # Combine instances and labels
        data = []
        for post_id, headline in instances.items():
            if post_id in labels and headline:  # Only include if we have both
                data.append({
                    'id': post_id,
                    'headline': headline,
                    'label': labels[post_id]
                })

        df = pd.DataFrame(data)
        logger.info(f"Loaded {len(df)} samples from {split_name} split")
        return df

    def load_clickbait17_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all splits from Clickbait Challenge 2017 dataset.

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Loading Clickbait Challenge 2017 dataset...")

        train_df = self._load_clickbait17_split('train')
        val_df = self._load_clickbait17_split('validation')
        test_df = self._load_clickbait17_split('test')

        logger.info(f"Total loaded - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        return train_df, val_df, test_df

    def clean_headline(self, headline: str) -> str:
        """
        Clean a headline by removing extra whitespace and normalizing.

        Args:
            headline: Raw headline text

        Returns:
            Cleaned headline
        """
        if not isinstance(headline, str):
            return ""
        
        # Remove extra whitespace
        headline = re.sub(r'\s+', ' ', headline)
        headline = headline.strip()

        # Remove URLs
        headline = re.sub(r'http\S+|www\.\S+', '', headline)

        # Remove excessive punctuation (keep reasonable amounts)
        headline = re.sub(r'([!?.]){4,}', r'\1\1\1', headline)

        # Remove RT prefix (retweets)
        headline = re.sub(r'^RT\s+@\w+:\s*', '', headline)

        # Remove @mentions at the start
        headline = re.sub(r'^@\w+\s*', '', headline)

        return headline.strip()

    def filter_headlines(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter headlines based on length and quality criteria.

        Args:
            df: DataFrame with headlines

        Returns:
            Filtered DataFrame
        """
        initial_count = len(df)

        # Remove empty headlines
        df = df[df['headline'].str.len() > 0]

        # Remove very short headlines (less than 10 characters)
        df = df[df['headline'].str.len() > 10]

        # Remove duplicates based on headline
        df = df.drop_duplicates(subset=['headline'])

        # Filter by word count
        df['word_count'] = df['headline'].str.split().str.len()
        df = df[
            (df['word_count'] >= self.min_length) &
            (df['word_count'] <= self.max_length)
        ]
        df = df.drop('word_count', axis=1)

        logger.info(f"Filtered {initial_count - len(df)} samples. Remaining: {len(df)}")
        return df.reset_index(drop=True)

    def preprocess_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Complete preprocessing pipeline: load, clean, filter data from Clickbait Challenge 2017.
        
        NOTE: The original Clickbait Challenge 2017 dataset has an unusual split where
        validation and test sets are much larger than training. We combine all data
        and re-split with proper ratios (70/15/15).

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Starting data preprocessing pipeline...")

        # Load Clickbait Challenge 2017 data (all splits)
        orig_train_df, orig_val_df, orig_test_df = self.load_clickbait17_data()

        # Combine all data for proper re-splitting
        logger.info("Combining all data for proper train/val/test split...")
        all_data = pd.concat([orig_train_df, orig_val_df, orig_test_df], ignore_index=True)
        logger.info(f"Total combined samples: {len(all_data)}")

        # Clean headlines
        logger.info("Cleaning headlines...")
        all_data['headline'] = all_data['headline'].apply(self.clean_headline)

        # Filter
        logger.info("Filtering headlines...")
        all_data = self.filter_headlines(all_data)

        # Remove duplicates across all data
        initial_count = len(all_data)
        all_data = all_data.drop_duplicates(subset=['headline'])
        logger.info(f"Removed {initial_count - len(all_data)} duplicate headlines")

        # Log overall class distribution
        logger.info(f"Total class distribution:\n{all_data['label'].value_counts()}")
        logger.info(f"Clickbait ratio: {all_data['label'].mean():.2%}")

        # Re-split with proper ratios using stratification
        train_ratio = self.config['data']['train_split']
        val_ratio = self.config['data']['val_split']
        test_ratio = self.config['data']['test_split']
        
        logger.info(f"Re-splitting data with ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")

        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            all_data,
            test_size=(val_ratio + test_ratio),
            random_state=self.seed,
            stratify=all_data['label']
        )

        # Second split: val vs test
        val_size_adjusted = val_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_size_adjusted),
            random_state=self.seed,
            stratify=temp_df['label']
        )

        # Reset indices
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        # Log final distributions
        logger.info(f"\n{'='*50}")
        logger.info("FINAL DATA SPLIT:")
        logger.info(f"{'='*50}")
        logger.info(f"Train: {len(train_df)} samples ({100*len(train_df)/len(all_data):.1f}%)")
        logger.info(f"  - Legitimate: {(train_df['label']==0).sum()}")
        logger.info(f"  - Clickbait: {(train_df['label']==1).sum()}")
        logger.info(f"Val: {len(val_df)} samples ({100*len(val_df)/len(all_data):.1f}%)")
        logger.info(f"  - Legitimate: {(val_df['label']==0).sum()}")
        logger.info(f"  - Clickbait: {(val_df['label']==1).sum()}")
        logger.info(f"Test: {len(test_df)} samples ({100*len(test_df)/len(all_data):.1f}%)")
        logger.info(f"  - Legitimate: {(test_df['label']==0).sum()}")
        logger.info(f"  - Clickbait: {(test_df['label']==1).sum()}")
        logger.info(f"{'='*50}")

        # Save processed data
        train_path = os.path.join(self.processed_dir, "train.csv")
        val_path = os.path.join(self.processed_dir, "val.csv")
        test_path = os.path.join(self.processed_dir, "test.csv")

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        logger.info(f"Saved processed data to {self.processed_dir}")

        return train_df, val_df, test_df

    def load_processed_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load previously processed data.

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        train_path = os.path.join(self.processed_dir, "train.csv")
        val_path = os.path.join(self.processed_dir, "val.csv")
        test_path = os.path.join(self.processed_dir, "test.csv")

        if not all(os.path.exists(p) for p in [train_path, val_path, test_path]):
            logger.info("Processed data not found. Running preprocessing...")
            return self.preprocess_data()

        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)

        logger.info(f"Loaded processed data - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        return train_df, val_df, test_df

    def get_data_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Calculate statistics about the dataset.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary with statistics
        """
        stats = {}

        # Basic stats
        stats['total_samples'] = len(df)
        stats['class_distribution'] = df['label'].value_counts().to_dict()
        stats['clickbait_ratio'] = df['label'].mean()

        # Length statistics
        df = df.copy()
        df['char_length'] = df['headline'].str.len()
        df['word_count'] = df['headline'].str.split().str.len()

        stats['avg_char_length'] = float(df['char_length'].mean())
        stats['avg_word_count'] = float(df['word_count'].mean())
        stats['min_char_length'] = int(df['char_length'].min())
        stats['max_char_length'] = int(df['char_length'].max())
        stats['min_word_count'] = int(df['word_count'].min())
        stats['max_word_count'] = int(df['word_count'].max())

        # Punctuation stats
        stats['headlines_with_exclamation'] = int((df['headline'].str.contains('!', regex=False)).sum())
        stats['headlines_with_question'] = int((df['headline'].str.contains('?', regex=False)).sum())

        # Vocabulary stats
        all_words = ' '.join(df['headline'].values).lower().split()
        word_freq = Counter(all_words)
        stats['vocabulary_size'] = len(word_freq)
        stats['most_common_words'] = dict(word_freq.most_common(20))

        return stats

    def print_sample_headlines(self, df: pd.DataFrame, n: int = 5) -> None:
        """
        Print sample headlines from each class.

        Args:
            df: DataFrame with headlines
            n: Number of samples per class to print
        """
        print("\n" + "="*60)
        print("SAMPLE CLICKBAIT HEADLINES:")
        print("="*60)
        clickbait_samples = df[df['label'] == 1]['headline'].head(n)
        for i, headline in enumerate(clickbait_samples, 1):
            print(f"{i}. {headline}")

        print("\n" + "="*60)
        print("SAMPLE LEGITIMATE HEADLINES:")
        print("="*60)
        legitimate_samples = df[df['label'] == 0]['headline'].head(n)
        for i, headline in enumerate(legitimate_samples, 1):
            print(f"{i}. {headline}")
        print("="*60 + "\n")


def prepare_data_for_modeling(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare data arrays for modeling.

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        test_df: Test DataFrame

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    X_train = train_df['headline'].values
    y_train = train_df['label'].values

    X_val = val_df['headline'].values
    y_val = val_df['label'].values

    X_test = test_df['headline'].values
    y_test = test_df['label'].values

    return X_train, y_train, X_val, y_val, X_test, y_test
