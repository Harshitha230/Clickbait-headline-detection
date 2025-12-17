"""
Baseline model for clickbait detection using Logistic Regression
with stylistic features.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, List
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import pickle
import os

from .utils import setup_logging, save_pickle, load_pickle, print_metrics

logger = setup_logging()


class BaselineClickbaitDetector:
    """
    Baseline clickbait detector using Logistic Regression with stylistic features.
    """

    def __init__(self, config: Dict):
        """
        Initialize the baseline detector.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.best_params = None

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame = None,
        y_val: np.ndarray = None
    ) -> Dict[str, float]:
        """
        Train the baseline model with hyperparameter tuning.

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional, for reporting)
            y_val: Validation labels (optional, for reporting)

        Returns:
            Dictionary of training metrics
        """
        logger.info("Training baseline logistic regression model...")

        # Store feature names
        self.feature_names = X_train.columns.tolist()

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Hyperparameter tuning with cross-validation
        param_grid = {
            'C': self.config['baseline']['C_values'],
            'penalty': [self.config['baseline']['regularization']],
            'max_iter': [self.config['baseline']['max_iter']],
            'class_weight': [self.config['baseline']['class_weight']],
            'solver': ['lbfgs']
        }

        logger.info("Performing grid search for hyperparameter tuning...")
        grid_search = GridSearchCV(
            LogisticRegression(random_state=self.config['random_seed']),
            param_grid,
            cv=self.config['baseline']['cv_folds'],
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train_scaled, y_train)

        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_

        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best CV F1 score: {grid_search.best_score_:.4f}")

        # Evaluate on training set
        train_metrics = self.evaluate(X_train, y_train, set_name="Train")

        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val, set_name="Validation")
            return {'train': train_metrics, 'validation': val_metrics}

        return {'train': train_metrics}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Feature DataFrame

        Returns:
            Array of predictions
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities.

        Args:
            X: Feature DataFrame

        Returns:
            Array of probabilities for each class
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        set_name: str = "Test"
    ) -> Dict[str, float]:
        """
        Evaluate the model on a dataset.

        Args:
            X: Feature DataFrame
            y: True labels
            set_name: Name of the dataset (for logging)

        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]

        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba)
        }

        print_metrics(metrics, title=f"{set_name} Set - Baseline Model")

        # Print confusion matrix
        cm = confusion_matrix(y, y_pred)
        logger.info(f"\nConfusion Matrix:\n{cm}")

        # Print classification report
        logger.info(f"\nClassification Report:\n{classification_report(y, y_pred, target_names=['Legitimate', 'Clickbait'])}")

        return metrics

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance based on model coefficients.

        Args:
            top_n: Number of top features to return

        Returns:
            DataFrame with feature names and importance scores
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        # Get coefficients
        coefficients = self.model.coef_[0]

        # Create DataFrame
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        })

        # Sort by absolute coefficient
        feature_importance = feature_importance.sort_values(
            'abs_coefficient',
            ascending=False
        ).head(top_n)

        logger.info(f"\nTop {top_n} Most Important Features:")
        logger.info(feature_importance.to_string(index=False))

        return feature_importance

    def save(self, filepath: str) -> None:
        """
        Save the trained model.

        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'best_params': self.best_params,
            'config': self.config
        }

        save_pickle(model_data, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """
        Load a trained model.

        Args:
            filepath: Path to the saved model
        """
        model_data = load_pickle(filepath)

        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.best_params = model_data['best_params']
        self.config = model_data.get('config', self.config)

        logger.info(f"Model loaded from {filepath}")


def perform_ablation_study(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    config: Dict,
    feature_groups: Dict[str, List[str]]
) -> Dict[str, Dict[str, float]]:
    """
    Perform ablation study by removing feature groups.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        config: Configuration dictionary
        feature_groups: Dictionary mapping group names to feature name patterns

    Returns:
        Dictionary mapping group names to performance metrics
    """
    logger.info("Performing ablation study...")

    results = {}

    # Baseline with all features
    logger.info("\n=== Training with ALL features ===")
    baseline = BaselineClickbaitDetector(config)
    baseline.train(X_train, y_train)
    results['all_features'] = baseline.evaluate(X_val, y_val, set_name="Validation")

    # Remove each feature group
    for group_name, feature_patterns in feature_groups.items():
        logger.info(f"\n=== Training WITHOUT {group_name} features ===")

        # Find features to exclude
        exclude_features = []
        for pattern in feature_patterns:
            exclude_features.extend([col for col in X_train.columns if pattern in col])

        # Remove duplicates
        exclude_features = list(set(exclude_features))

        if not exclude_features:
            logger.warning(f"No features found matching patterns for {group_name}")
            continue

        # Create dataset without these features
        keep_features = [col for col in X_train.columns if col not in exclude_features]
        X_train_ablated = X_train[keep_features]
        X_val_ablated = X_val[keep_features]

        logger.info(f"Removed {len(exclude_features)} features, keeping {len(keep_features)}")

        # Train model
        model = BaselineClickbaitDetector(config)
        model.train(X_train_ablated, y_train)
        results[f'without_{group_name}'] = model.evaluate(X_val_ablated, y_val, set_name="Validation")

    # Print summary
    logger.info("\n" + "="*60)
    logger.info("ABLATION STUDY SUMMARY")
    logger.info("="*60)
    for name, metrics in results.items():
        logger.info(f"\n{name}:")
        logger.info(f"  F1 Score: {metrics['f1']:.4f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")

    return results
