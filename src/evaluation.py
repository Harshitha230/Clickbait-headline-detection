"""
Comprehensive evaluation and analysis for clickbait detection models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
from scipy import stats
import os

from .utils import (
    setup_logging, ensure_dir, save_json,
    bootstrap_confidence_interval
)

logger = setup_logging()

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 100


class ModelEvaluator:
    """
    Comprehensive model evaluation and comparison.
    """

    def __init__(self, config: Dict):
        """
        Initialize evaluator.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.figures_dir = config['paths']['figures_dir']
        self.metrics_dir = config['paths']['metrics_dir']
        self.error_analysis_dir = config['paths']['error_analysis_dir']

        ensure_dir(self.figures_dir)
        ensure_dir(self.metrics_dir)
        ensure_dir(self.error_analysis_dir)

    def evaluate_model(
        self,
        model,
        X: np.ndarray,
        y: np.ndarray,
        model_name: str,
        is_feature_based: bool = False
    ) -> Dict[str, float]:
        """
        Evaluate a single model comprehensively.

        Args:
            model: Trained model
            X: Input data (features or headlines)
            y: True labels
            model_name: Name of the model
            is_feature_based: Whether the model uses features (vs raw text)

        Returns:
            Dictionary of metrics
        """
        logger.info(f"Evaluating {model_name}...")

        # Get predictions
        if is_feature_based:
            y_pred = model.predict(pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X)
            y_proba = model.predict_proba(pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X)[:, 1]
        else:
            y_pred = model.predict(X)
            y_proba = model.predict_proba(X)[:, 1]

        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba),
            'avg_precision': average_precision_score(y, y_proba)
        }

        # Calculate confidence intervals
        for metric_name in ['accuracy', 'precision', 'recall', 'f1']:
            if metric_name == 'accuracy':
                metric_func = accuracy_score
            elif metric_name == 'precision':
                metric_func = lambda yt, yp: precision_score(yt, yp, zero_division=0)
            elif metric_name == 'recall':
                metric_func = lambda yt, yp: recall_score(yt, yp, zero_division=0)
            elif metric_name == 'f1':
                metric_func = lambda yt, yp: f1_score(yt, yp, zero_division=0)

            value, lower, upper = bootstrap_confidence_interval(
                y, y_pred, metric_func,
                n_bootstrap=self.config['evaluation']['n_bootstrap_samples'],
                confidence_level=self.config['evaluation']['confidence_level']
            )

            metrics[f'{metric_name}_ci_lower'] = lower
            metrics[f'{metric_name}_ci_upper'] = upper

        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        metrics['confusion_matrix'] = cm.tolist()

        logger.info(f"{model_name} - F1: {metrics['f1']:.4f} (95% CI: [{metrics['f1_ci_lower']:.4f}, {metrics['f1_ci_upper']:.4f}])")

        return metrics

    def compare_models(
        self,
        models_results: Dict[str, Dict[str, float]],
        save_path: str = None
    ) -> pd.DataFrame:
        """
        Create comparison table of multiple models.

        Args:
            models_results: Dictionary mapping model names to their metrics
            save_path: Optional path to save results

        Returns:
            DataFrame with comparison
        """
        comparison_data = []

        for model_name, metrics in models_results.items():
            row = {
                'Model': model_name,
                'Accuracy': f"{metrics['accuracy']:.4f} ± {(metrics['accuracy_ci_upper'] - metrics['accuracy_ci_lower']) / 2:.4f}",
                'Precision': f"{metrics['precision']:.4f} ± {(metrics['precision_ci_upper'] - metrics['precision_ci_lower']) / 2:.4f}",
                'Recall': f"{metrics['recall']:.4f} ± {(metrics['recall_ci_upper'] - metrics['recall_ci_lower']) / 2:.4f}",
                'F1': f"{metrics['f1']:.4f} ± {(metrics['f1_ci_upper'] - metrics['f1_ci_lower']) / 2:.4f}",
                'ROC-AUC': f"{metrics['roc_auc']:.4f}",
                'Avg Precision': f"{metrics['avg_precision']:.4f}"
            }
            comparison_data.append(row)

        df = pd.DataFrame(comparison_data)

        logger.info("\n" + "="*80)
        logger.info("MODEL COMPARISON")
        logger.info("="*80)
        logger.info("\n" + df.to_string(index=False))

        if save_path:
            df.to_csv(save_path, index=False)
            logger.info(f"\nComparison saved to {save_path}")

        return df

    def statistical_significance_test(
        self,
        y_true: np.ndarray,
        y_pred1: np.ndarray,
        y_pred2: np.ndarray,
        model1_name: str,
        model2_name: str
    ) -> Dict[str, Any]:
        """
        Perform McNemar's test for statistical significance.

        Args:
            y_true: True labels
            y_pred1: Predictions from model 1
            y_pred2: Predictions from model 2
            model1_name: Name of model 1
            model2_name: Name of model 2

        Returns:
            Dictionary with test results
        """
        from statsmodels.stats.contingency_tables import mcnemar

        # Create contingency table
        # Both correct, both wrong, model1 correct & model2 wrong, model1 wrong & model2 correct
        both_correct = np.sum((y_pred1 == y_true) & (y_pred2 == y_true))
        both_wrong = np.sum((y_pred1 != y_true) & (y_pred2 != y_true))
        model1_correct_model2_wrong = np.sum((y_pred1 == y_true) & (y_pred2 != y_true))
        model1_wrong_model2_correct = np.sum((y_pred1 != y_true) & (y_pred2 == y_true))

        # McNemar's test contingency table
        table = [[both_correct, model1_correct_model2_wrong],
                 [model1_wrong_model2_correct, both_wrong]]

        result = mcnemar(table, exact=False, correction=True)

        results = {
            'model1': model1_name,
            'model2': model2_name,
            'statistic': result.statistic,
            'p_value': result.pvalue,
            'significant': result.pvalue < 0.05,
            'both_correct': both_correct,
            'both_wrong': both_wrong,
            'model1_only_correct': model1_correct_model2_wrong,
            'model2_only_correct': model1_wrong_model2_correct
        }

        logger.info(f"\nMcNemar's Test: {model1_name} vs {model2_name}")
        logger.info(f"Statistic: {results['statistic']:.4f}")
        logger.info(f"P-value: {results['p_value']:.4f}")
        logger.info(f"Significant difference: {results['significant']}")

        return results

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        save_path: str = None
    ) -> None:
        """
        Plot confusion matrix.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save_path: Optional path to save figure
        """
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['Legitimate', 'Clickbait'],
            yticklabels=['Legitimate', 'Clickbait'],
            cbar_kws={'label': 'Count'}
        )
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")

        plt.close()

    def plot_roc_curves(
        self,
        models_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        save_path: str = None
    ) -> None:
        """
        Plot ROC curves for multiple models.

        Args:
            models_data: Dictionary mapping model names to (y_true, y_proba, y_pred) tuples
            save_path: Optional path to save figure
        """
        plt.figure(figsize=(10, 8))

        for model_name, (y_true, y_proba, _) in models_data.items():
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            auc_score = roc_auc_score(y_true, y_proba)
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)

        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curves saved to {save_path}")

        plt.close()

    def plot_precision_recall_curves(
        self,
        models_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
        save_path: str = None
    ) -> None:
        """
        Plot precision-recall curves for multiple models.

        Args:
            models_data: Dictionary mapping model names to (y_true, y_proba, y_pred) tuples
            save_path: Optional path to save figure
        """
        plt.figure(figsize=(10, 8))

        for model_name, (y_true, y_proba, _) in models_data.items():
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            avg_precision = average_precision_score(y_true, y_proba)
            plt.plot(recall, precision, label=f'{model_name} (AP = {avg_precision:.3f})', linewidth=2)

        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='best', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Precision-recall curves saved to {save_path}")

        plt.close()

    def plot_metrics_comparison(
        self,
        models_results: Dict[str, Dict[str, float]],
        save_path: str = None
    ) -> None:
        """
        Plot bar chart comparing metrics across models.

        Args:
            models_results: Dictionary mapping model names to their metrics
            save_path: Optional path to save figure
        """
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        model_names = list(models_results.keys())

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        for idx, metric in enumerate(metrics_to_plot):
            ax = axes[idx]

            values = [models_results[name][metric] for name in model_names]

            # Get confidence intervals if available
            if f'{metric}_ci_lower' in models_results[model_names[0]]:
                errors_lower = [models_results[name][metric] - models_results[name][f'{metric}_ci_lower']
                               for name in model_names]
                errors_upper = [models_results[name][f'{metric}_ci_upper'] - models_results[name][metric]
                               for name in model_names]
                errors = [errors_lower, errors_upper]
            else:
                errors = None

            x_pos = np.arange(len(model_names))
            bars = ax.bar(x_pos, values, yerr=errors, capsize=5, alpha=0.8)

            # Color bars
            colors = sns.color_palette("Set2", len(model_names))
            for bar, color in zip(bars, colors):
                bar.set_color(color)

            ax.set_xlabel('Model', fontsize=10)
            ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=10)
            ax.set_title(f'{metric.replace("_", " ").title()} Comparison', fontsize=12, fontweight='bold')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.set_ylim([0, 1.05])
            ax.grid(True, alpha=0.3, axis='y')

            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, values)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        # Remove extra subplot
        fig.delaxes(axes[-1])

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison saved to {save_path}")

        plt.close()


class ErrorAnalyzer:
    """
    Analyze model errors and create detailed reports.
    """

    def __init__(self, config: Dict):
        """
        Initialize error analyzer.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.error_analysis_dir = config['paths']['error_analysis_dir']
        ensure_dir(self.error_analysis_dir)

    def analyze_errors(
        self,
        X: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray,
        model_name: str,
        features_df: pd.DataFrame = None
    ) -> Dict[str, Any]:
        """
        Comprehensive error analysis.

        Args:
            X: Input headlines
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities
            model_name: Name of the model
            features_df: Optional features DataFrame for analysis

        Returns:
            Dictionary with error analysis results
        """
        logger.info(f"Analyzing errors for {model_name}...")

        # Identify errors
        errors = y_true != y_pred
        false_positives = (y_true == 0) & (y_pred == 1)
        false_negatives = (y_true == 1) & (y_pred == 0)

        results = {
            'model_name': model_name,
            'total_samples': len(y_true),
            'total_errors': errors.sum(),
            'error_rate': errors.mean(),
            'false_positives': false_positives.sum(),
            'false_negatives': false_negatives.sum()
        }

        # Sample errors
        n_samples = min(self.config['evaluation']['error_analysis_samples'], errors.sum())

        if n_samples > 0:
            # Get error indices
            error_indices = np.where(errors)[0]
            sample_indices = np.random.choice(error_indices, n_samples, replace=False)

            # Create error examples
            error_examples = []
            for idx in sample_indices:
                example = {
                    'headline': X[idx],
                    'true_label': 'Clickbait' if y_true[idx] == 1 else 'Legitimate',
                    'predicted_label': 'Clickbait' if y_pred[idx] == 1 else 'Legitimate',
                    'confidence': float(y_proba[idx]),
                    'error_type': 'False Positive' if false_positives[idx] else 'False Negative'
                }
                error_examples.append(example)

            results['error_examples'] = error_examples

            # Categorize errors
            results['error_categories'] = self._categorize_errors(error_examples)

        # Length-based analysis
        if isinstance(X[0], str):
            headline_lengths = np.array([len(h.split()) for h in X])
            results['error_by_length'] = self._analyze_errors_by_feature(
                errors, headline_lengths, 'Headline Length (words)'
            )

        # Feature-based analysis
        if features_df is not None:
            results['high_impact_features'] = self._identify_problematic_features(
                features_df, errors
            )

        # Save results
        save_path = os.path.join(self.error_analysis_dir, f'{model_name}_error_analysis.json')
        save_json(results, save_path)

        return results

    def _categorize_errors(self, error_examples: List[Dict]) -> Dict[str, int]:
        """
        Categorize errors into types.

        Args:
            error_examples: List of error examples

        Returns:
            Dictionary with error categories and counts
        """
        categories = {
            'sensational_language': 0,
            'neutral_phrasing': 0,
            'ambiguous': 0,
            'borderline': 0
        }

        sensational_words = [
            'shocking', 'amazing', 'incredible', 'unbelievable',
            'mind-blowing', 'devastating', 'stunning'
        ]

        for example in error_examples:
            headline_lower = example['headline'].lower()
            confidence = example['confidence']

            # High confidence errors are likely borderline cases
            if abs(confidence - 0.5) < 0.2:
                categories['ambiguous'] += 1
            elif abs(confidence - 0.5) < 0.3:
                categories['borderline'] += 1

            # Check for sensational language
            if any(word in headline_lower for word in sensational_words):
                if example['error_type'] == 'False Positive':
                    categories['sensational_language'] += 1

            # Check for neutral phrasing
            if not any(word in headline_lower for word in sensational_words):
                if example['error_type'] == 'False Negative':
                    categories['neutral_phrasing'] += 1

        return categories

    def _analyze_errors_by_feature(
        self,
        errors: np.ndarray,
        feature_values: np.ndarray,
        feature_name: str
    ) -> Dict[str, float]:
        """
        Analyze how errors relate to a specific feature.

        Args:
            errors: Boolean array of errors
            feature_values: Array of feature values
            feature_name: Name of the feature

        Returns:
            Dictionary with analysis results
        """
        # Split into quartiles
        quartiles = np.percentile(feature_values, [25, 50, 75])

        analysis = {}
        ranges = [
            (f'< {quartiles[0]:.1f}', feature_values < quartiles[0]),
            (f'{quartiles[0]:.1f} - {quartiles[1]:.1f}', (feature_values >= quartiles[0]) & (feature_values < quartiles[1])),
            (f'{quartiles[1]:.1f} - {quartiles[2]:.1f}', (feature_values >= quartiles[1]) & (feature_values < quartiles[2])),
            (f'≥ {quartiles[2]:.1f}', feature_values >= quartiles[2])
        ]

        for range_name, mask in ranges:
            if mask.sum() > 0:
                error_rate = errors[mask].mean()
                analysis[range_name] = error_rate

        return analysis

    def _identify_problematic_features(
        self,
        features_df: pd.DataFrame,
        errors: np.ndarray,
        top_n: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Identify features that are associated with errors.

        Args:
            features_df: DataFrame with features
            errors: Boolean array of errors
            top_n: Number of top features to return

        Returns:
            List of dictionaries with feature analysis
        """
        from scipy.stats import pointbiserialr

        problematic_features = []

        for feature in features_df.columns:
            # Calculate correlation between feature and errors
            if features_df[feature].nunique() > 1:  # Skip constant features
                corr, p_value = pointbiserialr(errors, features_df[feature])

                problematic_features.append({
                    'feature': feature,
                    'correlation': abs(corr),
                    'p_value': p_value
                })

        # Sort by correlation
        problematic_features.sort(key=lambda x: x['correlation'], reverse=True)

        return problematic_features[:top_n]
