"""
Main script to train and evaluate clickbait detection models.
Supports: Baseline (Logistic Regression), DistilBERT, RoBERTa, Twitter-RoBERTa
"""

import os
import sys
import argparse
import time
import json
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils import (
    load_config, set_seed, setup_logging,
    save_json, format_time, get_device
)
from src.data_preprocessing import DataPreprocessor, prepare_data_for_modeling
from src.feature_extraction import StylisticFeatureExtractor, save_features, load_features
from src.baseline_model import BaselineClickbaitDetector, perform_ablation_study
from src.neural_model import NeuralClickbaitDetector, HeadlineDataset
from src.evaluation import ModelEvaluator, ErrorAnalyzer

logger = setup_logging()

# Model configurations
NEURAL_MODEL_CONFIGS = {
    'distilbert': {
        'model_name': 'distilbert-base-uncased',
        'learning_rate': 2e-5,
        'weight_decay': 0.01,
        'dropout': 0.1,
        'num_epochs': 4,
        'early_stopping_patience': 2
    },
    'roberta': {
        'model_name': 'roberta-base',
        'learning_rate': 2e-5,
        'weight_decay': 0.01,
        'dropout': 0.1,
        'num_epochs': 4,
        'early_stopping_patience': 2
    },
    'twitter-roberta': {
        'model_name': 'cardiffnlp/twitter-roberta-base',
        'learning_rate': 1e-5,  # Lower LR for better generalization
        'weight_decay': 0.05,   # Higher regularization
        'dropout': 0.3,         # Increased dropout
        'num_epochs': 10,
        'early_stopping_patience': 3
    }
}


class UnifiedNeuralDetector:
    """
    Unified neural model for clickbait detection.
    Supports DistilBERT, RoBERTa, and Twitter-RoBERTa.
    """
    
    def __init__(self, config: dict, model_type: str = 'distilbert'):
        """Initialize the detector with specified model type."""
        self.config = config
        self.device = get_device()
        self.model_type = model_type
        
        # Get model-specific config
        model_config = NEURAL_MODEL_CONFIGS.get(model_type, NEURAL_MODEL_CONFIGS['distilbert'])
        
        self.model_name = model_config['model_name']
        self.learning_rate = model_config['learning_rate']
        self.weight_decay = model_config['weight_decay']
        self.dropout_rate = model_config['dropout']
        self.num_epochs = model_config['num_epochs']
        self.early_stopping_patience = model_config['early_stopping_patience']
        
        self.max_length = 64
        self.batch_size = 16
        self.warmup_ratio = 0.1
        self.gradient_clip = 1.0
        
        logger.info(f"Loading {model_type} tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        logger.info(f"Loading {model_type} model: {self.model_name}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2,
            hidden_dropout_prob=self.dropout_rate,
            attention_probs_dropout_prob=self.dropout_rate
        )
        self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Model has {trainable_params:,} trainable parameters out of {total_params:,}")
        
        self.optimizer = None
        self.scheduler = None
        self.class_weights = None
        self.loss_fn = None
        self.training_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
    
    def _compute_class_weights(self, y_train: np.ndarray) -> torch.Tensor:
        """Compute balanced class weights for handling imbalanced data."""
        classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y_train
        )
        weights_tensor = torch.tensor(weights, dtype=torch.float32).to(self.device)
        logger.info(f"Class distribution: {np.bincount(y_train.astype(int))}")
        logger.info(f"Computed class weights: Legitimate: {weights[0]:.4f}, Clickbait: {weights[1]:.4f}")
        return weights_tensor
    
    def create_data_loader(
        self,
        headlines: np.ndarray,
        labels: np.ndarray,
        shuffle: bool = True
    ) -> DataLoader:
        """Create data loader."""
        dataset = HeadlineDataset(
            headlines,
            labels,
            self.tokenizer,
            self.max_length
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=0
        )
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> dict:
        """Train the model with class imbalance handling and overfitting prevention."""
        
        logger.info("=" * 70)
        logger.info(f"TRAINING {self.model_type.upper()} MODEL")
        logger.info("=" * 70)
        logger.info(f"Model: {self.model_name}")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Validation samples: {len(X_val)}")
        logger.info(f"Learning rate: {self.learning_rate}")
        logger.info(f"Weight decay: {self.weight_decay}")
        logger.info(f"Dropout rate: {self.dropout_rate}")
        logger.info(f"Early stopping patience: {self.early_stopping_patience}")
        
        # Compute class weights for imbalance
        self.class_weights = self._compute_class_weights(y_train)
        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)
        logger.info("Using weighted CrossEntropyLoss to handle class imbalance")
        
        # Create data loaders
        train_loader = self.create_data_loader(X_train, y_train, shuffle=True)
        val_loader = self.create_data_loader(X_val, y_val, shuffle=False)
        
        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Setup scheduler (cosine for twitter-roberta, linear for others)
        total_steps = len(train_loader) * self.num_epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        
        if self.model_type == 'twitter-roberta':
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
            logger.info(f"Using cosine annealing with {warmup_steps} warmup steps")
        else:
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps
            )
            logger.info(f"Using linear schedule with {warmup_steps} warmup steps")
        
        # Training loop with early stopping
        best_val_loss = float('inf')
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.num_epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            logger.info(f"{'='*60}")
            
            # Train
            train_loss, train_acc = self._train_epoch(train_loader)
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            
            # Validate
            val_loss, val_acc = self._validate_epoch(val_loader)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            
            logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            logger.info(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            logger.info(f"Overfitting gap: {train_acc - val_acc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                logger.info(f"✓ New best model! Val loss: {val_loss:.4f}, Val acc: {val_acc:.4f}")
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{self.early_stopping_patience}")
            
            if patience_counter >= self.early_stopping_patience:
                logger.info(f"\n⚠ Early stopping triggered after epoch {epoch + 1}")
                break
        
        # Load best model weights
        if best_model_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_model_state.items()})
            logger.info(f"Restored best model with val_loss: {best_val_loss:.4f}, val_acc: {best_val_acc:.4f}")
        
        return self.training_history
    
    def _train_epoch(self, data_loader: DataLoader) -> tuple:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        progress_bar = tqdm(data_loader, desc="Training")
        
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)
            
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            logits = outputs.logits
            loss = self.loss_fn(logits, labels)
            
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip)
            
            self.optimizer.step()
            self.scheduler.step()
            
            predictions = torch.argmax(logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)
            
            total_loss += loss.item()
            
            progress_bar.set_postfix({
                'loss': loss.item(),
                'acc': correct_predictions / total_predictions
            })
        
        return total_loss / len(data_loader), correct_predictions / total_predictions
    
    def _validate_epoch(self, data_loader: DataLoader) -> tuple:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                loss = self.loss_fn(logits, labels)
                
                predictions = torch.argmax(logits, dim=1)
                correct_predictions += (predictions == labels).sum().item()
                total_predictions += labels.size(0)
                
                total_loss += loss.item()
        
        return total_loss / len(data_loader), correct_predictions / total_predictions
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        self.model.eval()
        predictions = []
        
        data_loader = self.create_data_loader(X, np.zeros(len(X)), shuffle=False)
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                batch_predictions = torch.argmax(logits, dim=1)
                predictions.extend(batch_predictions.cpu().numpy())
        
        return np.array(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        self.model.eval()
        probabilities = []
        
        data_loader = self.create_data_loader(X, np.zeros(len(X)), shuffle=False)
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting probabilities"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(probabilities)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray, set_name: str = "Test") -> dict:
        """Evaluate the model."""
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba)
        }
        
        logger.info(f"\n{'='*60}")
        logger.info(f"{set_name} Set - {self.model_type.upper()} Model Metrics")
        logger.info(f"{'='*60}")
        for metric, value in metrics.items():
            logger.info(f"{metric.upper():>12}: {value:.4f}")
        
        cm = confusion_matrix(y, y_pred)
        logger.info(f"\nConfusion Matrix:\n{cm}")
        logger.info(f"\nClassification Report:\n{classification_report(y, y_pred, target_names=['Legitimate', 'Clickbait'])}")
        
        return metrics
    
    def save(self, filepath: str) -> None:
        """Save the model."""
        os.makedirs(filepath, exist_ok=True)
        
        self.model.save_pretrained(filepath)
        self.tokenizer.save_pretrained(filepath)
        
        # Save training history
        history_path = os.path.join(filepath, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        
        # Save class weights
        if self.class_weights is not None:
            weights_path = os.path.join(filepath, 'class_weights.json')
            with open(weights_path, 'w') as f:
                json.dump({
                    'weights': self.class_weights.cpu().tolist(),
                    'description': 'Balanced class weights for handling data imbalance'
                }, f, indent=2)
        
        # Save model config
        config_path = os.path.join(filepath, 'model_config.json')
        with open(config_path, 'w') as f:
            json.dump({
                'model_type': self.model_type,
                'model_name': self.model_name,
                'learning_rate': self.learning_rate,
                'weight_decay': self.weight_decay,
                'dropout_rate': self.dropout_rate,
                'max_length': self.max_length,
                'batch_size': self.batch_size,
                'early_stopping_patience': self.early_stopping_patience
            }, f, indent=2)
        
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load a saved model."""
        logger.info(f"Loading model from {filepath}")
        self.model = AutoModelForSequenceClassification.from_pretrained(filepath)
        self.tokenizer = AutoTokenizer.from_pretrained(filepath)
        self.model.to(self.device)
        
        # Load training history if exists
        history_path = os.path.join(filepath, 'training_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                self.training_history = json.load(f)
        
        # Load class weights if exists
        weights_path = os.path.join(filepath, 'class_weights.json')
        if os.path.exists(weights_path):
            with open(weights_path, 'r') as f:
                data = json.load(f)
                self.class_weights = torch.tensor(data['weights'], dtype=torch.float32).to(self.device)
                self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)


def main(args):
    """Main training pipeline."""
    start_time = time.time()

    # Load configuration
    logger.info("Loading configuration...")
    config = load_config(args.config)
    set_seed(config['random_seed'])

    # ========== DATA PREPARATION ==========
    logger.info("\n" + "="*80)
    logger.info("STEP 1: DATA PREPARATION")
    logger.info("="*80)

    preprocessor = DataPreprocessor(config)

    if args.prepare_data:
        logger.info("Running data preprocessing...")
        train_df, val_df, test_df = preprocessor.preprocess_data()
    else:
        logger.info("Loading preprocessed data...")
        train_df, val_df, test_df = preprocessor.load_processed_data()

    # Get statistics
    logger.info("\nDataset Statistics:")
    for df, name in [(train_df, "Train"), (val_df, "Validation"), (test_df, "Test")]:
        stats = preprocessor.get_data_statistics(df)
        logger.info(f"\n{name} Set:")
        logger.info(f"  Total samples: {stats['total_samples']}")
        logger.info(f"  Class distribution: {stats['class_distribution']}")
        logger.info(f"  Avg word count: {stats['avg_word_count']:.2f}")

    # Prepare data arrays
    X_train_full, y_train_full, X_val, y_val, X_test, y_test = prepare_data_for_modeling(
        train_df, val_df, test_df
    )

    # ========== FEATURE EXTRACTION (for baseline) ==========
    logger.info("\n" + "="*80)
    logger.info("STEP 2: STYLISTIC FEATURE EXTRACTION")
    logger.info("="*80)

    feature_extractor = StylisticFeatureExtractor(config)

    features_train_path = os.path.join(config['data']['processed_dir'], 'features_train.csv')
    features_val_path = os.path.join(config['data']['processed_dir'], 'features_val.csv')
    features_test_path = os.path.join(config['data']['processed_dir'], 'features_test.csv')

    if args.extract_features or not os.path.exists(features_train_path):
        logger.info("Extracting stylistic features...")
        X_train_features = feature_extractor.extract_features_batch(X_train_full)
        X_val_features = feature_extractor.extract_features_batch(X_val)
        X_test_features = feature_extractor.extract_features_batch(X_test)

        save_features(X_train_features, y_train_full, features_train_path)
        save_features(X_val_features, y_val, features_val_path)
        save_features(X_test_features, y_test, features_test_path)
    else:
        logger.info("Loading extracted features...")
        X_train_features, _ = load_features(features_train_path)
        X_val_features, _ = load_features(features_val_path)
        X_test_features, _ = load_features(features_test_path)

    logger.info(f"Feature shape: {X_train_features.shape}")

    # ========== BASELINE MODEL ==========
    if args.train_baseline:
        logger.info("\n" + "="*80)
        logger.info("STEP 3: BASELINE MODEL - LOGISTIC REGRESSION")
        logger.info("="*80)

        baseline_model = BaselineClickbaitDetector(config)
        baseline_model.train(X_train_features, y_train_full, X_val_features, y_val)

        feature_importance = baseline_model.get_feature_importance(top_n=20)

        baseline_path = os.path.join(config['paths']['models_dir'], 'baseline_lr.pkl')
        baseline_model.save(baseline_path)

        logger.info("\nEvaluating on test set...")
        baseline_test_metrics = baseline_model.evaluate(X_test_features, y_test, set_name="Test")

        if args.ablation:
            logger.info("\nPerforming ablation study...")
            feature_groups = {
                'punctuation': ['exclamation', 'question', 'ellipsis', 'quotation', 'punct'],
                'capitalization': ['uppercase', 'caps', 'capital', 'title_case'],
                'lexical': ['char_length', 'word_count', 'avg_word', 'number'],
                'linguistic': ['noun_ratio', 'verb_ratio', 'adj_ratio', 'adv_ratio', 'pronoun', 'superlative', 'question_word'],
                'clickbait_patterns': ['clickbait', 'pattern_', 'emotional']
            }

            ablation_results = perform_ablation_study(
                X_train_features, y_train_full,
                X_val_features, y_val,
                config,
                feature_groups
            )

            ablation_path = os.path.join(config['paths']['metrics_dir'], 'ablation_results.json')
            save_json(ablation_results, ablation_path)

    # ========== NEURAL MODEL ==========
    if args.train_neural:
        logger.info("\n" + "="*80)
        logger.info(f"STEP 4: NEURAL MODEL - {args.neural_model.upper()}")
        logger.info("="*80)
        
        # Sample training data if needed
        if args.sample_fraction < 1.0:
            logger.info(f"\nSampling {args.sample_fraction*100:.0f}% of training data...")
            X_train, _, y_train, _ = train_test_split(
                X_train_full,
                y_train_full,
                train_size=args.sample_fraction,
                random_state=config['random_seed'],
                stratify=y_train_full
            )
            logger.info(f"Training samples: {len(X_train)} (from {len(X_train_full)})")
        else:
            X_train = X_train_full
            y_train = y_train_full
        
        # Log class distribution
        unique, counts = np.unique(y_train, return_counts=True)
        logger.info("\nClass distribution in training set:")
        for cls, count in zip(unique, counts):
            label = "Clickbait" if cls == 1 else "Legitimate"
            logger.info(f"  {label}: {count} ({count/len(y_train)*100:.1f}%)")
        
        # Create and train model
        neural_model = UnifiedNeuralDetector(config, model_type=args.neural_model)
        training_history = neural_model.train(X_train, y_train, X_val, y_val)
        
        # Determine save path
        if args.model_save_name:
            model_save_name = args.model_save_name
        else:
            model_save_name = f"{args.neural_model.replace('-', '_')}_model"
        
        neural_path = os.path.join(config['paths']['models_dir'], model_save_name)
        neural_model.save(neural_path)
        
        # Evaluate
        logger.info("\nEvaluating on test set...")
        test_metrics = neural_model.evaluate(X_test, y_test, set_name="Test")
        
        logger.info("\nEvaluating on training set (for overfitting analysis)...")
        train_metrics = neural_model.evaluate(X_train, y_train, set_name="Train")
        
        # Save metrics
        metrics_filename = f"{args.neural_model.replace('-', '_')}_metrics.json"
        metrics_path = os.path.join(config['paths']['metrics_dir'], metrics_filename)
        
        metrics_data = {
            'model': args.neural_model.replace('-', ' ').title().replace(' ', '-'),
            'model_source': NEURAL_MODEL_CONFIGS[args.neural_model]['model_name'],
            'training_samples': len(X_train),
            'sample_fraction': args.sample_fraction,
            'test_metrics': test_metrics,
            'train_metrics': train_metrics,
            'training_history': training_history,
            'overfitting_gap': train_metrics['accuracy'] - test_metrics['accuracy']
        }
        save_json(metrics_data, metrics_path)
        
        # Print summary
        logger.info("\n" + "="*70)
        logger.info("TRAINING SUMMARY")
        logger.info("="*70)
        logger.info(f"Model: {args.neural_model}")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"\nTest Results:")
        logger.info(f"  Accuracy:  {test_metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {test_metrics['precision']:.4f}")
        logger.info(f"  Recall:    {test_metrics['recall']:.4f}")
        logger.info(f"  F1 Score:  {test_metrics['f1']:.4f}")
        logger.info(f"  ROC-AUC:   {test_metrics['roc_auc']:.4f}")
        logger.info(f"\nOverfitting Analysis:")
        logger.info(f"  Train Accuracy: {train_metrics['accuracy']:.4f}")
        logger.info(f"  Test Accuracy:  {test_metrics['accuracy']:.4f}")
        logger.info(f"  Gap:            {train_metrics['accuracy'] - test_metrics['accuracy']:.4f}")

    # ========== ERROR ANALYSIS ==========
    if args.error_analysis and args.train_baseline:
        logger.info("\n" + "="*80)
        logger.info("STEP 5: ERROR ANALYSIS")
        logger.info("="*80)

        error_analyzer = ErrorAnalyzer(config)

        baseline_pred = baseline_model.predict(X_test_features)
        baseline_proba = baseline_model.predict_proba(X_test_features)[:, 1]

        logger.info("\nAnalyzing baseline model errors...")
        baseline_error_results = error_analyzer.analyze_errors(
            X_test, y_test, baseline_pred, baseline_proba,
            "baseline", features_df=X_test_features
        )

        logger.info("\nError Analysis Summary:")
        logger.info(f"Baseline - Total Errors: {baseline_error_results['total_errors']} ({baseline_error_results['error_rate']:.2%})")
        logger.info(f"  False Positives: {baseline_error_results['false_positives']}")
        logger.info(f"  False Negatives: {baseline_error_results['false_negatives']}")

    # ========== COMPLETE ==========
    end_time = time.time()
    total_time = end_time - start_time

    logger.info("\n" + "="*80)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info("="*80)
    logger.info(f"Total time: {format_time(total_time)}")
    logger.info(f"Results saved to: {config['paths']['results_dir']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train clickbait detection models")

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Re-run data preprocessing"
    )
    parser.add_argument(
        "--extract-features",
        action="store_true",
        help="Re-extract stylistic features"
    )
    parser.add_argument(
        "--train-baseline",
        action="store_true",
        help="Train baseline logistic regression model"
    )
    parser.add_argument(
        "--train-neural",
        action="store_true",
        help="Train neural transformer model"
    )
    parser.add_argument(
        "--neural-model",
        type=str,
        default="distilbert",
        choices=["distilbert", "roberta", "twitter-roberta"],
        help="Which neural model to train (default: distilbert)"
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Fraction of training data to use (default: 1.0 = 100%%)"
    )
    parser.add_argument(
        "--model-save-name",
        type=str,
        default=None,
        help="Custom name for saving the model directory"
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Perform ablation study on baseline model"
    )
    parser.add_argument(
        "--error-analysis",
        action="store_true",
        help="Perform detailed error analysis"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run complete pipeline (baseline + default neural)"
    )

    args = parser.parse_args()

    # If --all flag is set, enable baseline + neural
    if args.all:
        args.prepare_data = True
        args.extract_features = True
        args.train_baseline = True
        args.train_neural = True
        args.ablation = True
        args.error_analysis = True

    # Run main pipeline
    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\nError during training: {e}", exc_info=True)
        sys.exit(1)
