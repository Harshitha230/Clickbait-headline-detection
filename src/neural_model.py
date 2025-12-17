"""
Neural network model for clickbait detection using BERT/DistilBERT.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.utils.class_weight import compute_class_weight
from typing import Dict, Tuple, List, Optional
from tqdm import tqdm
import os

from .utils import (
    setup_logging, get_device, count_parameters,
    format_time, print_metrics
)

logger = setup_logging()


class HeadlineDataset(Dataset):
    """
    PyTorch Dataset for headline classification.
    """

    def __init__(
        self,
        headlines: np.ndarray,
        labels: np.ndarray,
        tokenizer,
        max_length: int
    ):
        """
        Initialize dataset.

        Args:
            headlines: Array of headline texts
            labels: Array of labels
            tokenizer: Hugging Face tokenizer
            max_length: Maximum sequence length
        """
        self.headlines = headlines
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.headlines)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        headline = str(self.headlines[idx])
        label = self.labels[idx]

        # Tokenize
        encoding = self.tokenizer(
            headline,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class NeuralClickbaitDetector:
    """
    Neural clickbait detector using transformer-based models.
    """

    def __init__(self, config: Dict):
        """
        Initialize the neural detector.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = get_device()
        self.model_name = config['neural']['model_name']
        self.max_length = config['neural']['max_length']
        self.batch_size = config['neural']['batch_size']

        # Initialize tokenizer
        logger.info(f"Loading tokenizer: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        # Initialize model
        logger.info(f"Loading model: {self.model_name}")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=2
        )
        self.model.to(self.device)

        logger.info(f"Model has {count_parameters(self.model):,} trainable parameters")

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
        """
        Compute class weights to handle imbalanced data.

        Args:
            y_train: Training labels

        Returns:
            Tensor of class weights
        """
        classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y_train
        )
        weights_tensor = torch.tensor(weights, dtype=torch.float32).to(self.device)
        logger.info(f"Computed class weights: {dict(zip(classes, weights))}")
        return weights_tensor

    def create_data_loader(
        self,
        headlines: np.ndarray,
        labels: np.ndarray,
        batch_size: int = None,
        shuffle: bool = True
    ) -> DataLoader:
        """
        Create a data loader.

        Args:
            headlines: Array of headline texts
            labels: Array of labels
            batch_size: Batch size (uses config if not provided)
            shuffle: Whether to shuffle data

        Returns:
            DataLoader
        """
        if batch_size is None:
            batch_size = self.batch_size

        dataset = HeadlineDataset(
            headlines,
            labels,
            self.tokenizer,
            self.max_length
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0
        )

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None
    ) -> Dict[str, List]:
        """
        Train the neural model.

        Args:
            X_train: Training headlines
            y_train: Training labels
            X_val: Validation headlines
            y_val: Validation labels

        Returns:
            Training history dictionary
        """
        logger.info("Training neural clickbait detector...")

        # Compute class weights to handle data imbalance
        self.class_weights = self._compute_class_weights(y_train)
        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)
        logger.info("Using weighted CrossEntropyLoss to handle class imbalance")

        # Create data loaders
        train_loader = self.create_data_loader(X_train, y_train, shuffle=True)
        val_loader = None
        if X_val is not None and y_val is not None:
            val_loader = self.create_data_loader(X_val, y_val, shuffle=False)

        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['neural']['learning_rate'],
            weight_decay=self.config['neural']['weight_decay']
        )

        # Setup learning rate scheduler
        num_epochs = self.config['neural']['num_epochs']
        total_steps = len(train_loader) * num_epochs

        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config['neural']['warmup_steps'],
            num_training_steps=total_steps
        )

        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        patience = self.config['neural']['early_stopping_patience']

        for epoch in range(num_epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            logger.info(f"{'='*60}")

            # Train
            train_loss, train_acc = self._train_epoch(train_loader)
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)

            logger.info(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

            # Validate
            if val_loader is not None:
                val_loss, val_acc = self._validate_epoch(val_loader)
                self.training_history['val_loss'].append(val_loss)
                self.training_history['val_acc'].append(val_acc)

                logger.info(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    logger.info("Validation loss improved!")
                else:
                    patience_counter += 1
                    logger.info(f"No improvement. Patience: {patience_counter}/{patience}")

                if patience_counter >= patience:
                    logger.info(f"Early stopping triggered after epoch {epoch + 1}")
                    break

        return self.training_history

    def _train_epoch(self, data_loader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.

        Args:
            data_loader: Training data loader

        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0

        progress_bar = tqdm(data_loader, desc="Training")

        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass (without labels to get logits only)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits

            # Use weighted loss function for class imbalance
            loss = self.loss_fn(logits, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.scheduler.step()

            # Calculate accuracy
            predictions = torch.argmax(logits, dim=1)
            correct_predictions += (predictions == labels).sum().item()
            total_predictions += labels.size(0)

            total_loss += loss.item()

            # Update progress bar
            progress_bar.set_postfix({
                'loss': loss.item(),
                'acc': correct_predictions / total_predictions
            })

        avg_loss = total_loss / len(data_loader)
        accuracy = correct_predictions / total_predictions

        return avg_loss, accuracy

    def _validate_epoch(self, data_loader: DataLoader) -> Tuple[float, float]:
        """
        Validate for one epoch.

        Args:
            data_loader: Validation data loader

        Returns:
            Tuple of (average_loss, accuracy)
        """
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

                # Use weighted loss function for class imbalance
                loss = self.loss_fn(logits, labels)

                predictions = torch.argmax(logits, dim=1)
                correct_predictions += (predictions == labels).sum().item()
                total_predictions += labels.size(0)

                total_loss += loss.item()

        avg_loss = total_loss / len(data_loader)
        accuracy = correct_predictions / total_predictions

        return avg_loss, accuracy

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Array of headline texts

        Returns:
            Array of predictions
        """
        self.model.eval()
        predictions = []

        data_loader = self.create_data_loader(
            X,
            np.zeros(len(X)),  # Dummy labels
            shuffle=False
        )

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
        """
        Get prediction probabilities.

        Args:
            X: Array of headline texts

        Returns:
            Array of probabilities for each class
        """
        self.model.eval()
        probabilities = []

        data_loader = self.create_data_loader(
            X,
            np.zeros(len(X)),  # Dummy labels
            shuffle=False
        )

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

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        set_name: str = "Test"
    ) -> Dict[str, float]:
        """
        Evaluate the model.

        Args:
            X: Headlines
            y: True labels
            set_name: Name of the dataset

        Returns:
            Dictionary of metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score, confusion_matrix,
            classification_report
        )

        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]

        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred, zero_division=0),
            'recall': recall_score(y, y_pred, zero_division=0),
            'f1': f1_score(y, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y, y_proba)
        }

        print_metrics(metrics, title=f"{set_name} Set - Neural Model")

        cm = confusion_matrix(y, y_pred)
        logger.info(f"\nConfusion Matrix:\n{cm}")

        logger.info(f"\nClassification Report:\n{classification_report(y, y_pred, target_names=['Legitimate', 'Clickbait'])}")

        return metrics

    def save(self, filepath: str) -> None:
        """
        Save the trained model.

        Args:
            filepath: Path to save directory
        """
        os.makedirs(filepath, exist_ok=True)

        # Save model and tokenizer
        self.model.save_pretrained(filepath)
        self.tokenizer.save_pretrained(filepath)

        # Save training history
        import json
        history_path = os.path.join(filepath, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)

        # Save class weights if available
        if self.class_weights is not None:
            weights_path = os.path.join(filepath, 'class_weights.json')
            with open(weights_path, 'w') as f:
                json.dump({
                    'weights': self.class_weights.cpu().tolist(),
                    'description': 'Class weights computed from training data to handle imbalance'
                }, f, indent=2)

        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """
        Load a trained model.

        Args:
            filepath: Path to saved model directory
        """
        self.model = AutoModelForSequenceClassification.from_pretrained(filepath)
        self.tokenizer = AutoTokenizer.from_pretrained(filepath)
        self.model.to(self.device)

        # Initialize a default loss function for evaluation/prediction
        # (class weights would have been used during training)
        self.loss_fn = nn.CrossEntropyLoss()

        # Load training history if available
        import json
        history_path = os.path.join(filepath, 'training_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                self.training_history = json.load(f)

        # Load class weights if available
        weights_path = os.path.join(filepath, 'class_weights.json')
        if os.path.exists(weights_path):
            with open(weights_path, 'r') as f:
                weights_data = json.load(f)
                self.class_weights = torch.tensor(weights_data['weights'], dtype=torch.float32).to(self.device)
                self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)
                logger.info(f"Loaded class weights: {weights_data['weights']}")

        logger.info(f"Model loaded from {filepath}")
