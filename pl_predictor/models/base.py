"""Base model classes and interfaces."""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
import joblib
import os
from pathlib import Path

from ..config import settings


class BaseModel(ABC):
    """Base class for all prediction models."""
    
    def __init__(self, model_id: str, model_type: str):
        self.model_id = model_id
        self.model_type = model_type
        self.is_trained = False
        self.calibrated = False
        self.feature_names = None
        self.target_classes = ["home_win", "draw", "away_win"]
    
    @abstractmethod
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, float]:
        """Train the model."""
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        pass
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        y_pred_proba = self.predict_proba(X)
        y_pred = self.predict(X)
        
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        metrics = {
            "log_loss": log_loss(y_int, y_pred_proba),
            "accuracy": accuracy_score(y_int, y_pred)
        }
        
        return metrics
    
    def calibrate(self, X: np.ndarray, y: np.ndarray) -> None:
        """Calibrate model probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before calibration")
        
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        self.calibrated_model = CalibratedClassifierCV(self.model, method='isotonic', cv=3)
        self.calibrated_model.fit(X, y_int)
        self.calibrated = True
    
    def predict_proba_calibrated(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated probabilities."""
        if not self.calibrated:
            return self.predict_proba(X)
        return self.calibrated_model.predict_proba(X)
    
    def save(self, model_dir: str = None) -> str:
        """Save model to disk."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_dir = Path(model_dir or settings.models_dir) / self.model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = model_dir / "model.pkl"
        joblib.dump(self.model, model_path)
        
        # Save metadata
        metadata = {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "is_trained": self.is_trained,
            "calibrated": self.calibrated,
            "feature_names": self.feature_names,
            "target_classes": self.target_classes
        }
        
        metadata_path = model_dir / "metadata.json"
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return str(model_dir)
    
    def load(self, model_dir: str) -> None:
        """Load model from disk."""
        model_dir = Path(model_dir)
        
        # Load model
        model_path = model_dir / "model.pkl"
        self.model = joblib.load(model_path)
        
        # Load metadata
        metadata_path = model_dir / "metadata.json"
        import json
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.model_id = metadata["model_id"]
        self.model_type = metadata["model_type"]
        self.is_trained = metadata["is_trained"]
        self.calibrated = metadata["calibrated"]
        self.feature_names = metadata["feature_names"]
        self.target_classes = metadata["target_classes"]


class ModelEnsemble:
    """Ensemble of multiple models."""
    
    def __init__(self, models: List[BaseModel], weights: Optional[List[float]] = None):
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.is_trained = all(model.is_trained for model in models)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities using ensemble."""
        if not self.is_trained:
            raise ValueError("All models must be trained")
        
        predictions = []
        for model, weight in zip(self.models, self.weights):
            pred = model.predict_proba(X)
            predictions.append(pred * weight)
        
        return np.sum(predictions, axis=0)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels using ensemble."""
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate ensemble performance."""
        y_pred_proba = self.predict_proba(X)
        y_pred = self.predict(X)
        
        # Convert string labels to integers
        target_classes = self.models[0].target_classes
        label_to_int = {label: i for i, label in enumerate(target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        metrics = {
            "log_loss": log_loss(y_int, y_pred_proba),
            "accuracy": accuracy_score(y_int, y_pred)
        }
        
        return metrics
