"""Logistic Regression model for Premier League predictions."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, log_loss
from typing import List, Dict, Tuple, Optional
import joblib
import os
from datetime import datetime

from .base import BaseModel


class LogisticRegressionModel(BaseModel):
    """Logistic Regression model for match outcome prediction."""
    
    def __init__(self, model_id: str = "logistic_regression_v1"):
        super().__init__(model_id, "LogisticRegression")
        self.model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            multi_class='ovr',  # One-vs-Rest for 3 classes
            solver='liblinear'
        )
        self.scaler = StandardScaler()
        self.feature_columns = None
    
    def prepare_features(self, training_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for training."""
        if not training_data:
            raise ValueError("No training data provided")
        
        # Convert to DataFrame
        df = pd.DataFrame([item['features'] for item in training_data])
        
        # Define feature columns (exclude non-numeric and target columns)
        exclude_columns = ['fixture_id', 'outcome', 'home_goals', 'away_goals']
        self.feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # Select features
        X = df[self.feature_columns].fillna(0).values
        y = np.array([item['outcome'] for item in training_data])
        
        return X, y
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, float]:
        """Train the logistic regression model."""
        print(f"Training logistic regression model with {len(X)} samples...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model.fit(X_scaled, y)
        
        # Evaluate on training data
        train_score = self.model.score(X_scaled, y)
        
        self.is_trained = True
        self.feature_names = [f"feature_{i}" for i in range(X.shape[1])]
        
        metrics = {
            'train_accuracy': train_score,
            'n_features': X.shape[1],
            'n_samples': len(X)
        }
        
        print(f"Training complete. Training accuracy: {train_score:.3f}")
        return metrics
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def features_to_array(self, features: Dict) -> np.ndarray:
        """Convert features dict to numpy array."""
        if not self.feature_columns:
            raise ValueError("Feature columns not defined. Train the model first.")
        
        return np.array([features.get(col, 0) for col in self.feature_columns]).reshape(1, -1)
    
    def predict_single(self, features: Dict) -> Dict[str, float]:
        """Make prediction for a single fixture."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Prepare features
        feature_vector = self.features_to_array(features)
        
        # Get probabilities
        probabilities = self.predict_proba(feature_vector)[0]
        
        # Map to outcome names
        outcome_names = ['away_win', 'draw', 'home_win']
        outcome_probs = dict(zip(outcome_names, probabilities))
        
        # Calculate confidence (max probability)
        confidence = max(probabilities)
        
        return {
            'p_home': outcome_probs['home_win'],
            'p_draw': outcome_probs['draw'],
            'p_away': outcome_probs['away_win'],
            'confidence': confidence,
            'predicted_outcome': outcome_names[np.argmax(probabilities)]
        }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        # Get coefficients for each class
        coefficients = self.model.coef_
        feature_importance = {}
        
        for i, feature in enumerate(self.feature_names):
            # Average absolute coefficient across all classes
            importance = np.mean(np.abs(coefficients[:, i]))
            feature_importance[feature] = importance
        
        # Sort by importance
        return dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    def save(self, model_dir: str = None) -> str:
        """Save model and scaler to disk."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        from pathlib import Path
        from ..config import settings
        import json
        
        model_dir = Path(model_dir or settings.models_dir) / self.model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = model_dir / "model.pkl"
        joblib.dump(self.model, model_path)
        
        # Save scaler
        scaler_path = model_dir / "scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # Save metadata
        metadata = {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "is_trained": self.is_trained,
            "calibrated": self.calibrated,
            "feature_names": self.feature_names,
            "feature_columns": self.feature_columns,
            "target_classes": self.target_classes
        }
        
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return str(model_dir)
    
    def load(self, model_dir: str) -> None:
        """Load model and scaler from disk."""
        from pathlib import Path
        import json
        
        model_dir = Path(model_dir)
        
        # Load model
        model_path = model_dir / "model.pkl"
        self.model = joblib.load(model_path)
        
        # Load scaler
        scaler_path = model_dir / "scaler.pkl"
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        else:
            # Fallback: create new scaler (this shouldn't happen with proper saving)
            self.scaler = StandardScaler()
        
        # Load metadata
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.model_id = metadata["model_id"]
        self.model_type = metadata["model_type"]
        self.is_trained = metadata["is_trained"]
        self.calibrated = metadata["calibrated"]
        self.feature_names = metadata["feature_names"]
        self.feature_columns = metadata.get("feature_columns", metadata["feature_names"])
        self.target_classes = metadata["target_classes"]