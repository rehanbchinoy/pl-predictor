"""XGBoost model for Premier League predictions."""

import numpy as np
import xgboost as xgb
from typing import Dict, Any

from .base import BaseModel


class XGBoostModel(BaseModel):
    """XGBoost model for W/D/L predictions."""
    
    def __init__(self, model_id: str = "xgboost", **kwargs):
        super().__init__(model_id, "xgboost")
        
        # Model parameters
        self.params = {
            "objective": "multi:softprob",
            "num_class": 3,
            "max_depth": kwargs.get("max_depth", 6),
            "learning_rate": kwargs.get("learning_rate", 0.1),
            "n_estimators": kwargs.get("n_estimators", 100),
            "subsample": kwargs.get("subsample", 0.8),
            "colsample_bytree": kwargs.get("colsample_bytree", 0.8),
            "random_state": kwargs.get("random_state", 42),
            "eval_metric": "mlogloss"
        }
        
        # Initialize model
        self.model = xgb.XGBClassifier(**self.params)
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, float]:
        """Train the XGBoost model."""
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        # Train model
        self.model.fit(X, y_int)
        self.is_trained = True
        
        # Evaluate on training data
        train_metrics = self.evaluate(X, y)
        
        return train_metrics
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        importance = self.model.feature_importances_
        feature_names = self.feature_names or [f"feature_{i}" for i in range(len(importance))]
        
        return dict(zip(feature_names, importance.tolist()))
    
    def get_booster_info(self) -> Dict[str, Any]:
        """Get booster information."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting booster info")
        
        booster = self.model.get_booster()
        return {
            "num_trees": booster.num_boosted_rounds(),
            "feature_names": booster.feature_names,
            "attributes": booster.attributes
        }
