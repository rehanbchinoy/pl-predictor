"""Enhanced ensemble model for Premier League predictions."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import classification_report, accuracy_score, log_loss
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

from .base import BaseModel
from .enhanced_feature_engineer import EnhancedFeatureEngineer


class EnhancedEnsembleModel(BaseModel):
    """Advanced ensemble model combining multiple algorithms with proper validation."""
    
    def __init__(self, model_id: str = "enhanced_ensemble_v1"):
        super().__init__(model_id, "ensemble")
        
        # Initialize feature engineer
        self.feature_engineer = EnhancedFeatureEngineer()
        
        # Initialize base models
        self.models = {
            'logistic': LogisticRegression(
                random_state=42,
                max_iter=2000,
                multi_class='ovr',
                solver='liblinear',
                class_weight='balanced'
            ),
            'xgboost': xgb.XGBClassifier(
                random_state=42,
                max_depth=6,
                learning_rate=0.1,
                n_estimators=200,
                subsample=0.8,
                colsample_bytree=0.8,
                objective='multi:softprob',
                num_class=3,
                eval_metric='mlogloss',
                scale_pos_weight=1
            ),
            'random_forest': RandomForestClassifier(
                random_state=42,
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight='balanced'
            ),
            'neural_net': MLPClassifier(
                random_state=42,
                hidden_layer_sizes=(100, 50),
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.1
            )
        }
        
        # Ensemble voting classifier
        self.ensemble = VotingClassifier(
            estimators=[
                ('lr', self.models['logistic']),
                ('xgb', self.models['xgboost']),
                ('rf', self.models['random_forest']),
                ('nn', self.models['neural_net'])
            ],
            voting='soft'
        )
        
        # Scalers for different models
        self.scalers = {
            'logistic': StandardScaler(),
            'xgboost': None,  # XGBoost doesn't need scaling
            'random_forest': None,  # RF doesn't need scaling
            'neural_net': RobustScaler()
        }
        
        # Feature selectors
        self.feature_selectors = {}
        
        # Class balancing
        self.smote = SMOTETomek(random_state=42)
        
        # Calibrated models for better probability estimates
        self.calibrated_models = {}
        
        # Feature names
        self.feature_names = None
        self.selected_features = None
    
    def prepare_features(self, training_data: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare enhanced features for training."""
        if not training_data:
            raise ValueError("No training data provided")
        
        # Convert to DataFrame
        df = pd.DataFrame([item['features'] for item in training_data])
        
        # Remove non-feature columns
        exclude_columns = ['fixture_id', 'target', 'home_goals', 'away_goals']
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # Select features
        X = df[feature_columns].fillna(0).values
        y = np.array([item['target'] for item in training_data])
        
        # Store feature names
        self.feature_names = feature_columns
        
        return X, y
    
    def feature_selection(self, X: np.ndarray, y: np.ndarray, method: str = 'kbest') -> np.ndarray:
        """Perform feature selection to remove irrelevant features."""
        if method == 'kbest':
            # Select top K features using F-test
            k = min(30, X.shape[1] // 2)  # Select top half or 30 features
            selector = SelectKBest(score_func=f_classif, k=k)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = selector.get_support(indices=True)
            
        elif method == 'rfe':
            # Recursive feature elimination
            estimator = RandomForestClassifier(n_estimators=50, random_state=42)
            k = min(25, X.shape[1] // 2)
            selector = RFE(estimator, n_features_to_select=k)
            X_selected = selector.fit_transform(X, y)
            self.selected_features = selector.get_support(indices=True)
            
        else:
            X_selected = X
            self.selected_features = np.arange(X.shape[1])
        
        return X_selected
    
    def balance_classes(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Balance classes using SMOTE and Tomek links."""
        try:
            X_balanced, y_balanced = self.smote.fit_resample(X, y)
            return X_balanced, y_balanced
        except Exception as e:
            print(f"Class balancing failed: {e}. Using original data.")
            return X, y
    
    def train_individual_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train individual models with proper preprocessing."""
        model_scores = {}
        
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            # Prepare data for this model
            X_processed = X.copy()
            
            # Apply scaling if needed
            if self.scalers[name] is not None:
                X_processed = self.scalers[name].fit_transform(X_processed)
            
            # Train model
            model.fit(X_processed, y_int)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_processed, y_int, cv=tscv, scoring='accuracy')
            model_scores[name] = {
                'mean_cv_score': np.mean(cv_scores),
                'std_cv_score': np.std(cv_scores),
                'train_score': model.score(X_processed, y_int)
            }
            
            print(f"{name} - CV Score: {np.mean(cv_scores):.3f} (+/- {np.std(cv_scores)*2:.3f})")
        
        return model_scores
    
    def train_ensemble(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Train the ensemble model."""
        print("Training ensemble model...")
        
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        # Train ensemble
        self.ensemble.fit(X, y_int)
        
        # Evaluate ensemble
        ensemble_score = self.ensemble.score(X, y_int)
        
        # Cross-validation for ensemble
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = cross_val_score(self.ensemble, X, y_int, cv=tscv, scoring='accuracy')
        
        return {
            'ensemble_train_score': ensemble_score,
            'ensemble_cv_mean': np.mean(cv_scores),
            'ensemble_cv_std': np.std(cv_scores)
        }
    
    def calibrate_models(self, X: np.ndarray, y: np.ndarray):
        """Calibrate models for better probability estimates."""
        print("Calibrating models...")
        
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_int = np.array([label_to_int[label] for label in y])
        
        for name, model in self.models.items():
            # Prepare data
            X_processed = X.copy()
            if self.scalers[name] is not None:
                X_processed = self.scalers[name].transform(X_processed)
            
            # Calibrate
            calibrated = CalibratedClassifierCV(model, method='isotonic', cv=3)
            calibrated.fit(X_processed, y_int)
            self.calibrated_models[name] = calibrated
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, float]:
        """Train the enhanced ensemble model."""
        print(f"Training enhanced ensemble model with {len(X)} samples...")
        
        # Feature selection
        print("Performing feature selection...")
        X_selected = self.feature_selection(X, y, method=kwargs.get('feature_selection', 'kbest'))
        
        # Class balancing
        print("Balancing classes...")
        X_balanced, y_balanced = self.balance_classes(X_selected, y)
        
        print(f"Features after selection: {X_selected.shape[1]}")
        print(f"Samples after balancing: {len(y_balanced)}")
        
        # Train individual models
        individual_scores = self.train_individual_models(X_balanced, y_balanced)
        
        # Train ensemble
        ensemble_scores = self.train_ensemble(X_balanced, y_balanced)
        
        # Calibrate models
        self.calibrate_models(X_balanced, y_balanced)
        
        # Combine results
        metrics = {
            'n_features': X_selected.shape[1],
            'n_samples': len(y_balanced),
            **individual_scores,
            **ensemble_scores
        }
        
        self.is_trained = True
        
        print(f"Training complete. Ensemble CV Score: {ensemble_scores['ensemble_cv_mean']:.3f}")
        return metrics
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities using ensemble."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Apply feature selection
        if self.selected_features is not None:
            X = X[:, self.selected_features]
        
        # Convert string labels to integers for ensemble
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        
        # Get ensemble predictions
        probabilities = self.ensemble.predict_proba(X)
        
        return probabilities
    
    def predict_single(self, features: Dict) -> Dict[str, float]:
        """Make prediction for a single fixture."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Convert features to array
        if self.feature_names is None:
            raise ValueError("Feature names not available")
        
        feature_vector = np.array([features.get(name, 0) for name in self.feature_names])
        if self.selected_features is not None:
            feature_vector = feature_vector[self.selected_features]
        
        feature_vector = feature_vector.reshape(1, -1)
        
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
        """Get feature importance from the ensemble."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting feature importance")
        
        # Get feature importance from Random Forest
        rf_importance = self.models['random_forest'].feature_importances_
        
        # Get feature importance from XGBoost
        xgb_importance = self.models['xgboost'].feature_importances_
        
        # Average the importances
        if self.selected_features is not None:
            feature_names = [self.feature_names[i] for i in self.selected_features]
        else:
            feature_names = self.feature_names
        
        importance_scores = (rf_importance + xgb_importance) / 2
        
        feature_importance = dict(zip(feature_names, importance_scores))
        
        # Sort by importance
        return dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance on test data."""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        # Apply feature selection
        if self.selected_features is not None:
            X_test = X_test[:, self.selected_features]
        
        # Convert string labels to integers
        label_to_int = {label: i for i, label in enumerate(self.target_classes)}
        y_test_int = np.array([label_to_int[label] for label in y_test])
        
        # Get predictions
        y_pred_proba = self.predict_proba(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_int, y_pred)
        logloss = log_loss(y_test_int, y_pred_proba)
        
        # Classification report
        report = classification_report(y_test_int, y_pred, target_names=self.target_classes, output_dict=True)
        
        return {
            'accuracy': accuracy,
            'log_loss': logloss,
            'classification_report': report
        }
    
    def save(self, model_dir: str = None) -> str:
        """Save the enhanced ensemble model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        from pathlib import Path
        import joblib
        import json
        
        model_dir = Path(model_dir or "models") / self.model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save ensemble
        joblib.dump(self.ensemble, model_dir / "ensemble.pkl")
        
        # Save individual models
        for name, model in self.models.items():
            joblib.dump(model, model_dir / f"{name}.pkl")
        
        # Save scalers
        for name, scaler in self.scalers.items():
            if scaler is not None:
                joblib.dump(scaler, model_dir / f"{name}_scaler.pkl")
        
        # Save metadata
        metadata = {
            "model_id": self.model_id,
            "model_type": self.model_type,
            "is_trained": self.is_trained,
            "feature_names": self.feature_names,
            "selected_features": self.selected_features.tolist() if self.selected_features is not None else None,
            "target_classes": self.target_classes
        }
        
        with open(model_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return str(model_dir)
