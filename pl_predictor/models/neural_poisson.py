"""Neural Poisson model for Premier League predictions using PyTorch Lightning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any, Tuple, Optional
from sklearn.preprocessing import StandardScaler

from .base import BaseModel


class PoissonHead(nn.Module):
    """Neural network head that outputs Poisson parameters for home and away goals."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 2)  # Home and away goal rates
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.softplus(self.fc3(x))  # Ensure positive rates
        return x


class NeuralPoissonModel(pl.LightningModule):
    """PyTorch Lightning module for Neural Poisson model."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 64, learning_rate: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        self.poisson_head = PoissonHead(input_dim, hidden_dim)
        self.learning_rate = learning_rate
        
    def forward(self, x):
        return self.poisson_head(x)
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        rates = self(x)
        
        # y should be [home_goals, away_goals]
        home_goals, away_goals = y[:, 0], y[:, 1]
        home_rate, away_rate = rates[:, 0], rates[:, 1]
        
        # Poisson negative log likelihood
        home_loss = -torch.distributions.Poisson(home_rate).log_prob(home_goals.float()).mean()
        away_loss = -torch.distributions.Poisson(away_rate).log_prob(away_goals.float()).mean()
        
        loss = home_loss + away_loss
        
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        rates = self(x)
        
        home_goals, away_goals = y[:, 0], y[:, 1]
        home_rate, away_rate = rates[:, 0], rates[:, 1]
        
        # Poisson negative log likelihood
        home_loss = -torch.distributions.Poisson(home_rate).log_prob(home_goals.float()).mean()
        away_loss = -torch.distributions.Poisson(away_rate).log_prob(away_goals.float()).mean()
        
        loss = home_loss + away_loss
        
        self.log('val_loss', loss)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)
    
    def predict_rates(self, x):
        """Predict goal rates for given input."""
        with torch.no_grad():
            rates = self(x)
            return rates.cpu().numpy()


class NeuralPoissonWrapper(BaseModel):
    """Wrapper for Neural Poisson model to match BaseModel interface."""
    
    def __init__(self, model_id: str = "neural_poisson", **kwargs):
        super().__init__(model_id, "neural_poisson")
        
        self.hidden_dim = kwargs.get("hidden_dim", 64)
        self.learning_rate = kwargs.get("learning_rate", 1e-3)
        self.max_epochs = kwargs.get("max_epochs", 100)
        self.batch_size = kwargs.get("batch_size", 32)
        
        self.model = None
        self.scaler = StandardScaler()
        self.trainer = None
    
    def train(self, X: np.ndarray, y: np.ndarray, **kwargs) -> Dict[str, float]:
        """Train the neural Poisson model."""
        # Convert string labels to goal counts
        y_goals = self._convert_labels_to_goals(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_scaled)
        y_tensor = torch.LongTensor(y_goals)
        
        # Create dataset and dataloader
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Initialize model
        input_dim = X_scaled.shape[1]
        self.model = NeuralPoissonModel(input_dim, self.hidden_dim, self.learning_rate)
        
        # Initialize trainer
        self.trainer = pl.Trainer(
            max_epochs=self.max_epochs,
            accelerator='auto',
            devices=1 if torch.cuda.is_available() else None,
            enable_progress_bar=False,
            logger=False
        )
        
        # Train model
        self.trainer.fit(self.model, dataloader)
        self.is_trained = True
        
        # Evaluate on training data
        train_metrics = self.evaluate(X, y)
        
        return train_metrics
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict W/D/L probabilities using Poisson model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled)
        
        # Predict goal rates
        rates = self.model.predict_rates(X_tensor)
        
        # Convert to W/D/L probabilities
        probabilities = []
        for home_rate, away_rate in rates:
            # Calculate probabilities for different goal combinations
            # We'll use a truncated Poisson (0-5 goals) for efficiency
            max_goals = 5
            
            prob_matrix = np.zeros((max_goals + 1, max_goals + 1))
            for h in range(max_goals + 1):
                for a in range(max_goals + 1):
                    prob_h = torch.distributions.Poisson(torch.tensor(home_rate)).log_prob(torch.tensor(h)).exp().item()
                    prob_a = torch.distributions.Poisson(torch.tensor(away_rate)).log_prob(torch.tensor(a)).exp().item()
                    prob_matrix[h, a] = prob_h * prob_a
            
            # Calculate W/D/L probabilities
            p_home = np.sum(np.triu(prob_matrix, k=1))  # Home wins
            p_draw = np.sum(np.diag(prob_matrix))       # Draws
            p_away = np.sum(np.tril(prob_matrix, k=-1)) # Away wins
            
            # Normalize
            total = p_home + p_draw + p_away
            probabilities.append([p_home / total, p_draw / total, p_away / total])
        
        return np.array(probabilities)
    
    def _convert_labels_to_goals(self, y: np.ndarray) -> np.ndarray:
        """Convert W/D/L labels to goal counts (simplified)."""
        # This is a simplified conversion - in practice, you'd use actual goal data
        goals = []
        for label in y:
            if label == "home_win":
                goals.append([2, 1])  # Home wins 2-1
            elif label == "away_win":
                goals.append([1, 2])  # Away wins 1-2
            else:  # draw
                goals.append([1, 1])  # Draws 1-1
        
        return np.array(goals)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting model info")
        
        return {
            "hidden_dim": self.hidden_dim,
            "learning_rate": self.learning_rate,
            "max_epochs": self.max_epochs,
            "batch_size": self.batch_size,
            "input_dim": self.model.poisson_head.fc1.in_features
        }
