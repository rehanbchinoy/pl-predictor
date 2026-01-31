#!/usr/bin/env python3
"""Train enhanced ensemble model with improved feature engineering."""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, log_loss
import json
from datetime import datetime

from pl_predictor.database import SessionLocal, Team, Fixture, Result, Feature
from pl_predictor.models.enhanced_feature_engineer import EnhancedFeatureEngineer
from pl_predictor.models.enhanced_ensemble_model import EnhancedEnsembleModel


def get_training_data(db: Session) -> pd.DataFrame:
    """Get training data from database."""
    print("📊 Fetching training data from database...")
    
    # Get completed fixtures with results
    fixtures = db.query(Fixture).join(Result).filter(
        Fixture.status == "finished"
    ).order_by(Fixture.kickoff_utc).all()
    
    print(f"Found {len(fixtures)} completed fixtures")
    
    # Initialize feature engineer
    feature_engineer = EnhancedFeatureEngineer()
    
    # Build enhanced features
    print("🔧 Building enhanced features...")
    df = feature_engineer.build_enhanced_training_features(fixtures, db)
    
    print(f"Generated {len(df)} training samples with {len(df.columns)-1} features")
    return df


def prepare_training_data(df: pd.DataFrame) -> tuple:
    """Prepare data for training."""
    print("🔄 Preparing training data...")
    
    # Separate features and target
    target_column = 'target'
    feature_columns = [col for col in df.columns if col != target_column]
    
    X = df[feature_columns].fillna(0).values
    y = df[target_column].values
    
    print(f"Features shape: {X.shape}")
    print(f"Target distribution: {np.bincount([0 if x == 'home_win' else 1 if x == 'draw' else 2 for x in y])}")
    
    # Split data with time series consideration
    # Use first 80% for training, last 20% for validation
    split_idx = int(len(X) * 0.8)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test, feature_columns


def train_baseline_model(X_train: np.ndarray, y_train: np.ndarray, 
                        X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Train baseline logistic regression for comparison."""
    print("\n🔍 Training baseline logistic regression...")
    
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = LogisticRegression(random_state=42, max_iter=2000, multi_class='ovr')
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # Convert labels for metrics
    label_to_int = {'away_win': 0, 'draw': 1, 'home_win': 2}
    y_test_int = np.array([label_to_int[label] for label in y_test])
    y_pred_int = np.array([label_to_int[label] for label in y_pred])
    
    logloss = log_loss(y_test_int, y_pred_proba)
    
    print(f"Baseline - Train Accuracy: {train_acc:.3f}")
    print(f"Baseline - Test Accuracy: {test_acc:.3f}")
    print(f"Baseline - Log Loss: {logloss:.3f}")
    
    return {
        'model': 'baseline_logistic',
        'train_accuracy': train_acc,
        'test_accuracy': test_acc,
        'log_loss': logloss,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }


def train_enhanced_model(X_train: np.ndarray, y_train: np.ndarray, 
                        X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Train enhanced ensemble model."""
    print("\n🚀 Training enhanced ensemble model...")
    
    # Initialize enhanced model
    model = EnhancedEnsembleModel(model_id="enhanced_ensemble_v1")
    
    # Prepare training data in expected format
    training_data = []
    for i in range(len(X_train)):
        training_data.append({
            'features': {f'feature_{j}': X_train[i, j] for j in range(X_train.shape[1])},
            'target': y_train[i]
        })
    
    # Train model
    metrics = model.train(X_train, y_train, feature_selection='kbest')
    
    # Evaluate on test set
    test_metrics = model.evaluate_model(X_test, y_test)
    
    print(f"Enhanced - Train Accuracy: {metrics['ensemble_train_score']:.3f}")
    print(f"Enhanced - CV Score: {metrics['ensemble_cv_mean']:.3f} (+/- {metrics['ensemble_cv_std']:.3f})")
    print(f"Enhanced - Test Accuracy: {test_metrics['accuracy']:.3f}")
    print(f"Enhanced - Test Log Loss: {test_metrics['log_loss']:.3f}")
    
    # Get feature importance
    feature_importance = model.get_feature_importance()
    print(f"\n🔧 Top 10 Most Important Features:")
    for i, (name, importance) in enumerate(list(feature_importance.items())[:10], 1):
        print(f"  {i:2d}. {name}: {importance:.3f}")
    
    return {
        'model': 'enhanced_ensemble',
        'train_accuracy': metrics['ensemble_train_score'],
        'cv_accuracy': metrics['ensemble_cv_mean'],
        'cv_std': metrics['ensemble_cv_std'],
        'test_accuracy': test_metrics['accuracy'],
        'log_loss': test_metrics['log_loss'],
        'feature_importance': feature_importance,
        'metrics': metrics,
        'test_metrics': test_metrics
    }


def compare_models(baseline_results: dict, enhanced_results: dict):
    """Compare baseline and enhanced model performance."""
    print("\n📊 MODEL COMPARISON")
    print("=" * 50)
    
    print(f"{'Metric':<20} {'Baseline':<12} {'Enhanced':<12} {'Improvement':<12}")
    print("-" * 60)
    
    # Test accuracy comparison
    baseline_acc = baseline_results['test_accuracy']
    enhanced_acc = enhanced_results['test_accuracy']
    acc_improvement = enhanced_acc - baseline_acc
    
    print(f"{'Test Accuracy':<20} {baseline_acc:<12.3f} {enhanced_acc:<12.3f} {acc_improvement:+.3f}")
    
    # Log loss comparison
    baseline_loss = baseline_results['log_loss']
    enhanced_loss = enhanced_results['log_loss']
    loss_improvement = baseline_loss - enhanced_loss  # Lower is better
    
    print(f"{'Log Loss':<20} {baseline_loss:<12.3f} {enhanced_loss:<12.3f} {loss_improvement:+.3f}")
    
    # Cross-validation score
    enhanced_cv = enhanced_results['cv_accuracy']
    cv_std = enhanced_results['cv_std']
    print(f"{'CV Score':<20} {'N/A':<12} {enhanced_cv:.3f}±{cv_std:.3f} {'N/A'}")
    
    print(f"\n🎯 Overall Improvement: {acc_improvement*100:+.1f}% accuracy")
    if acc_improvement > 0:
        print("✅ Enhanced model shows improvement!")
    else:
        print("⚠️  Enhanced model needs further tuning")


def save_results(baseline_results: dict, enhanced_results: dict, feature_columns: list):
    """Save training results and model."""
    print("\n💾 Saving results...")
    
    # Create results directory
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save comparison results
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'baseline': {
            'model': baseline_results['model'],
            'train_accuracy': baseline_results['train_accuracy'],
            'test_accuracy': baseline_results['test_accuracy'],
            'log_loss': baseline_results['log_loss']
        },
        'enhanced': {
            'model': enhanced_results['model'],
            'train_accuracy': enhanced_results['train_accuracy'],
            'cv_accuracy': enhanced_results['cv_accuracy'],
            'cv_std': enhanced_results['cv_std'],
            'test_accuracy': enhanced_results['test_accuracy'],
            'log_loss': enhanced_results['log_loss'],
            'top_features': dict(list(enhanced_results['feature_importance'].items())[:10])
        },
        'improvement': {
            'accuracy_gain': enhanced_results['test_accuracy'] - baseline_results['test_accuracy'],
            'logloss_reduction': baseline_results['log_loss'] - enhanced_results['log_loss']
        },
        'feature_count': len(feature_columns)
    }
    
    with open(f"{results_dir}/model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"Results saved to {results_dir}/")


def main():
    """Main training pipeline."""
    print("🏈 Premier League Predictor - Enhanced Model Training")
    print("=" * 60)
    
    # Get database session
    db = SessionLocal()
    
    try:
        # Get training data
        df = get_training_data(db)
        
        if len(df) == 0:
            print("❌ No training data found!")
            return
        
        # Prepare data
        X_train, X_test, y_train, y_test, feature_columns = prepare_training_data(df)
        
        # Train baseline model
        baseline_results = train_baseline_model(X_train, y_train, X_test, y_test)
        
        # Train enhanced model
        enhanced_results = train_enhanced_model(X_train, y_train, X_test, y_test)
        
        # Compare models
        compare_models(baseline_results, enhanced_results)
        
        # Save results
        save_results(baseline_results, enhanced_results, feature_columns)
        
        print("\n✅ Training complete!")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        db.close()


if __name__ == "__main__":
    main()
