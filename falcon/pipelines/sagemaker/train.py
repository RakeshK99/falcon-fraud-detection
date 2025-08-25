"""
XGBoost Training Script for Fraud Detection
Handles model training with hyperparameter tuning and class imbalance
"""

import os
import sys
import json
import logging
import argparse
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_score
import joblib
from typing import Dict, Any, Tuple

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionTrainer:
    """XGBoost trainer for fraud detection"""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.target_column = 'Class'
        self.model_dir = '/opt/ml/model'
        self.output_dir = '/opt/ml/output'
        
    def load_data(self, train_path: str, validation_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load training and validation data"""
        logger.info(f"Loading training data from {train_path}")
        train_df = pd.read_csv(os.path.join(train_path, 'train.csv'))
        
        logger.info(f"Loading validation data from {validation_path}")
        val_df = pd.read_csv(os.path.join(validation_path, 'validation.csv'))
        
        # Identify feature columns (exclude target and metadata columns)
        exclude_columns = [self.target_column, 'transaction_id', 'timestamp', 'merchant_category', 'location']
        self.feature_columns = [col for col in train_df.columns if col not in exclude_columns]
        
        logger.info(f"Training set: {len(train_df)} samples, {len(self.feature_columns)} features")
        logger.info(f"Validation set: {len(val_df)} samples")
        logger.info(f"Fraud rate - Train: {train_df[self.target_column].mean():.4f}, Val: {val_df[self.target_column].mean():.4f}")
        
        return train_df, val_df
    
    def prepare_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> Tuple[xgb.DMatrix, xgb.DMatrix]:
        """Prepare data for XGBoost training"""
        logger.info("Preparing data for XGBoost...")
        
        # Extract features and target
        X_train = train_df[self.feature_columns]
        y_train = train_df[self.target_column]
        X_val = val_df[self.feature_columns]
        y_val = val_df[self.target_column]
        
        # Create DMatrix objects
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val, label=y_val)
        
        return dtrain, dval
    
    def calculate_class_weights(self, y_train: pd.Series) -> Dict[int, float]:
        """Calculate class weights to handle imbalance"""
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        
        class_weights = dict(zip(classes, weights))
        logger.info(f"Class weights: {class_weights}")
        
        return class_weights
    
    def train_model(self, dtrain: xgb.DMatrix, dval: xgb.DMatrix, 
                   hyperparameters: Dict[str, Any]) -> xgb.Booster:
        """Train XGBoost model"""
        logger.info("Training XGBoost model...")
        
        # Prepare training parameters
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'tree_method': 'hist',  # Faster training
            'random_state': 42,
            **hyperparameters
        }
        
        # Add class weights if specified
        if 'scale_pos_weight' not in params:
            # Calculate scale_pos_weight from class weights
            y_train = dtrain.get_label()
            class_weights = self.calculate_class_weights(pd.Series(y_train))
            params['scale_pos_weight'] = class_weights[1] / class_weights[0]
            logger.info(f"Using scale_pos_weight: {params['scale_pos_weight']:.2f}")
        
        # Training callbacks
        callbacks = [
            xgb.callback.EvaluationMonitor(period=10),
            xgb.callback.EarlyStopping(rounds=20, save_best=True)
        ]
        
        # Train model
        self.model = xgb.train(
            params,
            dtrain,
            num_boost_round=hyperparameters.get('num_round', 100),
            evals=[(dtrain, 'train'), (dval, 'validation')],
            callbacks=callbacks,
            verbose_eval=10
        )
        
        logger.info("Model training completed")
        return self.model
    
    def evaluate_model(self, model: xgb.Booster, dval: xgb.DMatrix, 
                      val_df: pd.DataFrame) -> Dict[str, float]:
        """Evaluate model performance"""
        logger.info("Evaluating model...")
        
        # Make predictions
        y_pred_proba = model.predict(dval)
        y_pred = (y_pred_proba > 0.5).astype(int)
        y_true = val_df[self.target_column]
        
        # Calculate metrics
        metrics = {}
        
        # AUC-ROC
        metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
        
        # Classification report
        report = classification_report(y_true, y_pred, output_dict=True)
        metrics['precision'] = report['weighted avg']['precision']
        metrics['recall'] = report['weighted avg']['recall']
        metrics['f1_score'] = report['weighted avg']['f1-score']
        metrics['accuracy'] = report['accuracy']
        
        # Fraud-specific metrics
        if '1' in report:
            metrics['fraud_precision'] = report['1']['precision']
            metrics['fraud_recall'] = report['1']['recall']
            metrics['fraud_f1'] = report['1']['f1-score']
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['true_negatives'] = int(cm[0, 0])
        metrics['false_positives'] = int(cm[0, 1])
        metrics['false_negatives'] = int(cm[1, 0])
        metrics['true_positives'] = int(cm[1, 1])
        
        # Log metrics
        logger.info("Model Performance Metrics:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def save_model(self, model: xgb.Booster, metrics: Dict[str, float]):
        """Save model and metadata"""
        logger.info(f"Saving model to {self.model_dir}")
        
        # Create model directory
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Save XGBoost model
        model_path = os.path.join(self.model_dir, 'model.json')
        model.save_model(model_path)
        
        # Save feature names
        feature_names_path = os.path.join(self.model_dir, 'feature_names.json')
        with open(feature_names_path, 'w') as f:
            json.dump(self.feature_columns, f)
        
        # Save metrics
        metrics_path = os.path.join(self.model_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Save model metadata
        metadata = {
            'model_type': 'xgboost',
            'feature_count': len(self.feature_columns),
            'feature_columns': self.feature_columns,
            'target_column': self.target_column,
            'training_date': pd.Timestamp.now().isoformat(),
            'metrics': metrics
        }
        
        metadata_path = os.path.join(self.model_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Model saved successfully")
    
    def feature_importance_analysis(self, model: xgb.Booster) -> pd.DataFrame:
        """Analyze feature importance"""
        logger.info("Analyzing feature importance...")
        
        # Get feature importance scores
        importance_scores = model.get_score(importance_type='gain')
        
        # Create DataFrame
        importance_df = pd.DataFrame([
            {'feature': feature, 'importance': score}
            for feature, score in importance_scores.items()
        ])
        
        # Sort by importance
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        # Save feature importance
        importance_path = os.path.join(self.model_dir, 'feature_importance.json')
        importance_df.to_json(importance_path, orient='records', indent=2)
        
        logger.info("Top 10 most important features:")
        for _, row in importance_df.head(10).iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        return importance_df
    
    def train(self, train_path: str, validation_path: str, 
              hyperparameters: Dict[str, Any]) -> Dict[str, float]:
        """Complete training pipeline"""
        logger.info("Starting training pipeline...")
        
        # Load data
        train_df, val_df = self.load_data(train_path, validation_path)
        
        # Prepare data
        dtrain, dval = self.prepare_data(train_df, val_df)
        
        # Train model
        model = self.train_model(dtrain, dval, hyperparameters)
        
        # Evaluate model
        metrics = self.evaluate_model(model, dval, val_df)
        
        # Feature importance analysis
        importance_df = self.feature_importance_analysis(model)
        
        # Save model
        self.save_model(model, metrics)
        
        logger.info("Training pipeline completed successfully")
        return metrics


def main():
    """Main function for SageMaker training job"""
    parser = argparse.ArgumentParser(description="Train XGBoost fraud detection model")
    parser.add_argument("--train", type=str, required=True, help="Training data path")
    parser.add_argument("--validation", type=str, required=True, help="Validation data path")
    parser.add_argument("--max-depth", type=int, default=6, help="Maximum tree depth")
    parser.add_argument("--eta", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--subsample", type=float, default=0.8, help="Subsample ratio")
    parser.add_argument("--colsample-bytree", type=float, default=0.8, help="Column subsample ratio")
    parser.add_argument("--num-round", type=int, default=100, help="Number of boosting rounds")
    parser.add_argument("--scale-pos-weight", type=float, default=None, help="Scale positive weight")
    
    args = parser.parse_args()
    
    # Prepare hyperparameters
    hyperparameters = {
        'max_depth': args.max_depth,
        'eta': args.eta,
        'subsample': args.subsample,
        'colsample_bytree': args.colsample_bytree,
        'num_round': args.num_round
    }
    
    if args.scale_pos_weight:
        hyperparameters['scale_pos_weight'] = args.scale_pos_weight
    
    # Initialize trainer
    trainer = FraudDetectionTrainer()
    
    # Run training
    try:
        metrics = trainer.train(
            train_path=args.train,
            validation_path=args.validation,
            hyperparameters=hyperparameters
        )
        
        print("Training completed successfully")
        print(f"Final metrics: {metrics}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
