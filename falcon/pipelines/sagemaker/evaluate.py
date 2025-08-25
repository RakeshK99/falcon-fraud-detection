"""
Model Evaluation Script for Fraud Detection
Evaluates model performance on test data and generates comprehensive metrics
"""

import os
import sys
import json
import logging
import argparse
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    precision_recall_curve, average_precision_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionEvaluator:
    """Evaluates fraud detection model performance"""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.target_column = 'Class'
        
    def load_model(self, model_path: str):
        """Load trained XGBoost model"""
        logger.info(f"Loading model from {model_path}")
        
        # Load XGBoost model
        model_file = os.path.join(model_path, 'model.json')
        self.model = xgb.Booster()
        self.model.load_model(model_file)
        
        # Load feature names
        feature_names_file = os.path.join(model_path, 'feature_names.json')
        with open(feature_names_file, 'r') as f:
            self.feature_columns = json.load(f)
        
        logger.info(f"Model loaded with {len(self.feature_columns)} features")
    
    def load_test_data(self, test_path: str) -> pd.DataFrame:
        """Load test data"""
        logger.info(f"Loading test data from {test_path}")
        
        test_file = os.path.join(test_path, 'test.csv')
        test_df = pd.read_csv(test_file)
        
        logger.info(f"Test set: {len(test_df)} samples")
        logger.info(f"Fraud rate: {test_df[self.target_column].mean():.4f}")
        
        return test_df
    
    def prepare_test_data(self, test_df: pd.DataFrame) -> xgb.DMatrix:
        """Prepare test data for prediction"""
        # Extract features
        X_test = test_df[self.feature_columns]
        y_test = test_df[self.target_column]
        
        # Create DMatrix
        dtest = xgb.DMatrix(X_test, label=y_test)
        
        return dtest
    
    def make_predictions(self, dtest: xgb.DMatrix) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions on test data"""
        logger.info("Making predictions...")
        
        # Get probability predictions
        y_pred_proba = self.model.predict(dtest)
        
        # Convert to binary predictions using 0.5 threshold
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        return y_pred_proba, y_pred
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         y_pred_proba: np.ndarray) -> Dict[str, Any]:
        """Calculate comprehensive evaluation metrics"""
        logger.info("Calculating evaluation metrics...")
        
        metrics = {}
        
        # Basic classification metrics
        report = classification_report(y_true, y_pred, output_dict=True)
        
        metrics['accuracy'] = report['accuracy']
        metrics['precision'] = report['weighted avg']['precision']
        metrics['recall'] = report['weighted avg']['recall']
        metrics['f1_score'] = report['weighted avg']['f1-score']
        
        # Fraud-specific metrics
        if '1' in report:
            metrics['fraud_precision'] = report['1']['precision']
            metrics['fraud_recall'] = report['1']['recall']
            metrics['fraud_f1'] = report['1']['f1-score']
            metrics['fraud_support'] = report['1']['support']
        
        # Non-fraud metrics
        if '0' in report:
            metrics['non_fraud_precision'] = report['0']['precision']
            metrics['non_fraud_recall'] = report['0']['recall']
            metrics['non_fraud_f1'] = report['0']['f1-score']
            metrics['non_fraud_support'] = report['0']['support']
        
        # AUC-ROC
        metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        
        # Average Precision Score
        metrics['average_precision'] = average_precision_score(y_true, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['true_negatives'] = int(cm[0, 0])
        metrics['false_positives'] = int(cm[0, 1])
        metrics['false_negatives'] = int(cm[1, 0])
        metrics['true_positives'] = int(cm[1, 1])
        
        # Additional metrics
        metrics['sensitivity'] = metrics['true_positives'] / (metrics['true_positives'] + metrics['false_negatives']) if (metrics['true_positives'] + metrics['false_negatives']) > 0 else 0
        metrics['specificity'] = metrics['true_negatives'] / (metrics['true_negatives'] + metrics['false_positives']) if (metrics['true_negatives'] + metrics['false_positives']) > 0 else 0
        
        # Calculate FPR and TPR for ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        metrics['fpr_tpr'] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
        
        # Calculate precision-recall curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        metrics['precision_recall'] = {'precision': precision.tolist(), 'recall': recall.tolist()}
        
        return metrics
    
    def create_confusion_matrix_plot(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                   output_path: str):
        """Create and save confusion matrix plot"""
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Non-Fraud', 'Fraud'],
                   yticklabels=['Non-Fraud', 'Fraud'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add text annotations
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                plt.text(j+0.5, i+0.7, f'{cm[i,j]}\n({cm[i,j]/total*100:.1f}%)',
                        ha='center', va='center')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_roc_curve_plot(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                             output_path: str):
        """Create and save ROC curve plot"""
        plt.figure(figsize=(8, 6))
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = roc_auc_score(y_true, y_pred_proba)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'roc_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_precision_recall_plot(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                   output_path: str):
        """Create and save precision-recall curve plot"""
        plt.figure(figsize=(8, 6))
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        ap_score = average_precision_score(y_true, y_pred_proba)
        
        plt.plot(recall, precision, color='blue', lw=2, 
                label=f'Precision-Recall curve (AP = {ap_score:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'precision_recall_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_prediction_distribution_plot(self, y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                          output_path: str):
        """Create and save prediction distribution plot"""
        plt.figure(figsize=(12, 5))
        
        # Plot 1: Distribution of predictions by class
        plt.subplot(1, 2, 1)
        plt.hist(y_pred_proba[y_true == 0], bins=50, alpha=0.7, label='Non-Fraud', color='blue')
        plt.hist(y_pred_proba[y_true == 1], bins=50, alpha=0.7, label='Fraud', color='red')
        plt.xlabel('Predicted Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Distribution by Class')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Box plot of predictions by class
        plt.subplot(1, 2, 2)
        data_to_plot = [y_pred_proba[y_true == 0], y_pred_proba[y_true == 1]]
        plt.boxplot(data_to_plot, labels=['Non-Fraud', 'Fraud'])
        plt.ylabel('Predicted Probability')
        plt.title('Prediction Distribution Box Plot')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, 'prediction_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def save_evaluation_results(self, metrics: Dict[str, Any], output_path: str):
        """Save evaluation results and plots"""
        logger.info(f"Saving evaluation results to {output_path}")
        
        # Create output directory
        os.makedirs(output_path, exist_ok=True)
        
        # Save metrics
        metrics_file = os.path.join(output_path, 'metrics.json')
        with open(metrics_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Create evaluation summary
        summary = {
            'model_performance': {
                'accuracy': metrics['accuracy'],
                'auc_roc': metrics['auc_roc'],
                'average_precision': metrics['average_precision'],
                'fraud_precision': metrics.get('fraud_precision', 0),
                'fraud_recall': metrics.get('fraud_recall', 0),
                'fraud_f1': metrics.get('fraud_f1', 0)
            },
            'confusion_matrix': {
                'true_negatives': metrics['true_negatives'],
                'false_positives': metrics['false_positives'],
                'false_negatives': metrics['false_negatives'],
                'true_positives': metrics['true_positives']
            },
            'evaluation_date': pd.Timestamp.now().isoformat()
        }
        
        summary_file = os.path.join(output_path, 'evaluation_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Print summary
        logger.info("Evaluation Summary:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
        logger.info(f"  Average Precision: {metrics['average_precision']:.4f}")
        logger.info(f"  Fraud Precision: {metrics.get('fraud_precision', 0):.4f}")
        logger.info(f"  Fraud Recall: {metrics.get('fraud_recall', 0):.4f}")
        logger.info(f"  Fraud F1-Score: {metrics.get('fraud_f1', 0):.4f}")
    
    def evaluate(self, model_path: str, test_path: str, output_path: str) -> Dict[str, Any]:
        """Complete evaluation pipeline"""
        logger.info("Starting evaluation pipeline...")
        
        # Load model
        self.load_model(model_path)
        
        # Load test data
        test_df = self.load_test_data(test_path)
        
        # Prepare test data
        dtest = self.prepare_test_data(test_df)
        
        # Make predictions
        y_pred_proba, y_pred = self.make_predictions(dtest)
        
        # Calculate metrics
        metrics = self.calculate_metrics(test_df[self.target_column].values, y_pred, y_pred_proba)
        
        # Create plots
        self.create_confusion_matrix_plot(test_df[self.target_column].values, y_pred, output_path)
        self.create_roc_curve_plot(test_df[self.target_column].values, y_pred_proba, output_path)
        self.create_precision_recall_plot(test_df[self.target_column].values, y_pred_proba, output_path)
        self.create_prediction_distribution_plot(test_df[self.target_column].values, y_pred_proba, output_path)
        
        # Save results
        self.save_evaluation_results(metrics, output_path)
        
        logger.info("Evaluation pipeline completed successfully")
        return metrics


def main():
    """Main function for SageMaker evaluation job"""
    parser = argparse.ArgumentParser(description="Evaluate fraud detection model")
    parser.add_argument("--model-path", type=str, required=True, help="Model path")
    parser.add_argument("--test-data", type=str, required=True, help="Test data path")
    parser.add_argument("--output-path", type=str, required=True, help="Output path")
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = FraudDetectionEvaluator()
    
    # Run evaluation
    try:
        metrics = evaluator.evaluate(
            model_path=args.model_path,
            test_path=args.test_data,
            output_path=args.output_path
        )
        
        print("Evaluation completed successfully")
        print(f"Final metrics: {metrics}")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
