"""
Data Preprocessing for Fraud Detection Model
Handles data cleaning, feature engineering, and train/validation/test splits
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import json
import logging
from typing import Tuple, Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDataPreprocessor:
    """Preprocesses credit card fraud detection data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = [f'V{i}' for i in range(1, 29)]
        self.target_column = 'Class'
        
    def load_data(self, input_path: str) -> pd.DataFrame:
        """Load the credit card fraud dataset"""
        logger.info(f"Loading data from {input_path}")
        
        # Find the CSV file in the input directory
        csv_files = [f for f in os.listdir(input_path) if f.endswith('.csv')]
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {input_path}")
        
        csv_path = os.path.join(input_path, csv_files[0])
        df = pd.read_csv(csv_path)
        
        logger.info(f"Loaded {len(df)} transactions with {len(df.columns)} features")
        logger.info(f"Fraud rate: {df[self.target_column].mean():.4f}")
        
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the dataset"""
        logger.info("Cleaning data...")
        
        # Remove duplicates
        initial_rows = len(df)
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.warning(f"Found missing values: {missing_counts[missing_counts > 0]}")
            # For this dataset, we'll drop rows with missing values
            df = df.dropna()
            logger.info(f"Removed rows with missing values, {len(df)} rows remaining")
        
        # Remove outliers in Amount (very high values that might be errors)
        q99 = df['Amount'].quantile(0.99)
        df = df[df['Amount'] <= q99]
        logger.info(f"Removed amount outliers above ${q99:.2f}")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional features for fraud detection"""
        logger.info("Engineering features...")
        
        # Time-based features
        df['hour_of_day'] = (df['Time'] // 3600) % 24
        df['day_of_week'] = (df['Time'] // (3600 * 24)) % 7
        
        # Amount-based features
        df['amount_log'] = np.log1p(df['Amount'])
        df['amount_sqrt'] = np.sqrt(df['Amount'])
        
        # Amount bins
        df['amount_binned'] = pd.cut(df['Amount'], bins=10, labels=False, include_lowest=True)
        
        # Feature interactions (some PCA features might be more important together)
        df['v1_v2_interaction'] = df['V1'] * df['V2']
        df['v3_v4_interaction'] = df['V3'] * df['V4']
        df['v10_v11_interaction'] = df['V10'] * df['V11']
        
        # Statistical features
        df['amount_mean_ratio'] = df['Amount'] / df['Amount'].mean()
        df['amount_std_ratio'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()
        
        # Risk indicators
        df['high_amount_flag'] = (df['Amount'] > df['Amount'].quantile(0.95)).astype(int)
        df['late_night_flag'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
        
        logger.info(f"Added {len(df.columns) - len(self.feature_columns) - 3} new features")
        return df
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numerical features"""
        logger.info("Scaling features...")
        
        # Features to scale (exclude target and time-based features)
        scale_columns = self.feature_columns + [
            'amount_log', 'amount_sqrt', 'v1_v2_interaction', 
            'v3_v4_interaction', 'v10_v11_interaction',
            'amount_mean_ratio', 'amount_std_ratio'
        ]
        
        if fit:
            df[scale_columns] = self.scaler.fit_transform(df[scale_columns])
        else:
            df[scale_columns] = self.scaler.transform(df[scale_columns])
        
        return df
    
    def handle_class_imbalance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle class imbalance using SMOTE or similar techniques"""
        logger.info("Handling class imbalance...")
        
        fraud_count = df[self.target_column].sum()
        total_count = len(df)
        fraud_rate = fraud_count / total_count
        
        logger.info(f"Fraud rate: {fraud_rate:.4f} ({fraud_count}/{total_count})")
        
        # For this implementation, we'll use class weights during training
        # But we can also implement SMOTE if needed
        if fraud_rate < 0.01:  # Very imbalanced
            logger.info("Using class weights to handle severe imbalance")
        
        return df
    
    def split_data(self, df: pd.DataFrame, train_ratio: float = 0.7, 
                   val_ratio: float = 0.15, test_ratio: float = 0.15,
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets"""
        logger.info("Splitting data...")
        
        # Ensure ratios sum to 1
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
        
        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df, 
            test_size=(val_ratio + test_ratio),
            random_state=random_state,
            stratify=df[self.target_column]
        )
        
        # Second split: validation vs test
        val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_ratio_adjusted),
            random_state=random_state,
            stratify=temp_df[self.target_column]
        )
        
        logger.info(f"Train set: {len(train_df)} samples ({train_df[self.target_column].mean():.4f} fraud)")
        logger.info(f"Validation set: {len(val_df)} samples ({val_df[self.target_column].mean():.4f} fraud)")
        logger.info(f"Test set: {len(test_df)} samples ({test_df[self.target_column].mean():.4f} fraud)")
        
        return train_df, val_df, test_df
    
    def save_data(self, train_df: pd.DataFrame, val_df: pd.DataFrame, 
                  test_df: pd.DataFrame, output_dir: str):
        """Save processed datasets"""
        logger.info(f"Saving processed data to {output_dir}")
        
        # Create output directories
        train_dir = os.path.join(output_dir, "train")
        val_dir = os.path.join(output_dir, "validation")
        test_dir = os.path.join(output_dir, "test")
        
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Save datasets
        train_df.to_csv(os.path.join(train_dir, "train.csv"), index=False)
        val_df.to_csv(os.path.join(val_dir, "validation.csv"), index=False)
        test_df.to_csv(os.path.join(test_dir, "test.csv"), index=False)
        
        # Save metadata
        metadata = {
            "feature_columns": list(train_df.columns),
            "target_column": self.target_column,
            "train_samples": len(train_df),
            "validation_samples": len(val_df),
            "test_samples": len(test_df),
            "fraud_rate_train": float(train_df[self.target_column].mean()),
            "fraud_rate_val": float(val_df[self.target_column].mean()),
            "fraud_rate_test": float(test_df[self.target_column].mean()),
            "feature_count": len(train_df.columns) - 1  # Exclude target
        }
        
        with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("Data saved successfully")
    
    def preprocess(self, input_path: str, output_path: str, 
                   train_ratio: float = 0.7, val_ratio: float = 0.15, 
                   test_ratio: float = 0.15, random_state: int = 42) -> Dict[str, Any]:
        """Complete preprocessing pipeline"""
        logger.info("Starting preprocessing pipeline...")
        
        # Load data
        df = self.load_data(input_path)
        
        # Clean data
        df = self.clean_data(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Handle class imbalance
        df = self.handle_class_imbalance(df)
        
        # Scale features
        df = self.scale_features(df, fit=True)
        
        # Split data
        train_df, val_df, test_df = self.split_data(
            df, train_ratio, val_ratio, test_ratio, random_state
        )
        
        # Save processed data
        self.save_data(train_df, val_df, test_df, output_path)
        
        # Return summary statistics
        summary = {
            "total_samples": len(df),
            "fraud_rate": float(df[self.target_column].mean()),
            "feature_count": len(df.columns) - 1,
            "train_samples": len(train_df),
            "validation_samples": len(val_df),
            "test_samples": len(test_df)
        }
        
        logger.info("Preprocessing completed successfully")
        return summary


def main():
    """Main function for SageMaker processing job"""
    parser = argparse.ArgumentParser(description="Preprocess fraud detection data")
    parser.add_argument("--input-data", type=str, required=True, help="Input data path")
    parser.add_argument("--train-split-ratio", type=float, default=0.7, help="Training split ratio")
    parser.add_argument("--validation-split-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test-split-ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Initialize preprocessor
    preprocessor = FraudDataPreprocessor()
    
    # Run preprocessing
    try:
        summary = preprocessor.preprocess(
            input_path=args.input_data,
            output_path="/opt/ml/processing",
            train_ratio=args.train_split_ratio,
            val_ratio=args.validation_split_ratio,
            test_ratio=args.test_split_ratio,
            random_state=args.random_state
        )
        
        print("Preprocessing completed successfully")
        print(f"Summary: {summary}")
        
    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()
