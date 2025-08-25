"""
SageMaker Inference Script for Fraud Detection
Handles real-time prediction requests for the SageMaker endpoint
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Dict, Any, List, Union
import traceback

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionInference:
    """Handles inference for fraud detection model"""
    
    def __init__(self):
        self.model = None
        self.feature_columns = None
        self.target_column = 'Class'
        self.model_dir = '/opt/ml/model'
        
    def model_fn(self, model_dir: str) -> xgb.Booster:
        """Load the trained model"""
        logger.info(f"Loading model from {model_dir}")
        
        try:
            # Load XGBoost model
            model_path = os.path.join(model_dir, 'model.json')
            self.model = xgb.Booster()
            self.model.load_model(model_path)
            
            # Load feature names
            feature_names_path = os.path.join(model_dir, 'feature_names.json')
            with open(feature_names_path, 'r') as f:
                self.feature_columns = json.load(f)
            
            logger.info(f"Model loaded successfully with {len(self.feature_columns)} features")
            return self.model
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def input_fn(self, request_body: str, request_content_type: str) -> Union[np.ndarray, pd.DataFrame]:
        """Parse input data from request"""
        logger.info(f"Processing input with content type: {request_content_type}")
        
        try:
            if request_content_type == 'application/json':
                # Parse JSON input
                input_data = json.loads(request_body)
                
                # Handle single transaction or batch
                if isinstance(input_data, dict):
                    # Single transaction
                    return self._process_single_transaction(input_data)
                elif isinstance(input_data, list):
                    # Batch of transactions
                    return self._process_batch_transactions(input_data)
                else:
                    raise ValueError("Input must be a dictionary or list of dictionaries")
                    
            elif request_content_type == 'text/csv':
                # Parse CSV input
                df = pd.read_csv(pd.StringIO(request_body))
                return self._process_dataframe(df)
                
            else:
                raise ValueError(f"Unsupported content type: {request_content_type}")
                
        except Exception as e:
            logger.error(f"Error processing input: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def _process_single_transaction(self, transaction: Dict[str, Any]) -> pd.DataFrame:
        """Process a single transaction"""
        # Convert to DataFrame
        df = pd.DataFrame([transaction])
        
        # Engineer features if needed
        df = self._engineer_features(df)
        
        # Ensure all required features are present
        df = self._ensure_features(df)
        
        return df
    
    def _process_batch_transactions(self, transactions: List[Dict[str, Any]]) -> pd.DataFrame:
        """Process a batch of transactions"""
        # Convert to DataFrame
        df = pd.DataFrame(transactions)
        
        # Engineer features if needed
        df = self._engineer_features(df)
        
        # Ensure all required features are present
        df = self._ensure_features(df)
        
        return df
    
    def _process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process DataFrame input"""
        # Engineer features if needed
        df = self._engineer_features(df)
        
        # Ensure all required features are present
        df = self._ensure_features(df)
        
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer features for prediction"""
        # Add time-based features if Time column exists
        if 'Time' in df.columns:
            df['hour_of_day'] = (df['Time'] // 3600) % 24
            df['day_of_week'] = (df['Time'] // (3600 * 24)) % 7
        
        # Add amount-based features if Amount column exists
        if 'Amount' in df.columns:
            df['amount_log'] = np.log1p(df['Amount'])
            df['amount_sqrt'] = np.sqrt(df['Amount'])
            df['amount_binned'] = pd.cut(df['Amount'], bins=10, labels=False, include_lowest=True)
            
            # Statistical features
            df['amount_mean_ratio'] = df['Amount'] / df['Amount'].mean()
            df['amount_std_ratio'] = (df['Amount'] - df['Amount'].mean()) / df['Amount'].std()
            
            # Risk indicators
            df['high_amount_flag'] = (df['Amount'] > df['Amount'].quantile(0.95)).astype(int)
            df['late_night_flag'] = ((df['hour_of_day'] >= 22) | (df['hour_of_day'] <= 6)).astype(int)
        
        # Add feature interactions if PCA features exist
        if all(f'V{i}' in df.columns for i in [1, 2, 3, 4, 10, 11]):
            df['v1_v2_interaction'] = df['V1'] * df['V2']
            df['v3_v4_interaction'] = df['V3'] * df['V4']
            df['v10_v11_interaction'] = df['V10'] * df['V11']
        
        return df
    
    def _ensure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure all required features are present"""
        # Check if all required features are present
        missing_features = set(self.feature_columns) - set(df.columns)
        
        if missing_features:
            logger.warning(f"Missing features: {missing_features}")
            # Fill missing features with zeros
            for feature in missing_features:
                df[feature] = 0.0
        
        # Select only the required features in the correct order
        df = df[self.feature_columns]
        
        return df
    
    def predict_fn(self, input_data: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Make predictions"""
        logger.info(f"Making predictions for {len(input_data)} samples")
        
        try:
            # Convert to DMatrix
            if isinstance(input_data, pd.DataFrame):
                dmatrix = xgb.DMatrix(input_data)
            else:
                dmatrix = xgb.DMatrix(input_data)
            
            # Make predictions
            predictions = self.model.predict(dmatrix)
            
            logger.info(f"Predictions completed: {len(predictions)} results")
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def output_fn(self, prediction: np.ndarray, accept: str) -> str:
        """Format prediction output"""
        logger.info(f"Formatting output for accept type: {accept}")
        
        try:
            if accept == 'application/json':
                # Return JSON format
                if len(prediction) == 1:
                    # Single prediction
                    result = {
                        'prediction': float(prediction[0]),
                        'fraud_probability': float(prediction[0]),
                        'is_fraud': bool(prediction[0] > 0.5),
                        'risk_level': self._get_risk_level(prediction[0])
                    }
                else:
                    # Batch predictions
                    result = {
                        'predictions': [
                            {
                                'prediction': float(pred),
                                'fraud_probability': float(pred),
                                'is_fraud': bool(pred > 0.5),
                                'risk_level': self._get_risk_level(pred)
                            }
                            for pred in prediction
                        ]
                    }
                
                return json.dumps(result)
                
            elif accept == 'text/csv':
                # Return CSV format
                if len(prediction) == 1:
                    return f"prediction,fraud_probability,is_fraud,risk_level\n{prediction[0]:.6f},{prediction[0]:.6f},{prediction[0] > 0.5},{self._get_risk_level(prediction[0])}"
                else:
                    csv_lines = ['prediction,fraud_probability,is_fraud,risk_level']
                    for pred in prediction:
                        csv_lines.append(f"{pred:.6f},{pred:.6f},{pred > 0.5},{self._get_risk_level(pred)}")
                    return '\n'.join(csv_lines)
                    
            else:
                raise ValueError(f"Unsupported accept type: {accept}")
                
        except Exception as e:
            logger.error(f"Error formatting output: {str(e)}")
            logger.error(traceback.format_exc())
            raise
    
    def _get_risk_level(self, probability: float) -> str:
        """Get risk level based on fraud probability"""
        if probability < 0.1:
            return 'LOW'
        elif probability < 0.3:
            return 'MEDIUM'
        elif probability < 0.7:
            return 'HIGH'
        else:
            return 'VERY_HIGH'


# Global inference object
inference = FraudDetectionInference()


def model_fn(model_dir: str) -> xgb.Booster:
    """SageMaker model loading function"""
    return inference.model_fn(model_dir)


def input_fn(request_body: str, request_content_type: str) -> Union[np.ndarray, pd.DataFrame]:
    """SageMaker input processing function"""
    return inference.input_fn(request_body, request_content_type)


def predict_fn(input_data: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
    """SageMaker prediction function"""
    return inference.predict_fn(input_data)


def output_fn(prediction: np.ndarray, accept: str) -> str:
    """SageMaker output formatting function"""
    return inference.output_fn(prediction, accept)


# Example usage for testing
if __name__ == "__main__":
    # Test the inference pipeline
    test_transaction = {
        "Time": 0,
        "V1": -1.3598071336738,
        "V2": -0.0727811733098497,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387777762292,
        "V7": 0.239598554061257,
        "V8": 0.0986979012610507,
        "V9": 0.363786969611213,
        "V10": 0.0907941719789316,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": -0.991389847235408,
        "V14": -0.311169353699879,
        "V15": 1.46817697209427,
        "V16": -0.470400525259478,
        "V17": 0.207971241929242,
        "V18": 0.0257905801985591,
        "V19": 0.403992960255733,
        "V20": 0.251412098239705,
        "V21": -0.018306777944153,
        "V22": 0.277837575020899,
        "V23": -0.110473910188767,
        "V24": 0.0669280749146731,
        "V25": 0.128539358273528,
        "V26": -0.189114843888824,
        "V27": 0.133558376740387,
        "V28": -0.0210530534538215,
        "Amount": 149.62,
        "Class": 0
    }
    
    # Simulate the inference pipeline
    try:
        # Load model (this would be done by SageMaker)
        print("Loading model...")
        # model = model_fn("/path/to/model")
        
        # Process input
        print("Processing input...")
        input_data = input_fn(json.dumps(test_transaction), "application/json")
        
        # Make prediction
        print("Making prediction...")
        # prediction = predict_fn(input_data)
        prediction = np.array([0.1])  # Mock prediction
        
        # Format output
        print("Formatting output...")
        output = output_fn(prediction, "application/json")
        
        print(f"Input: {test_transaction}")
        print(f"Output: {output}")
        
    except Exception as e:
        print(f"Error: {str(e)}")
        traceback.print_exc()
