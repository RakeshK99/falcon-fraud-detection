"""
Pydantic Schemas for Fraud Detection API
Defines request and response models with validation
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class RiskLevel(str, Enum):
    """Risk level enumeration"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"


class TransactionRequest(BaseModel):
    """Request model for single transaction prediction"""
    
    # Required fields
    Time: float = Field(..., description="Number of seconds elapsed since first transaction")
    Amount: float = Field(..., gt=0, description="Transaction amount")
    
    # PCA features (V1-V28)
    V1: float = Field(..., description="PCA transformed feature 1")
    V2: float = Field(..., description="PCA transformed feature 2")
    V3: float = Field(..., description="PCA transformed feature 3")
    V4: float = Field(..., description="PCA transformed feature 4")
    V5: float = Field(..., description="PCA transformed feature 5")
    V6: float = Field(..., description="PCA transformed feature 6")
    V7: float = Field(..., description="PCA transformed feature 7")
    V8: float = Field(..., description="PCA transformed feature 8")
    V9: float = Field(..., description="PCA transformed feature 9")
    V10: float = Field(..., description="PCA transformed feature 10")
    V11: float = Field(..., description="PCA transformed feature 11")
    V12: float = Field(..., description="PCA transformed feature 12")
    V13: float = Field(..., description="PCA transformed feature 13")
    V14: float = Field(..., description="PCA transformed feature 14")
    V15: float = Field(..., description="PCA transformed feature 15")
    V16: float = Field(..., description="PCA transformed feature 16")
    V17: float = Field(..., description="PCA transformed feature 17")
    V18: float = Field(..., description="PCA transformed feature 18")
    V19: float = Field(..., description="PCA transformed feature 19")
    V20: float = Field(..., description="PCA transformed feature 20")
    V21: float = Field(..., description="PCA transformed feature 21")
    V22: float = Field(..., description="PCA transformed feature 22")
    V23: float = Field(..., description="PCA transformed feature 23")
    V24: float = Field(..., description="PCA transformed feature 24")
    V25: float = Field(..., description="PCA transformed feature 25")
    V26: float = Field(..., description="PCA transformed feature 26")
    V27: float = Field(..., description="PCA transformed feature 27")
    V28: float = Field(..., description="PCA transformed feature 28")
    
    # Optional fields
    transaction_id: Optional[str] = Field(None, description="Unique transaction identifier")
    timestamp: Optional[str] = Field(None, description="Transaction timestamp")
    merchant_category: Optional[str] = Field(None, description="Merchant category")
    location: Optional[str] = Field(None, description="Transaction location")
    
    # Optional target (for evaluation purposes)
    Class: Optional[int] = Field(None, ge=0, le=1, description="Actual fraud label (0=normal, 1=fraud)")
    
    @validator('Amount')
    def validate_amount(cls, v):
        """Validate transaction amount"""
        if v <= 0:
            raise ValueError('Amount must be positive')
        if v > 100000:  # Reasonable upper limit
            raise ValueError('Amount seems unreasonably high')
        return v
    
    @validator('Time')
    def validate_time(cls, v):
        """Validate time field"""
        if v < 0:
            raise ValueError('Time cannot be negative')
        return v
    
    @validator('V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
               'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
               'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28')
    def validate_pca_features(cls, v):
        """Validate PCA features"""
        if abs(v) > 100:  # Reasonable range for PCA features
            raise ValueError('PCA feature value seems out of range')
        return v
    
    class Config:
        schema_extra = {
            "example": {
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
                "transaction_id": "txn_12345",
                "merchant_category": "retail",
                "location": "US_NY"
            }
        }


class TransactionResponse(BaseModel):
    """Response model for transaction prediction"""
    
    prediction: float = Field(..., ge=0, le=1, description="Raw prediction score")
    fraud_probability: float = Field(..., ge=0, le=1, description="Probability of fraud")
    is_fraud: bool = Field(..., description="Binary fraud prediction")
    risk_level: RiskLevel = Field(..., description="Risk level classification")
    timestamp: str = Field(..., description="Prediction timestamp")
    transaction_id: Optional[str] = Field(None, description="Transaction identifier")
    
    class Config:
        schema_extra = {
            "example": {
                "prediction": 0.123,
                "fraud_probability": 0.123,
                "is_fraud": False,
                "risk_level": "LOW",
                "timestamp": "2024-01-01T12:00:00Z",
                "transaction_id": "txn_12345"
            }
        }


class BatchRequest(BaseModel):
    """Request model for batch prediction"""
    
    transactions: List[TransactionRequest] = Field(..., description="List of transactions to predict")
    batch_id: Optional[str] = Field(None, description="Batch identifier")
    
    @validator('transactions')
    def validate_batch_size(cls, v):
        """Validate batch size"""
        if len(v) == 0:
            raise ValueError('Batch cannot be empty')
        if len(v) > 1000:  # Reasonable batch size limit
            raise ValueError('Batch size cannot exceed 1000 transactions')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "transactions": [
                    {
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
                        "transaction_id": "txn_12345"
                    }
                ],
                "batch_id": "batch_001"
            }
        }


class BatchResponse(BaseModel):
    """Response model for batch prediction"""
    
    predictions: List[TransactionResponse] = Field(..., description="List of predictions")
    batch_id: Optional[str] = Field(None, description="Batch identifier")
    timestamp: str = Field(..., description="Batch processing timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "predictions": [
                    {
                        "prediction": 0.123,
                        "fraud_probability": 0.123,
                        "is_fraud": False,
                        "risk_level": "LOW",
                        "timestamp": "2024-01-01T12:00:00Z",
                        "transaction_id": "txn_12345"
                    }
                ],
                "batch_id": "batch_001",
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }


class HealthResponse(BaseModel):
    """Health check response model"""
    
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Health check timestamp")
    version: str = Field(..., description="API version")
    uptime: Optional[float] = Field(None, description="Service uptime in seconds")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-01T12:00:00Z",
                "version": "1.0.0",
                "uptime": 3600.5
            }
        }


class MetricsResponse(BaseModel):
    """Metrics response model"""
    
    total_requests: int = Field(..., description="Total number of requests")
    successful_predictions: int = Field(..., description="Number of successful predictions")
    failed_predictions: int = Field(..., description="Number of failed predictions")
    average_response_time: float = Field(..., description="Average response time in seconds")
    fraud_detection_rate: float = Field(..., ge=0, le=1, description="Rate of fraud detection")
    timestamp: str = Field(..., description="Metrics timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "total_requests": 1000,
                "successful_predictions": 995,
                "failed_predictions": 5,
                "average_response_time": 0.15,
                "fraud_detection_rate": 0.02,
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }


class ErrorResponse(BaseModel):
    """Error response model"""
    
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request identifier for tracking")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "Invalid input data",
                "detail": "Amount field must be positive",
                "timestamp": "2024-01-01T12:00:00Z",
                "request_id": "req_12345"
            }
        }
