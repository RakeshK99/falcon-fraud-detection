"""
Prediction Router for Fraud Detection API
Handles prediction endpoints and business logic
"""

import logging
import time
from datetime import datetime
from typing import Dict, Any, List
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks
from fastapi.responses import JSONResponse

from ..schemas import (
    TransactionRequest, TransactionResponse, 
    BatchRequest, BatchResponse, ErrorResponse
)

# Setup logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter()


class PredictionService:
    """Service for handling prediction logic"""
    
    def __init__(self):
        self.request_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.start_time = datetime.now()
    
    async def predict_single(self, transaction: TransactionRequest) -> TransactionResponse:
        """Predict fraud for a single transaction"""
        start_time = time.time()
        
        try:
            # Increment request counter
            self.request_count += 1
            
            # Convert to dict for processing
            transaction_dict = transaction.dict()
            
            # Add timestamp if not present
            if 'timestamp' not in transaction_dict:
                transaction_dict['timestamp'] = datetime.now().isoformat()
            
            # TODO: Call SageMaker endpoint here
            # For now, simulate prediction
            prediction_result = await self._simulate_prediction(transaction_dict)
            
            # Increment success counter
            self.success_count += 1
            
            # Log prediction
            logger.info(f"Prediction successful for transaction {transaction_dict.get('transaction_id', 'unknown')}")
            
            return TransactionResponse(**prediction_result)
            
        except Exception as e:
            # Increment failure counter
            self.failure_count += 1
            
            logger.error(f"Prediction failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    async def predict_batch(self, batch_request: BatchRequest) -> BatchResponse:
        """Predict fraud for multiple transactions"""
        start_time = time.time()
        
        try:
            # Increment request counter
            self.request_count += 1
            
            # Convert transactions to dicts
            transactions = [t.dict() for t in batch_request.transactions]
            
            # Add timestamps if not present
            timestamp = datetime.now().isoformat()
            for transaction in transactions:
                if 'timestamp' not in transaction:
                    transaction['timestamp'] = timestamp
            
            # TODO: Call SageMaker endpoint for batch prediction
            # For now, simulate batch predictions
            predictions = []
            for transaction in transactions:
                prediction_result = await self._simulate_prediction(transaction)
                predictions.append(TransactionResponse(**prediction_result))
            
            # Increment success counter
            self.success_count += 1
            
            # Log batch prediction
            logger.info(f"Batch prediction successful for {len(predictions)} transactions")
            
            return BatchResponse(
                predictions=predictions,
                batch_id=batch_request.batch_id,
                timestamp=timestamp
            )
            
        except Exception as e:
            # Increment failure counter
            self.failure_count += 1
            
            logger.error(f"Batch prediction failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")
    
    async def _simulate_prediction(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate prediction for development/testing"""
        import random
        
        # Simulate processing time
        await asyncio.sleep(0.1)
        
        # Generate mock prediction based on transaction characteristics
        amount = transaction.get('Amount', 0)
        time_val = transaction.get('Time', 0)
        
        # Simple heuristic for demo purposes
        base_prob = 0.01  # Base fraud probability
        
        # Higher amounts increase fraud probability
        if amount > 1000:
            base_prob += 0.05
        elif amount > 500:
            base_prob += 0.02
        
        # Late night transactions (assuming time is in seconds)
        hour = (time_val // 3600) % 24
        if hour >= 22 or hour <= 6:
            base_prob += 0.03
        
        # Add some randomness
        fraud_prob = min(base_prob + random.uniform(-0.02, 0.02), 0.95)
        
        # Determine risk level
        if fraud_prob < 0.1:
            risk_level = "LOW"
        elif fraud_prob < 0.3:
            risk_level = "MEDIUM"
        elif fraud_prob < 0.7:
            risk_level = "HIGH"
        else:
            risk_level = "VERY_HIGH"
        
        return {
            'prediction': fraud_prob,
            'fraud_probability': fraud_prob,
            'is_fraud': fraud_prob > 0.5,
            'risk_level': risk_level,
            'timestamp': datetime.now().isoformat(),
            'transaction_id': transaction.get('transaction_id')
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get service metrics"""
        uptime = (datetime.now() - self.start_time).total_seconds()
        
        return {
            'total_requests': self.request_count,
            'successful_predictions': self.success_count,
            'failed_predictions': self.failure_count,
            'success_rate': self.success_count / max(self.request_count, 1),
            'uptime_seconds': uptime,
            'requests_per_second': self.request_count / max(uptime, 1)
        }


# Global service instance
prediction_service = PredictionService()


@router.post("/predict", response_model=TransactionResponse)
async def predict_fraud(
    transaction: TransactionRequest,
    background_tasks: BackgroundTasks
):
    """
    Predict fraud for a single transaction
    
    - **transaction**: Transaction data with all required features
    - Returns fraud prediction with probability and risk level
    """
    try:
        result = await prediction_service.predict_single(transaction)
        
        # Add background task for logging/metrics
        background_tasks.add_task(log_prediction, transaction, result)
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in predict endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/predict/batch", response_model=BatchResponse)
async def predict_fraud_batch(
    batch_request: BatchRequest,
    background_tasks: BackgroundTasks
):
    """
    Predict fraud for multiple transactions
    
    - **batch_request**: Batch of transactions to predict
    - Returns predictions for all transactions in the batch
    """
    try:
        result = await prediction_service.predict_batch(batch_request)
        
        # Add background task for logging/metrics
        background_tasks.add_task(log_batch_prediction, batch_request, result)
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in batch predict endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/metrics")
async def get_prediction_metrics():
    """
    Get prediction service metrics
    
    Returns current metrics including request counts, success rates, and performance statistics
    """
    try:
        metrics = prediction_service.get_metrics()
        
        return {
            "service": "fraud_detection",
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting metrics: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve metrics")


async def log_prediction(transaction: TransactionRequest, result: TransactionResponse):
    """Background task to log prediction results"""
    try:
        logger.info(f"Prediction logged: {transaction.transaction_id} -> {result.risk_level}")
        # TODO: Send to CloudWatch or other logging service
    except Exception as e:
        logger.error(f"Error logging prediction: {str(e)}")


async def log_batch_prediction(batch_request: BatchRequest, result: BatchResponse):
    """Background task to log batch prediction results"""
    try:
        fraud_count = sum(1 for pred in result.predictions if pred.is_fraud)
        logger.info(f"Batch prediction logged: {len(result.predictions)} transactions, {fraud_count} frauds detected")
        # TODO: Send to CloudWatch or other logging service
    except Exception as e:
        logger.error(f"Error logging batch prediction: {str(e)}")


# Import asyncio for the sleep function
import asyncio
