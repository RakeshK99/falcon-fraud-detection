"""
FastAPI Service for Fraud Detection
Provides real-time fraud detection API endpoints
"""

import os
import logging
import boto3
import json
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Import routers
from .routers import predict, health
from .schemas import TransactionRequest, TransactionResponse, BatchRequest, BatchResponse

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Falcon Fraud Detection API",
    description="Real-time fraud detection service for credit card transactions",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predict.router, prefix="/api/v1", tags=["predictions"])
app.include_router(health.router, prefix="/api/v1", tags=["health"])

# Global variables
SAGEMAKER_ENDPOINT = os.getenv('SM_ENDPOINT_NAME', 'falcon-fraud-detection-endpoint')
AWS_REGION = os.getenv('AWS_REGION', 'us-east-2')

# Initialize SageMaker runtime client
sagemaker_runtime = boto3.client('sagemaker-runtime', region_name=AWS_REGION)


class FraudDetectionService:
    """Service class for fraud detection operations"""
    
    def __init__(self):
        self.endpoint_name = SAGEMAKER_ENDPOINT
        self.client = sagemaker_runtime
        
    async def predict_single(self, transaction: Dict[str, Any]) -> Dict[str, Any]:
        """Make single transaction prediction"""
        try:
            # Prepare request payload
            payload = json.dumps(transaction)
            
            # Call SageMaker endpoint
            response = self.client.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType='application/json',
                Body=payload
            )
            
            # Parse response
            result = json.loads(response['Body'].read().decode())
            
            # Add metadata
            result['timestamp'] = datetime.now().isoformat()
            result['transaction_id'] = transaction.get('transaction_id', 'unknown')
            
            return result
            
        except Exception as e:
            logger.error(f"Error making prediction: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")
    
    async def predict_batch(self, transactions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Make batch predictions"""
        try:
            # Prepare batch payload
            payload = json.dumps(transactions)
            
            # Call SageMaker endpoint
            response = self.client.invoke_endpoint(
                EndpointName=self.endpoint_name,
                ContentType='application/json',
                Body=payload
            )
            
            # Parse response
            result = json.loads(response['Body'].read().decode())
            
            # Add metadata to each prediction
            timestamp = datetime.now().isoformat()
            for i, pred in enumerate(result['predictions']):
                pred['timestamp'] = timestamp
                pred['transaction_id'] = transactions[i].get('transaction_id', f'batch_{i}')
            
            return result['predictions']
            
        except Exception as e:
            logger.error(f"Error making batch prediction: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")
    
    async def get_endpoint_status(self) -> Dict[str, Any]:
        """Get SageMaker endpoint status"""
        try:
            sagemaker_client = boto3.client('sagemaker', region_name=AWS_REGION)
            response = sagemaker_client.describe_endpoint(EndpointName=self.endpoint_name)
            
            return {
                'endpoint_name': self.endpoint_name,
                'status': response['EndpointStatus'],
                'creation_time': response['CreationTime'].isoformat(),
                'last_modified_time': response['LastModifiedTime'].isoformat(),
                'endpoint_config_name': response['EndpointConfigName']
            }
            
        except Exception as e:
            logger.error(f"Error getting endpoint status: {str(e)}")
            return {
                'endpoint_name': self.endpoint_name,
                'status': 'UNKNOWN',
                'error': str(e)
            }


# Global service instance
fraud_service = FraudDetectionService()


@app.on_event("startup")
async def startup_event():
    """Application startup event"""
    logger.info("Starting Falcon Fraud Detection API...")
    logger.info(f"SageMaker Endpoint: {SAGEMAKER_ENDPOINT}")
    logger.info(f"AWS Region: {AWS_REGION}")


@app.on_event("shutdown")
async def shutdown_event():
    """Application shutdown event"""
    logger.info("Shutting down Falcon Fraud Detection API...")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Falcon Fraud Detection API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "docs": "/docs",
        "health": "/api/v1/health"
    }


@app.get("/api/v1/status")
async def get_status():
    """Get API and endpoint status"""
    try:
        endpoint_status = await fraud_service.get_endpoint_status()
        
        return {
            "api_status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "endpoint": endpoint_status,
            "version": "1.0.0"
        }
        
    except Exception as e:
        logger.error(f"Error getting status: {str(e)}")
        return {
            "api_status": "unhealthy",
            "timestamp": datetime.now().isoformat(),
            "error": str(e),
            "version": "1.0.0"
        }


@app.post("/api/v1/predict", response_model=TransactionResponse)
async def predict_fraud(transaction: TransactionRequest):
    """Predict fraud for a single transaction"""
    try:
        # Convert Pydantic model to dict
        transaction_dict = transaction.dict()
        
        # Add timestamp if not present
        if 'timestamp' not in transaction_dict:
            transaction_dict['timestamp'] = datetime.now().isoformat()
        
        # Make prediction
        result = await fraud_service.predict_single(transaction_dict)
        
        return TransactionResponse(**result)
        
    except Exception as e:
        logger.error(f"Error in predict endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/predict/batch", response_model=BatchResponse)
async def predict_fraud_batch(batch_request: BatchRequest):
    """Predict fraud for multiple transactions"""
    try:
        # Convert Pydantic models to dicts
        transactions = [t.dict() for t in batch_request.transactions]
        
        # Add timestamps if not present
        timestamp = datetime.now().isoformat()
        for transaction in transactions:
            if 'timestamp' not in transaction:
                transaction['timestamp'] = timestamp
        
        # Make batch prediction
        results = await fraud_service.predict_batch(transactions)
        
        return BatchResponse(
            predictions=[TransactionResponse(**result) for result in results],
            batch_id=batch_request.batch_id,
            timestamp=timestamp
        )
        
    except Exception as e:
        logger.error(f"Error in batch predict endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/metrics")
async def get_metrics():
    """Get API metrics and statistics"""
    # This would typically connect to CloudWatch or a metrics database
    return {
        "total_requests": 0,  # Would be tracked in production
        "successful_predictions": 0,
        "failed_predictions": 0,
        "average_response_time": 0.0,
        "fraud_detection_rate": 0.0,
        "timestamp": datetime.now().isoformat()
    }


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """HTTP exception handler"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "timestamp": datetime.now().isoformat()
        }
    )


if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
