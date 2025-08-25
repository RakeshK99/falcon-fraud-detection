"""
Health Check Router for Fraud Detection API
Provides health monitoring and status endpoints
"""

import logging
import os
import psutil
import boto3
from datetime import datetime
from typing import Dict, Any
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from ..schemas import HealthResponse

# Setup logging
logger = logging.getLogger(__name__)

# Create router
router = APIRouter()


class HealthService:
    """Service for health monitoring"""
    
    def __init__(self):
        self.start_time = datetime.now()
        self.aws_region = os.getenv('AWS_REGION', 'us-east-2')
        self.sagemaker_endpoint = os.getenv('SM_ENDPOINT_NAME', 'falcon-fraud-detection-endpoint')
    
    def get_system_health(self) -> Dict[str, Any]:
        """Get system health metrics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            
            # Disk usage
            disk = psutil.disk_usage('/')
            
            # Network stats
            network = psutil.net_io_counters()
            
            return {
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_available_gb': memory.available / (1024**3),
                'disk_percent': disk.percent,
                'disk_free_gb': disk.free / (1024**3),
                'network_bytes_sent': network.bytes_sent,
                'network_bytes_recv': network.bytes_recv
            }
        except Exception as e:
            logger.error(f"Error getting system health: {str(e)}")
            return {'error': str(e)}
    
    async def get_aws_health(self) -> Dict[str, Any]:
        """Get AWS service health"""
        try:
            # Check SageMaker endpoint status
            sagemaker_client = boto3.client('sagemaker', region_name=self.aws_region)
            
            try:
                endpoint_response = sagemaker_client.describe_endpoint(
                    EndpointName=self.sagemaker_endpoint
                )
                endpoint_status = endpoint_response['EndpointStatus']
            except Exception as e:
                endpoint_status = f"ERROR: {str(e)}"
            
            # Check S3 access (if buckets are configured)
            s3_status = "UNKNOWN"
            try:
                s3_client = boto3.client('s3', region_name=self.aws_region)
                s3_client.list_buckets()
                s3_status = "HEALTHY"
            except Exception as e:
                s3_status = f"ERROR: {str(e)}"
            
            return {
                'sagemaker_endpoint': {
                    'name': self.sagemaker_endpoint,
                    'status': endpoint_status,
                    'region': self.aws_region
                },
                's3_access': s3_status,
                'region': self.aws_region
            }
            
        except Exception as e:
            logger.error(f"Error getting AWS health: {str(e)}")
            return {'error': str(e)}
    
    def get_application_health(self) -> Dict[str, Any]:
        """Get application-specific health metrics"""
        try:
            uptime = (datetime.now() - self.start_time).total_seconds()
            
            # Get environment variables
            env_vars = {
                'AWS_REGION': os.getenv('AWS_REGION'),
                'SM_ENDPOINT_NAME': os.getenv('SM_ENDPOINT_NAME'),
                'S3_BUCKET_RAW': os.getenv('S3_BUCKET_RAW'),
                'S3_BUCKET_PROC': os.getenv('S3_BUCKET_PROC')
            }
            
            return {
                'uptime_seconds': uptime,
                'uptime_formatted': self._format_uptime(uptime),
                'version': '1.0.0',
                'environment': env_vars,
                'start_time': self.start_time.isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error getting application health: {str(e)}")
            return {'error': str(e)}
    
    def _format_uptime(self, seconds: float) -> str:
        """Format uptime in human-readable format"""
        days = int(seconds // 86400)
        hours = int((seconds % 86400) // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if days > 0:
            return f"{days}d {hours}h {minutes}m {secs}s"
        elif hours > 0:
            return f"{hours}h {minutes}m {secs}s"
        elif minutes > 0:
            return f"{minutes}m {secs}s"
        else:
            return f"{secs}s"
    
    def get_overall_health(self) -> Dict[str, Any]:
        """Get overall health status"""
        try:
            system_health = self.get_system_health()
            app_health = self.get_application_health()
            
            # Determine overall status
            overall_status = "healthy"
            
            # Check system metrics
            if system_health.get('cpu_percent', 0) > 90:
                overall_status = "degraded"
            if system_health.get('memory_percent', 0) > 90:
                overall_status = "degraded"
            if system_health.get('disk_percent', 0) > 90:
                overall_status = "degraded"
            
            # Check for errors
            if 'error' in system_health or 'error' in app_health:
                overall_status = "unhealthy"
            
            return {
                'status': overall_status,
                'timestamp': datetime.now().isoformat(),
                'system': system_health,
                'application': app_health
            }
            
        except Exception as e:
            logger.error(f"Error getting overall health: {str(e)}")
            return {
                'status': 'unhealthy',
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }


# Global health service instance
health_service = HealthService()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Basic health check endpoint
    
    Returns simple health status for load balancers and monitoring systems
    """
    try:
        overall_health = health_service.get_overall_health()
        
        return HealthResponse(
            status=overall_health['status'],
            timestamp=overall_health['timestamp'],
            version="1.0.0",
            uptime=health_service.get_application_health().get('uptime_seconds')
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now().isoformat(),
            version="1.0.0",
            uptime=None
        )


@router.get("/health/detailed")
async def detailed_health_check():
    """
    Detailed health check endpoint
    
    Returns comprehensive health information including system metrics, AWS service status, and application details
    """
    try:
        overall_health = health_service.get_overall_health()
        aws_health = await health_service.get_aws_health()
        
        return {
            **overall_health,
            'aws_services': aws_health
        }
        
    except Exception as e:
        logger.error(f"Detailed health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@router.get("/health/system")
async def system_health():
    """
    System health metrics endpoint
    
    Returns system-level metrics including CPU, memory, disk, and network usage
    """
    try:
        system_health = health_service.get_system_health()
        
        return {
            'system_metrics': system_health,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"System health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"System health check failed: {str(e)}")


@router.get("/health/aws")
async def aws_health():
    """
    AWS services health endpoint
    
    Returns health status of AWS services including SageMaker endpoint and S3 access
    """
    try:
        aws_health = await health_service.get_aws_health()
        
        return {
            'aws_services': aws_health,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"AWS health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AWS health check failed: {str(e)}")


@router.get("/health/ready")
async def readiness_check():
    """
    Readiness check endpoint
    
    Used by Kubernetes and other orchestration systems to determine if the service is ready to receive traffic
    """
    try:
        overall_health = health_service.get_overall_health()
        
        if overall_health['status'] in ['healthy', 'degraded']:
            return {"status": "ready", "timestamp": datetime.now().isoformat()}
        else:
            raise HTTPException(status_code=503, detail="Service not ready")
            
    except Exception as e:
        logger.error(f"Readiness check failed: {str(e)}")
        raise HTTPException(status_code=503, detail="Service not ready")


@router.get("/health/live")
async def liveness_check():
    """
    Liveness check endpoint
    
    Used by Kubernetes and other orchestration systems to determine if the service is alive
    """
    try:
        # Simple check to ensure the service is responding
        return {"status": "alive", "timestamp": datetime.now().isoformat()}
        
    except Exception as e:
        logger.error(f"Liveness check failed: {str(e)}")
        raise HTTPException(status_code=503, detail="Service not alive")
