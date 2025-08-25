"""
SageMaker Pipeline for Fraud Detection Model Training
Orchestrates preprocessing, training, evaluation, and model registration
"""

import os
import json
import boto3
import sagemaker
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import ProcessingStep, TrainingStep, CreateModelStep
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterString, ParameterFloat
from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.xgboost import XGBoost
from sagemaker.model import Model
from sagemaker.inputs import TrainingInput
from sagemaker.workflow.step_collections import RegisterModel
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudDetectionPipeline:
    """SageMaker Pipeline for fraud detection model training"""
    
    def __init__(self, region: str = "us-east-2"):
        self.region = region
        self.sagemaker_session = sagemaker.Session()
        self.role = os.getenv('SM_EXECUTION_ROLE')
        
        if not self.role:
            raise ValueError("SM_EXECUTION_ROLE environment variable not set")
        
        # Pipeline parameters
        self.pipeline_name = "falcon-fraud-detection-pipeline"
        self.model_package_group_name = "falcon-fraud-detection-models"
        
        # S3 buckets
        self.raw_bucket = os.getenv('S3_BUCKET_RAW')
        self.processed_bucket = os.getenv('S3_BUCKET_PROC')
        
        if not self.raw_bucket or not self.processed_bucket:
            raise ValueError("S3 bucket environment variables not set")
        
        # Initialize AWS clients
        self.sm_client = boto3.client('sagemaker', region_name=region)
        self.s3_client = boto3.client('s3', region_name=region)
    
    def create_preprocessing_step(self) -> ProcessingStep:
        """Create data preprocessing step"""
        sklearn_processor = SKLearnProcessor(
            framework_version="1.0-1",
            role=self.role,
            instance_type="ml.m5.large",
            instance_count=1,
            base_job_name="falcon-preprocess"
        )
        
        preprocessing_step = ProcessingStep(
            name="PreprocessData",
            processor=sklearn_processor,
            inputs=[
                sagemaker.processing.ProcessingInput(
                    source=f"s3://{self.raw_bucket}/creditcard.csv",
                    destination="/opt/ml/processing/input"
                )
            ],
            outputs=[
                sagemaker.processing.ProcessingOutput(
                    output_name="train_data",
                    source="/opt/ml/processing/train",
                    destination=f"s3://{self.processed_bucket}/train/"
                ),
                sagemaker.processing.ProcessingOutput(
                    output_name="validation_data",
                    source="/opt/ml/processing/validation",
                    destination=f"s3://{self.processed_bucket}/validation/"
                ),
                sagemaker.processing.ProcessingOutput(
                    output_name="test_data",
                    source="/opt/ml/processing/test",
                    destination=f"s3://{self.processed_bucket}/test/"
                )
            ],
            code="preprocess.py",
            job_arguments=[
                "--input-data", "/opt/ml/processing/input",
                "--train-split-ratio", "0.7",
                "--validation-split-ratio", "0.15",
                "--test-split-ratio", "0.15",
                "--random-state", "42"
            ]
        )
        
        return preprocessing_step
    
    def create_training_step(self, preprocessing_step: ProcessingStep) -> TrainingStep:
        """Create model training step"""
        xgb_estimator = XGBoost(
            entry_point="train.py",
            source_dir=".",
            role=self.role,
            instance_type="ml.m5.xlarge",
            instance_count=1,
            framework_version="1.5-1",
            py_version="py3",
            hyperparameters={
                "max_depth": 6,
                "eta": 0.1,
                "objective": "binary:logistic",
                "eval_metric": "auc",
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": 100,  # Handle class imbalance
                "num_round": 100
            }
        )
        
        training_step = TrainingStep(
            name="TrainModel",
            estimator=xgb_estimator,
            inputs={
                "train": TrainingInput(
                    s3_data=preprocessing_step.properties.ProcessingOutputConfig.Outputs[
                        "train_data"
                    ].S3Output.S3Uri,
                    content_type="text/csv"
                ),
                "validation": TrainingInput(
                    s3_data=preprocessing_step.properties.ProcessingOutputConfig.Outputs[
                        "validation_data"
                    ].S3Output.S3Uri,
                    content_type="text/csv"
                )
            }
        )
        
        return training_step
    
    def create_evaluation_step(self, preprocessing_step: ProcessingStep, 
                             training_step: TrainingStep) -> ProcessingStep:
        """Create model evaluation step"""
        sklearn_processor = SKLearnProcessor(
            framework_version="1.0-1",
            role=self.role,
            instance_type="ml.m5.large",
            instance_count=1,
            base_job_name="falcon-evaluate"
        )
        
        evaluation_step = ProcessingStep(
            name="EvaluateModel",
            processor=sklearn_processor,
            inputs=[
                sagemaker.processing.ProcessingInput(
                    source=preprocessing_step.properties.ProcessingOutputConfig.Outputs[
                        "test_data"
                    ].S3Output.S3Uri,
                    destination="/opt/ml/processing/test"
                ),
                sagemaker.processing.ProcessingInput(
                    source=training_step.properties.ModelArtifacts.S3ModelArtifacts,
                    destination="/opt/ml/processing/model"
                )
            ],
            outputs=[
                sagemaker.processing.ProcessingOutput(
                    output_name="evaluation",
                    source="/opt/ml/processing/evaluation",
                    destination=f"s3://{self.processed_bucket}/evaluation/"
                )
            ],
            code="evaluate.py",
            job_arguments=[
                "--model-path", "/opt/ml/processing/model",
                "--test-data", "/opt/ml/processing/test",
                "--output-path", "/opt/ml/processing/evaluation"
            ]
        )
        
        return evaluation_step
    
    def create_condition_step(self, evaluation_step: ProcessingStep, 
                            training_step: TrainingStep) -> ConditionStep:
        """Create conditional step for model registration"""
        cond_lte = ConditionGreaterThanOrEqualTo(
            left=JsonGet(
                step_name=evaluation_step.name,
                property_file=evaluation_step.properties.ProcessingOutputConfig.Outputs[
                    "evaluation"
                ].S3Output.S3Uri,
                json_path="metrics.accuracy.value"
            ),
            right=0.85  # Minimum accuracy threshold
        )
        
        # Create model registration step
        model_package_group_name = self.model_package_group_name
        
        register_step = RegisterModel(
            name="RegisterModel",
            estimator=xgb_estimator,
            model_data=training_step.properties.ModelArtifacts.S3ModelArtifacts,
            content_types=["text/csv"],
            response_types=["text/csv"],
            inference_instances=["ml.t2.medium", "ml.m5.large"],
            transform_instances=["ml.m5.large"],
            model_package_group_name=model_package_group_name,
            approval_status="PendingManualApproval",
            model_metrics=ModelMetrics(
                model_statistics=MetricsSource(
                    s3_uri=f"{evaluation_step.properties.ProcessingOutputConfig.Outputs['evaluation'].S3Output.S3Uri}/metrics.json",
                    content_type="application/json"
                )
            )
        )
        
        condition_step = ConditionStep(
            name="CheckModelQuality",
            conditions=[cond_lte],
            if_steps=[register_step],
            else_steps=[]
        )
        
        return condition_step
    
    def create_pipeline(self) -> Pipeline:
        """Create the complete SageMaker pipeline"""
        # Create pipeline steps
        preprocessing_step = self.create_preprocessing_step()
        training_step = self.create_training_step(preprocessing_step)
        evaluation_step = self.create_evaluation_step(preprocessing_step, training_step)
        condition_step = self.create_condition_step(evaluation_step, training_step)
        
        # Create pipeline
        pipeline = Pipeline(
            name=self.pipeline_name,
            parameters=[
                ParameterString(name="InputDataUrl", default_value=f"s3://{self.raw_bucket}/creditcard.csv"),
                ParameterFloat(name="AccuracyThreshold", default_value=0.85)
            ],
            steps=[preprocessing_step, training_step, evaluation_step, condition_step],
            sagemaker_session=self.sagemaker_session
        )
        
        return pipeline
    
    def deploy_pipeline(self):
        """Deploy the pipeline to SageMaker"""
        try:
            pipeline = self.create_pipeline()
            
            # Create pipeline in SageMaker
            pipeline.upsert(role_arn=self.role)
            logger.info(f"Pipeline '{self.pipeline_name}' created successfully")
            
            # Start pipeline execution
            execution = pipeline.start()
            logger.info(f"Pipeline execution started: {execution.arn}")
            
            return execution
            
        except Exception as e:
            logger.error(f"Error deploying pipeline: {str(e)}")
            raise
    
    def create_endpoint(self, model_name: str, endpoint_name: str):
        """Create SageMaker endpoint for real-time inference"""
        try:
            # Create model
            model = Model(
                image_uri=sagemaker.image_uris.retrieve("xgboost", self.region, "1.5-1"),
                model_data=f"s3://{self.processed_bucket}/models/{model_name}/model.tar.gz",
                role=self.role,
                entry_point="inference.py",
                source_dir="."
            )
            
            # Deploy endpoint
            predictor = model.deploy(
                initial_instance_count=1,
                instance_type="ml.m5.large",
                endpoint_name=endpoint_name,
                data_capture_config=sagemaker.model_monitor.DataCaptureConfig(
                    enable_capture=True,
                    sampling_percentage=100,
                    destination_s3_uri=f"s3://{self.processed_bucket}/capture/"
                )
            )
            
            logger.info(f"Endpoint '{endpoint_name}' created successfully")
            return predictor
            
        except Exception as e:
            logger.error(f"Error creating endpoint: {str(e)}")
            raise


def main():
    """Main function to run the pipeline"""
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    # Create and deploy pipeline
    pipeline_manager = FraudDetectionPipeline()
    
    try:
        # Deploy pipeline
        execution = pipeline_manager.deploy_pipeline()
        print(f"Pipeline execution started: {execution.arn}")
        
        # Wait for completion (optional)
        execution.wait()
        print("Pipeline execution completed")
        
    except Exception as e:
        print(f"Pipeline deployment failed: {str(e)}")


if __name__ == "__main__":
    main()
