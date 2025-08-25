"""
Synthetic Data Generator for Real-Time Transaction Streams
Simulates credit card transactions with realistic patterns and fraud scenarios
"""

import pandas as pd
import numpy as np
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import random


class TransactionStreamGenerator:
    """Generates synthetic transaction data for real-time fraud detection testing"""
    
    def __init__(self, base_time: Optional[datetime] = None):
        self.base_time = base_time or datetime.now()
        self.transaction_id = 0
        
        # Load schema for validation
        with open('../schema/transactions.json', 'r') as f:
            self.schema = json.load(f)
        
        # Fraud patterns (time-based, amount-based, feature-based)
        self.fraud_patterns = {
            'late_night': {'hour_range': [22, 6], 'fraud_prob': 0.15},
            'high_amount': {'amount_threshold': 1000, 'fraud_prob': 0.12},
            'rapid_transactions': {'time_window': 300, 'fraud_prob': 0.20},
            'unusual_features': {'feature_threshold': 3.0, 'fraud_prob': 0.18}
        }
        
        # Merchant categories for realistic transactions
        self.merchant_categories = [
            'retail', 'restaurant', 'gas_station', 'online_shopping',
            'entertainment', 'travel', 'utilities', 'healthcare'
        ]
        
        # Geographic locations (simplified)
        self.locations = [
            'US_NY', 'US_CA', 'US_TX', 'US_FL', 'US_IL',
            'US_PA', 'US_OH', 'US_GA', 'US_NC', 'US_MI'
        ]
    
    def generate_pca_features(self, is_fraud: bool = False) -> List[float]:
        """Generate realistic PCA features based on fraud status"""
        features = []
        
        for i in range(28):
            if is_fraud:
                # Fraud transactions have more extreme values
                if i in [1, 2, 3, 10, 11, 12, 14, 16, 17, 18]:
                    # Features known to be important for fraud detection
                    features.append(np.random.normal(0, 2.5))
                else:
                    features.append(np.random.normal(0, 1.5))
            else:
                # Normal transactions
                features.append(np.random.normal(0, 1.0))
        
        return features
    
    def generate_amount(self, is_fraud: bool = False) -> float:
        """Generate transaction amount with realistic distribution"""
        if is_fraud:
            # Fraud transactions tend to be larger
            return np.random.exponential(500) + np.random.uniform(50, 200)
        else:
            # Normal transactions follow log-normal distribution
            return np.random.lognormal(4.5, 1.2)
    
    def determine_fraud_probability(self, amount: float, hour: int, 
                                  features: List[float]) -> float:
        """Calculate fraud probability based on transaction characteristics"""
        base_prob = 0.001  # Base fraud rate
        
        # Time-based risk
        if hour >= 22 or hour <= 6:
            base_prob *= 2.5
        
        # Amount-based risk
        if amount > 1000:
            base_prob *= 2.0
        elif amount > 500:
            base_prob *= 1.5
        
        # Feature-based risk (check for unusual PCA values)
        unusual_features = sum(1 for f in features if abs(f) > 3.0)
        if unusual_features > 2:
            base_prob *= 2.0
        
        return min(base_prob, 0.3)  # Cap at 30%
    
    def generate_transaction(self, timestamp: Optional[datetime] = None) -> Dict:
        """Generate a single transaction record"""
        if timestamp is None:
            timestamp = self.base_time + timedelta(seconds=self.transaction_id * 30)
        
        # Generate base features
        amount = self.generate_amount()
        features = self.generate_pca_features()
        hour = timestamp.hour
        
        # Determine fraud probability and status
        fraud_prob = self.determine_fraud_probability(amount, hour, features)
        is_fraud = np.random.random() < fraud_prob
        
        # If fraud, adjust features to be more suspicious
        if is_fraud:
            features = self.generate_pca_features(is_fraud=True)
            amount = self.generate_amount(is_fraud=True)
        
        # Calculate time since first transaction
        time_since_first = (timestamp - self.base_time).total_seconds()
        
        transaction = {
            'transaction_id': self.transaction_id,
            'timestamp': timestamp.isoformat(),
            'Time': time_since_first,
            'Amount': round(amount, 2),
            'Class': 1 if is_fraud else 0,
            'merchant_category': random.choice(self.merchant_categories),
            'location': random.choice(self.locations),
            'fraud_probability': round(fraud_prob, 4)
        }
        
        # Add PCA features
        for i, feature in enumerate(features, 1):
            transaction[f'V{i}'] = round(feature, 6)
        
        self.transaction_id += 1
        return transaction
    
    def generate_batch(self, num_transactions: int = 100, 
                      time_window_minutes: int = 60) -> pd.DataFrame:
        """Generate a batch of transactions"""
        transactions = []
        
        for i in range(num_transactions):
            # Distribute transactions over the time window
            time_offset = (i / num_transactions) * time_window_minutes * 60
            timestamp = self.base_time + timedelta(seconds=time_offset)
            
            transaction = self.generate_transaction(timestamp)
            transactions.append(transaction)
        
        df = pd.DataFrame(transactions)
        
        # Add derived features
        df['hour_of_day'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
        df['amount_log'] = np.log1p(df['Amount'])
        df['amount_binned'] = pd.cut(df['Amount'], bins=5, labels=False)
        
        return df
    
    def stream_transactions(self, interval_seconds: int = 30, 
                          duration_minutes: int = 60):
        """Generator for streaming transactions in real-time"""
        end_time = self.base_time + timedelta(minutes=duration_minutes)
        current_time = self.base_time
        
        while current_time < end_time:
            transaction = self.generate_transaction(current_time)
            yield transaction
            
            # Wait for next interval
            time.sleep(interval_seconds)
            current_time += timedelta(seconds=interval_seconds)
    
    def save_to_s3_format(self, df: pd.DataFrame, 
                         output_path: str = '../data/synthetic/'):
        """Save generated data in S3-compatible format"""
        import os
        os.makedirs(output_path, exist_ok=True)
        
        # Save as Parquet for efficient storage
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'transactions_{timestamp}.parquet'
        filepath = os.path.join(output_path, filename)
        
        df.to_parquet(filepath, index=False)
        print(f"Saved {len(df)} transactions to {filepath}")
        
        # Also save as CSV for compatibility
        csv_filename = f'transactions_{timestamp}.csv'
        csv_filepath = os.path.join(output_path, csv_filename)
        df.to_csv(csv_filepath, index=False)
        
        return filepath


def main():
    """Example usage of the transaction generator"""
    generator = TransactionStreamGenerator()
    
    # Generate a batch of transactions
    print("Generating batch of transactions...")
    df = generator.generate_batch(num_transactions=1000, time_window_minutes=120)
    
    print(f"Generated {len(df)} transactions")
    print(f"Fraud rate: {df['Class'].mean():.3%}")
    print(f"Average amount: ${df['Amount'].mean():.2f}")
    
    # Save to files
    generator.save_to_s3_format(df)
    
    # Example of streaming
    print("\nStarting transaction stream...")
    for i, transaction in enumerate(generator.stream_transactions(interval_seconds=5, duration_minutes=2)):
        print(f"Transaction {i+1}: Amount=${transaction['Amount']:.2f}, "
              f"Fraud={transaction['Class']}, Prob={transaction['fraud_probability']:.3f}")
        if i >= 5:  # Just show first 5 for demo
            break


if __name__ == "__main__":
    main()
