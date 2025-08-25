#!/bin/bash

# Download Credit Card Fraud Detection dataset from Kaggle
echo "Downloading Credit Card Fraud Detection dataset..."

# Create data directory if it doesn't exist
mkdir -p ../data/raw

# Download the dataset
kaggle datasets download mlg-ulb/creditcardfraud -p ../data/raw --unzip

echo "Dataset downloaded successfully to ../data/raw/"
echo "Files:"
ls -la ../data/raw/
