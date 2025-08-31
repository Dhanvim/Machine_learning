#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar  3 09:50:27 2025

@author: dhanvi
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Functions

def get_mean_std(data, label_column):
    """
    Compute the mean and standard deviation for numerical features
    while ignoring the class label column.
    """
    numeric_data = data.drop(columns=[label_column])  # Remove class label column
    mean_series = numeric_data.mean()  # Compute mean for each feature
    std_series = numeric_data.std(ddof=0)    # Compute standard deviation for each feature
    
    return mean_series, std_series

def standardize(data, label_column, mean_series, std_series):
    """
    Standardize the dataset using provided mean and standard deviation.
    """
    numeric_data = data.drop(columns=[label_column])  # Ignore class label
    standardized_data = (numeric_data - mean_series) / std_series  # Standardize
    
    # Add back the class label column
    standardized_data[label_column] = data[label_column]
    
    return standardized_data

# Main

data = {
    "feature1": [1, 2, 3, 4],
    "feature2": [5, 6, 10, 8],
    "feature3": [9, 10, 11, 12],
    "the_class": ["animal", "mineral", "mineral", "animal"]
}

df = pd.DataFrame(data)

print("Original Data")
print(df.head())
print()

# Find mean and std of the training data (ignoring the class label column)
mean_array, std_array = get_mean_std(df, "the_class")

# Normalize the training data
s_df = standardize(df, "the_class", mean_array, std_array)

print()
print("Standardized Data")
print(s_df.head())
