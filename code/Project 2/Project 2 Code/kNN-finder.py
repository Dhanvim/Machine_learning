# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Functions

def get_mean_std(data, label_column):

    numeric_data = data.drop(columns=[label_column])  
    mean_series = numeric_data.mean()  
    std_series = numeric_data.std(ddof=0)  
    
    return mean_series, std_series

def standardize(data, label_column, mean_series, std_series):

    numeric_data = data.drop(columns=[label_column])  
    standardized_data = (numeric_data - mean_series) / std_series 
    
    
    standardized_data[label_column] = data[label_column]
    
    return standardized_data


def distance(A, b, m, n):
    C = np.sqrt(np.sum((A-b)**2, axis = 1)).reshape(-1, 1)
    return C

def makeA(df, dropcol):
    tf = df.drop(dropcol, axis=1)
    A = tf.to_numpy()
    return A

def count_neighbors(k, df):
    benign = 0
    malignant = 0
    for i in range(int(k)):  # Iterate over the top k rows
        if df.loc[i, "Diagnosis"] == "B":
            benign += 1
        elif df.loc[i, "Diagnosis"] == "M":
            malignant += 1
    if benign > malignant:
        return "B"
    else:
        return "M"

    
    
# Main



#input_trainer = input("Enter training data here: ")
df = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/train5.csv")
#input_tester = input("Enter testing data here: ")
odf = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/validation5.csv")
k = int(input("Input K value here: "))

m = len(df)
n = len(list(df)) - 1  
#print("m = ", m, "n = ", n)
#print(odf)

TP = 0
TN = 0
FP = 0
FN = 0


#print("Original Data")
#print(df.head())
print()



mean_array, std_array = get_mean_std(df, "Diagnosis")
df = standardize(df, "Diagnosis", mean_array, std_array)
df2 = standardize(odf, "Diagnosis", mean_array, std_array)  



# Convert k to an integer
k = int(k)

for i in range(len(df2)):
    droppable = 'Diagnosis'

    # Ensure b remains a DataFrame, not a Series
    b = df2.loc[[i]].drop(columns=[droppable])  # Keep as DataFrame
    b = b.to_numpy().reshape(1, -1)  # Convert to a 2D NumPy array

    A = makeA(df, droppable)  # Convert training data into NumPy array
    
    # Compute distances
    dist_array = distance(A, b, m, n)

    # Add distances to a new column in df
    tdf = df.copy(deep=True)
    tdf.insert(0, "dist", dist_array)

    # Sort by distance and reset index
    tdf_sorted = tdf.sort_values("dist")
    tdf_sorted.reset_index(inplace=True, drop=True)

    # Determine classification
    ans = count_neighbors(k, tdf_sorted)
    #print("This is a", ans)

    # Confusion matrix updates
    actual = df2.loc[i, "Diagnosis"]
    if ans == "B" and actual == "B":
        TP += 1
    elif ans == "B" and actual != "B":
        FN += 1
    elif ans == "M" and actual == "B":
        FP += 1
    else:
        TN += 1

# Compute performance metrics
"""
print("True Positive:", TP)
print("False Positive:", FP)
print("False Negative:", FN)
print("True Negative:", TN)

Accuracy = (TP + TN) / len(df2)
Precision = TP / (TP + FP) if (TP + FP) > 0 else 0
Recall = TP / (TP + FN) if (TP + FN) > 0 else 0
F1 = 2 / ((1 / Precision) + (1 / Recall)) if (Precision + Recall) > 0 else 0

print("Accuracy =", Accuracy)
print("Precision =", Precision)
print("Recall =", Recall)
print("F1 =", F1)
"""
print("Errors: ", FP + FN)

