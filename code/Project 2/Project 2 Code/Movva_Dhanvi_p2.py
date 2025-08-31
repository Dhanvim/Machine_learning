# -*- coding: utf-8 -*-

# -*- coding: utf-8 -*-

"""
Created on Mon Mar  3 09:50:27 2025

@author: Dhanvi Movva

Project Name: Project 2: Cancer Diagnosis using k-Nearest Neighbor
"""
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
    for i in range(int(k)):  
        if df.loc[i, "Diagnosis"] == "B":
            benign += 1
        elif df.loc[i, "Diagnosis"] == "M":
            malignant += 1
    if benign > malignant:
        return "B"
    else:
        return "M"

    
    
# Main



input_trainer = input("Enter training data here: ")
df = pd.read_csv(input_trainer)
input_tester = input("Enter testing data here: ")
odf = pd.read_csv(input_tester)
k = 7

m = len(df)
n = len(list(df)) - 1  


TP = 0
TN = 0
FP = 0
FN = 0




mean_array, std_array = get_mean_std(df, "Diagnosis")
df = standardize(df, "Diagnosis", mean_array, std_array)
df2 = standardize(odf, "Diagnosis", mean_array, std_array)  

for i in range(len(df2)):
    droppable = 'Diagnosis'


    b = df2.loc[[i]].drop(columns=[droppable])  
    b = b.to_numpy().reshape(1, -1) 

    A = makeA(df, droppable) 
 
    dist_array = distance(A, b, m, n)

    tdf = df.copy(deep=True)
    tdf.insert(0, "dist", dist_array)

    tdf_sorted = tdf.sort_values("dist")
    tdf_sorted.reset_index(inplace=True, drop=True)

    ans = count_neighbors(k, tdf_sorted)

    actual = df2.loc[i, "Diagnosis"]
    if ans == "M" and actual == "M":
        TP += 1
    elif ans == "M" and actual != "M":
        FN += 1
    elif ans == "B" and actual == "M":
        FP += 1
    else:
        TN += 1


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


