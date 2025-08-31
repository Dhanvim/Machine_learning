#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 20 08:47:46 2025

@author: dhanvi
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def w(X,y):
    A = np.linalg.pinv(np.dot(X.T,X))
    B = np.dot(X.T,y)
    w = np.dot(A,B)
    return w

def J(X,y,w,m):
    A = np.dot(X,w) - y 
    J = (1/m)*np.dot(A.T, A)
    return J

def ArrayMaker(m,y_header, df):
    y = df[[y_header]].to_numpy()
    temp_df = df.drop(y_header, axis=1)
    data_array = temp_df.to_numpy()
    array_of_1s = np.ones([1,m])
    X = np.insert(data_array, 0, array_of_1s, axis=1)
    return X,y

#MAIN
fname = input("Enter of csv file of data: ")
df = pd.read_csv(fname)
m = len(df)
print("The headers are: ")
print(list(df))
y_header = input("Enter the y column header: ")
X,y = ArrayMaker(m, y_header, df)
weights = w(X,y)
print()
print("The weights are: ")
print(weights)
print()
error_term = J(X,y, weights, m)
print("Error term is :", error_term[0][0])

print(X)
