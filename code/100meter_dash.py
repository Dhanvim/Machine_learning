#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 10:07:10 2025

@author: dhanvi
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 14 09:47:57 2025

@author: dhanvi
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/data/Olympic 100 Meters_2004.csv")
m  = len(df)
print(df.head(m))

def weights(feature1, feature2, data):
    df["XY"] = data[feature1] * data[feature2]
    df["X^2"] = data[feature1] * data[feature1]
    x = data[feature1]
    y = df[feature2]
    avgX = np.average(data[feature1])
    avgY = np.average(data[feature2])
    avgXY = np.average(data["XY"])
    avgX2 = np.average(data["X^2"])

    w_1 = ((avgX * avgY) - avgXY)/(avgX * avgX - avgX2)
    w_0 = avgY - w_1 * avgX
    return w_0, w_1

def matrix_maker(feature1, feature2, m, data):
    data_array = data[[feature1]].to_numpy()
    array_of_1s = np.ones([1,m]) #Create an array of all 1s
# Add 1s to make X
    X = np.insert(data_array, 0, array_of_1s, axis = 1)
#Create Y matrix
    Y = data[[feature2]].to_numpy() #Make m by 1 array
    return X, Y


X, y = matrix_maker('Year', 'Men', m, df)
#print(X)
#print(y)
def weight_and_J(X, y):
    A = np.linalg.pinv(np.dot(X.T, X))
    B = np.dot(X.T ,y)
    w = np.dot(A, B)
    
    C = np.dot(X, w) - y
    J = (1/m)*np.dot(C.T, C)
    return w, J


w, J = weight_and_J(X, y)
print(J)

plt.scatter(df["Year"], df["Men"])
w_0, w_1 = weights("Year","Men",df)
line = w_0 + w_1 * X

inputValue =  input("Input year here: ")
output = w_0 + w_1 * int(inputValue)
print(output)