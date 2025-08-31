#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 18 08:54:47 2025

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

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/data/MoreHouseData.csv")
m  = len(df)
print(df.head(m))

def weights(feature1, feature2, data):
    x = data[feature1]
    y = df[feature2]
    avgX = np.average(data[feature1])
    avgY = np.average(data[feature2])
    avgXY = np.average(data["XY"])
    avgX2 = np.average(data["X^2"])

    w_1 = ((avgX * avgY) - avgXY)/(avgX * avgX - avgX2)
    w_0 = avgY - w_1 * avgX
    return w_0, w_1

def matrix_maker(features, feature2, m, data):
    X = data[features].to_numpy() 
    ones_column = np.ones((m, 1))  
    X = np.hstack((ones_column, X)) 

    Y = data[[feature2]].to_numpy()  
    return X, Y

def weight_and_J(X, y):
    A = np.linalg.pinv(np.dot(X.T, X))
    B = np.dot(X.T ,y)
    w = np.dot(A, B)
    
    C = np.dot(X, w) - y
    J = (1/m)*np.dot(C.T, C)
    return w, J



X, Y = matrix_maker(['Beds', 'Baths', 'Sqft'], 'Price', m, df)
print(X)

w, J = weight_and_J(X, Y)
print(w)
print(J)
