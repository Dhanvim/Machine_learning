# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np



def matrix_maker(feature1, feature2, m, data):
    data_array = data[[feature1]].to_numpy()
    array_of_1s = np.ones([1,m]) 
    X = np.insert(data_array, 0, array_of_1s, axis = 1)
    Y = data[[feature2]].to_numpy()
    return X, Y

def weight_and_J(X, y):
    A = np.linalg.pinv(np.dot(X.T, X))
    B = np.dot(X.T ,y)
    w = np.dot(A, B)
    
    C = np.dot(X, w) - y
    J = (1/m)*np.dot(C.T, C)
    return w, J

"""
fname = input("Enter of csv file of data: ")
df = pd.read_csv(fname)
m = len(df)
print("The headers are: ")
print(list(df))
"""
linearTrain = 0
quadraticTrain = 0
cubicTrain = 0
linearTest = 0
quadraticTest = 0
cubicTest = 0
"""
for i in range(5):
    trainingCSV = "/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/train" + str(i+1) + ".csv"
    df = pd.read_csv(trainingCSV)
    m = len(df)
    X1, Y = matrix_maker('Year', 'Avg_Tmp', m, df)
    X2, Y = matrix_maker('YearSQ', 'Avg_Tmp', m, df)
    X3, Y = matrix_maker('YearCU', 'Avg_Tmp', m, df)
    
    w, J1 = weight_and_J(X1, Y)
    w, J2 = weight_and_J(X2, Y)
    w, J3 = weight_and_J(X3, Y)
    print("Linear J: ", J1)
    print("Quadratic J: ", J2)
    print("Cubic J: ", J3)
    print("Weights are: ", w)
    linearTrain += J1
    quadraticTrain += J2
    cubicTrain += J3
    
for i in range(5):
    trainingCSV = "/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/validation" + str(i+1) + ".csv"
    df = pd.read_csv(trainingCSV)
    m = len(df)
    X1, Y = matrix_maker('Year', 'Avg_Tmp', m, df)
    X2, Y = matrix_maker('YearSQ', 'Avg_Tmp', m, df)
    X3, Y = matrix_maker('YearCU', 'Avg_Tmp', m, df)
    
    w, J1 = weight_and_J(X1, Y)
    w, J2 = weight_and_J(X2, Y)
    w, J3 = weight_and_J(X3, Y)
    print("Linear J: ", J1)
    print("Quadratic J: ", J2)
    print("Cubic J: ", J3)
    print("Weights are: ", w)
    linearTest += J1
    quadraticTest += J2
    cubicTest += J3
    
    
print("The linear training mean is: ", linearTrain/5)
print("The quadratic training mean is: ", quadraticTrain/5)
print("The cubic training mean is: ", cubicTrain/5)
print("The linear testing mean is: ", linearTest/5)
print("The quadratic testing mean is: ", quadraticTest/5)
print("The cubic testing mean is: ", cubicTest/5)
"""  
df = pd.read_csv('/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/ExpandedAvgTmp-1900-2023.csv')
m = len(df)
X3, Y = matrix_maker('YearCU', 'Avg_Tmp', m, df)
w_cubic, J3 = weight_and_J(X3, Y)
print("Final weights are ", w_cubic)