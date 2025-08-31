# -*- coding: utf-8 -*-
"""
General Logistic Regression

"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Logistic Regression Hypothesis Function
def hwX(w, X):
    return 1 / (1 + np.exp(-np.dot(X, w)))

# Cost Function
def J(w, X, y, m):
    H = hwX(w, X)
    return (-1/m) * np.sum(y * np.log(H) + (1 - y) * np.log(1 - H))

# Gradient Descent
def GD(w, X, y, m, n, alpha):
    H = hwX(w, X)
    gradient = (1/m) * np.dot(X.T, (H - y))
    return w - alpha * gradient

#Function to create X and y matrices
def ArrayMaker(df, yCol):
    y = df[yCol].to_numpy().reshape(-1, 1)
    X = df.drop(columns=[yCol]).to_numpy()
    ones_column = np.ones((X.shape[0], 1))
    X = np.hstack((ones_column, X))  
    return X, y
#MAIN
#Create the training data
#fin = input("Enter a training file: ")
df = pd.read_csv('/Users/dhanvi/work/Intro_ML/code/Project 3/coded_wdbc80.csv')
print(df.columns)
#yCol = input("Enter the column name for classes: ")
yCol = 'Diagnosis'
m =  len(df.index)
n = len(df.columns)
print("n=", n, "m=", m)
print()
X,y = ArrayMaker(df, yCol)




iterations = 5000
w = np.zeros((n,1)) #initial weights
alpha = 0.0000024338

print("Initial Error (J)=", J(w,X,y,m))

for k in range(iterations):
    error = J(w,X,y,m)
    if k >=iterations -100:
        plt.scatter(k,error)
    w = GD(w,X,y,m,n,alpha)

    
print("The weights:")
print(w)
print("Final J=", error)


#Save the weights in a file
fout = open("/Users/dhanvi/work/Intro_ML/code/LogisticRegression/weights.txt", "w")
for i in range(n):
    fout.write(str(*w[i]) + "\n")
fout.close()