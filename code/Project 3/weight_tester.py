# -*- coding: utf-8 -*-

# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

def sigmoid(w, X):
    z = np.dot(X, w)  
    return 1 / (1 + np.exp(-z))


def ArrayMaker(df, yCol):
    y = df[yCol].to_numpy().reshape(-1, 1)  
    X = df.drop(columns=[yCol]).to_numpy()


    ones_column = np.ones((X.shape[0], 1))
    X = np.hstack((ones_column, X))  

    return X, y





dfW = pd.read_csv('/Users/dhanvi/work/Intro_ML/code/Project 3/weights.txt')
weights = dfW.iloc[:, 0].values.reshape(-1, 1)  


fin = input("Enter a training file: ")
df = pd.read_csv(fin)


y_col = input("Enter the column name for classes: ")
X, y = ArrayMaker(df, y_col)


y_prob = sigmoid(weights, X)  
y_pred = (y_prob > 0.5).astype(int)


TP = 0
FP = 0
TN = 0
FN = 0


for i in range(len(df)):
    actual = y[i, 0]
    predicted = y_pred[i, 0]
    
    if predicted == 1 and actual == 1:
        TP += 1
    elif predicted == 1 and actual == 0:
        FP += 1
    elif predicted == 0 and actual == 1:
        FN += 1
    else:
        TN += 1

accuracy = (TP + TN) / (TP + FP + TN + FN)
precision = TP / (TP + FP)
recall = TP / (TP + FN) 
f1 = 2 / ((1 / precision) + (1 / recall)) 

print("TP: ", TP, "FP: ", FP, "TN: ", TN, "FN: ", FN)
print("Accuracy: ", accuracy, "Precision: ", precision, "Recall: ", recall, "f1: ", f1)

