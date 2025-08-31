# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


#Functions
def distance(A, b, m, n):
    C = np.sqrt(np.sum((A-b)**2, axis = 1)).reshape(-1, 1)
    return C

def makeA(df, dropcol):
    tf = df.drop(dropcol, axis=1)
    A = tf.to_numpy()
    return A

def count_neighbors(k, df):
    versi_count = 0
    virg_count = 0
    for i in range(int(k)):
        if df.loc[i].at["species"] == "versicolor":
            versi_count += 1
        elif df.loc[i].at["species"] == "virginica":
            virg_count += 1
        if versi_count > virg_count:
            return "Versicolor"
        else: 
            return "Virginica"
    
    
    
    
    
#Main
#input_trainer = input("Enter training data here: ")
df = pd.read_csv('/Users/dhanvi/work/Intro_ML/data/r_iris_data70.csv')
#input_tester = input("Enter testing data here: ")
odf = pd.read_csv('/Users/dhanvi/work/Intro_ML/data/r_iris_data30.csv')
k = input("Input K value here: ")

m = len(df)
n = len(list(df)) - 1  
#print("m = ", m, "n = ", n)
print(odf)

TP = 0
TN = 0
FP = 0
FN = 0
for i in range(len(odf)):
    sl = odf.loc[i].at["sepal_length"]
    sw = odf.loc[i].at["sepal_width"]
    
    b = np.array([[sl,sw]])
    #print("The test value is: ", b)
    
    
    droppable = 'species'
    A = makeA(df, droppable)
    #print(A)
    dist_array = distance(A, b, m, n)
    #print(dist_array)
    
    tdf = df.copy(deep = True)
    tdf.insert(0, "dist", dist_array)
    #print(tdf)
    
    tdf_sorted  = tdf.sort_values("dist")
    
    tdf_sorted.reset_index(inplace=True, drop=True)
    #print(tdf_sorted)
    
    ans = count_neighbors(k, tdf_sorted)
    print("This is a", ans)
    
    if (ans == "Versicolor") & (odf.loc[i].at["species"] == "versicolor"):
        TP += 1
    elif (ans == "Versicolor") & (odf.loc[i].at["species"] != "versicolor"):
        FN += 1
    elif (ans == "Virginica") & (odf.loc[i].at["species"] == "versicolor"):
        FP += 1
    else:
        TN += 1
        
print("True Positive is: ", TP)
print("False Positive is: ", FP)
print("False Negative is: ", FN)
print("True Negative is: ", TN)
        
Accuracy = (TP + TN)/30
Precision = TP/(TP + FP)
Recall = TP/(TP + FN)
F1 = 2/((1/Precision) + (1/Recall))

print("Accuracy = ", Accuracy)
print("Precision = ",Precision)
print("Recall = ",Recall)
print("F1 = ",F1)
