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
    for i in range(k):
        if df.loc[i].at["species"] == "versicolor":
            versi_count += 1
        elif df.loc[i].at["species"] == "virginica":
            virg_count += 1
        if versi_count > virg_count:
            return "Versicolor"
        else: 
            return "Virginica"
    
    
    
    
    
#Main
#input df
df = pd.read_csv("/Users/dhanvi/work/Intro_ML/data/r_iris_data70.csv")
print("The headers are: ")
print(list(df))
k = 1
m = len(df)
n = len(list(df)) - 1  
print("m = ", m, "n = ", n)

#Ask user for sepal length and sepal width
#sl = input("Enter sepal length here: ")
#sl = input("Enter sepal width here: ")
sl = 6.1
sw = 3.1

b = np.array([[6.1,3.1]])
print("The test value is: ", b)

#Ask the user which column to drop
#droppable = input("Which column would you like to drop?: ")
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
print(tdf_sorted)

ans = count_neighbors(k, tdf_sorted)
print("This is a", ans)