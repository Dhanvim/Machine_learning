#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb  5 10:37:41 2025

@author: dhanvi
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


name = input("Enter the absolute file path your data: ")

df = pd.read_csv(name)
print(df.head())

def plotSelect(x, y):
    x = int(x)
    y = int(y)

    if x == 0:
        X = "sepal_length"
        print(X)
    elif x == 1:
        X = "sepal_width"
    elif x == 2:
        X = "petal_length"
    elif x == 3:
        X = "petal_width"
    else:
        print("Enter a valid x-axis number")
        
    if y == 0:
        Y = "sepal_length"
    elif y == 1:
        Y = "sepal_width"
        print(Y)
    elif y == 2:
        Y = "petal_length"
    elif y == 3:
        Y = "petal_width"
    else:
        print("Enter a valid y-axis number")
        
    plt.rcParams["figure.figsize"] = [8,8]
    plt.title(Y + " vs " + X)
    plt.scatter(df[X][:50],df[Y][:50], marker="v", c="red", label="setosa")
    plt.scatter(df[X][50:100],df[Y][50:100], marker="x", c="green", label="versicolor")
    plt.scatter(df[X][100:150],df[Y][100:150], marker = "o", c="orange",label= "virginica")
    plt.legend(loc = "best")
    plt.grid(True)
    plt.xlabel(X)
    plt.ylabel(Y)

while True:
    x_value = input("Enter feature code for the horizontal axis here: ")
    y_value = input("Enter feature code for the vertical axis here: ")
    plotSelect(x_value, y_value)
    plt.show()
    cont = input("Would you like to continue?(y/n): ")
    if cont == "y":
        pass
    elif cont == "n":
        break
    