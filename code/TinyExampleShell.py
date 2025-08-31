"""Example Linear Regression with one variable"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

#Hypothesis function
def h(w0, w1, single_x):
    return w0 + w1 * single_x

#Error (J) function
def J(w0, w1, m, X, Y):
    J = 0
    for i in range(m - 1):
        J += (h(w0, w1, X[i + 1]) - Y[i + 1])**2
    return J/2/m
    
#Function to update  w0 and w1
def update_ws(w0, w1, alpha, m, X, Y):
    temp0 = 0 
    temp1 = 0
    for i in range(m - 1):
        temp0 += (h(w0, w1, X[i + 1]) - Y[i + 1])
        temp1 += (h(w0, w1, X[i + 1]) - Y[i + 1]) * X[i+1]
    
    w0 = w0 - temp0 * alpha / m
    w1 = w1 - temp1 * alpha / m
    return w0, w1   

#Use Tiny Example Data from the notes

#inputcsv = input("Enter filepath here: ")
df = pd.read_csv('/Users/dhanvi/work/Intro_ML/data/HouseData.csv')
print(df.head())
m =  len(df.index)
X = df["Square Feet"].to_numpy()
Y = df["Price"].to_numpy()

#Choose some intial values
alpha = 0.00000001
w0 = 0
w1 = 125
loops = 50

print ("Initially w0 =", w0, "w1 = ", w1, "J =", J(w0,w1, m, X, Y))
print()
for k in range(loops):
    w0, w1 = update_ws(w0, w1, alpha, m, X, Y)
    the_error = J(w0, w1, m, X, Y)
    if (k > 0):  #Determine what to plot
        plt.scatter(k, the_error)
        plt.xlabel("Number of iterations")
        plt.ylabel("Error (J)")

print("After", loops, "iterations w0 = ", w0, "w1 =", w1, "J=", the_error)

