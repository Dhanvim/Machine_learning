#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 12 11:03:56 2025

@author: dhanvi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/data/HouseData.csv")
df["XY"] = df["Square Feet"] * df["Price"]
df["X^2"] = df["Square Feet"] * df["Square Feet"]


x = df["Square Feet"]
y = df["Price"]
avgX = np.average(df["Square Feet"])
avgY = np.average(df["Price"])
avgXY = np.average(df["XY"])
avgX2 = np.average(df["X^2"])

w_1 = ((avgX * avgY) - avgXY)/(avgX * avgX - avgX2)
w_0 = avgY - w_1 * avgX

J = 0

line = w_0 + w_1 * x

inputValue =  input("What is the square feet of your house: ")
output = w_0 + w_1 * int(inputValue)
print(output)