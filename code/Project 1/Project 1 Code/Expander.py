#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 20 09:08:20 2025

@author: dhanvi
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/AvgTmp-1900-2023.csv")
print("The headers are: ")
print(list(df))


Bed_Sq = (df["Year"].to_numpy())**2
sqdf = df.copy(deep=True)
sqdf.insert(1, "YearSQ", Bed_Sq)
print(sqdf)
sqdf.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/QuadAvgTmp-1900-2023.csv", index=False)



cudf = sqdf.copy(deep=True)
Bed_Cu = (df["Year"].to_numpy())**3
cudf.insert(2, "YearCU", Bed_Cu)

print(cudf)
cudf.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/ExpandedAvgTmp-1900-2023.csv", index=False)