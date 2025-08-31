#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 21 09:35:08 2025

@author: dhanvi
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/AvgTmp-1900-2023.csv")
print("The headers are: ")
print(list(df))

f1 = df.sample(frac=0.2)
df2 = df.drop(f1.index)
f2 = df2.sample(frac=0.25)
df3 = df2.drop(f2.index)
f3 = df3.sample(frac=(1/3))
df4 = df3.drop(f3.index)
f4 = df4.sample(frac=0.5)
f5 = df4.drop(f4.index)

train1 = pd.concat([f2,f3,f4,f5])
train2 = pd.concat([f1,f3,f4,f5])
train3 = pd.concat([f1,f2,f4,f5])
train4 = pd.concat([f1,f2,f3,f5])
train5 = pd.concat([f1,f2,f3,f4])

train1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/train1.csv", index = False)
f1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/validation1.csv", index = False)
train2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/train2.csv", index = False)
f2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/validation2.csv", index = False)
train3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/train3.csv", index = False)
f3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/validation3.csv", index = False)
train4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/train4.csv", index = False)
f4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/validation4.csv", index = False)
train5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/train5.csv", index = False)
f5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/validation5.csv", index = False)


df = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/QuadAvgTmp-1900-2023.csv")
print("The headers are: ")
print(list(df))

f1 = df.sample(frac=0.2)
df2 = df.drop(f1.index)
f2 = df2.sample(frac=0.25)
df3 = df2.drop(f2.index)
f3 = df3.sample(frac=(1/3))
df4 = df3.drop(f3.index)
f4 = df4.sample(frac=0.5)
f5 = df4.drop(f4.index)

train1 = pd.concat([f2,f3,f4,f5])
train2 = pd.concat([f1,f3,f4,f5])
train3 = pd.concat([f1,f2,f4,f5])
train4 = pd.concat([f1,f2,f3,f5])
train5 = pd.concat([f1,f2,f3,f4])

train1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qtrain1.csv", index = False)
f1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qvalidation1.csv", index = False)
train2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qtrain2.csv", index = False)
f2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qvalidation2.csv", index = False)
train3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qtrain3.csv", index = False)
f3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qvalidation3.csv", index = False)
train4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qtrain4.csv", index = False)
f4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qvalidation4.csv", index = False)
train5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qtrain5.csv", index = False)
f5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Qvalidation5.csv", index = False)

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/ExpandedAvgTmp-1900-2023.csv")
print("The headers are: ")
print(list(df))

f1 = df.sample(frac=0.2)
df2 = df.drop(f1.index)
f2 = df2.sample(frac=0.25)
df3 = df2.drop(f2.index)
f3 = df3.sample(frac=(1/3))
df4 = df3.drop(f3.index)
f4 = df4.sample(frac=0.5)
f5 = df4.drop(f4.index)

train1 = pd.concat([f2,f3,f4,f5])
train2 = pd.concat([f1,f3,f4,f5])
train3 = pd.concat([f1,f2,f4,f5])
train4 = pd.concat([f1,f2,f3,f5])
train5 = pd.concat([f1,f2,f3,f4])

train1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Etrain1.csv", index = False)
f1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Evalidation1.csv", index = False)
train2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Etrain2.csv", index = False)
f2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Evalidation2.csv", index = False)
train3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Etrain3.csv", index = False)
f3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Evalidation3.csv", index = False)
train4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Etrain4.csv", index = False)
f4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Evalidation4.csv", index = False)
train5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Etrain5.csv", index = False)
f5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 1/Project 1 Data/Evalidation5.csv", index = False)