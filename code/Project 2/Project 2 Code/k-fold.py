import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/wdbc80.csv")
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

train1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/train1.csv", index = False)
f1.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/validation1.csv", index = False)
train2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/train2.csv", index = False)
f2.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/validation2.csv", index = False)
train3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/train3.csv", index = False)
f3.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/validation3.csv", index = False)
train4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/train4.csv", index = False)
f4.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/validation4.csv", index = False)
train5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/train5.csv", index = False)
f5.to_csv("/Users/dhanvi/work/Intro_ML/code/Project 2/Project 2 Data/validation5.csv", index = False)