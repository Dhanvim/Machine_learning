# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('/Users/dhanvi/work/Intro_ML/data/HouseData.csv')

X = df["Square Feet"].to_numpy()
Y = df["Price"].to_numpy()

plt.scatter(X, Y)
w0 =  0.013951082570736543
w1 = 124.69173571951539


Y = w0 + w1 * X

plt.plot(X, Y)