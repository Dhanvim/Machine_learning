# -*- coding: utf-8 -*-
import numpy as np

x = np.array([1,2,3,4])
print(x.shape)
x = np.array([[1,2,3,4]])
print(x)
print(x.shape)
print("")

A = np.array([[1,2,3], [4,5,6]])
print(A)
print("")

b = np.array([[1],[2],[3]])
print(b)
print("")

print(A.shape)
print(b.shape)
print(np.zeros((2,3)))
print("")

C = np.array([[1,2],[3,4]])
D = np.array([[8,7],[6,5]])
E = np.array([[2,3]])
print("C + D = ", C + D)
print("C - D = ", C - D)
print("C * E = ", C * E)

print("C * D = ", C * D)