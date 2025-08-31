# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def dist(x1, x2, m1, m2):
    return (x1 - m1) ** 2 + (x2 - m2) ** 2


def generateCentroids(X, K, n):
    indices = np.random.choice(X.shape[0], K, replace=False)
    return X[indices, :n]


def assign_to_centroids(X, c, m, mu, centroids):
    for i in range(m):
        dist1 = dist(X[i, 0], X[i, 1], centroids[0, 0], centroids[0, 1])
        dist2 = dist(X[i, 0], X[i, 1], centroids[1, 0], centroids[1, 1])
        if dist1 < dist2:
            c[i] = 0
            mu[i] = centroids[0]
        else:
            c[i] = 1
            mu[i] = centroids[1]
    return mu, c


def J(X, centroids, m, c):
    distance = 0
    for j in range(m):
        k = int(c[j])
        distance += dist(X[j, 0], X[j, 1], centroids[k, 0], centroids[k, 1])
    return distance / m


def find_new_centroids(X, m, n, K, c):
    centroids = np.zeros((K, n))
    for k in range(K):
        points = X[c == k]
        if len(points) > 0:
            centroids[k] = np.mean(points, axis=0)
    return centroids


# Main


#Ask for a training file
inputFile = input("Input training file here: ")
df = pd.read_csv(inputFile)
df = (df - df.mean())/(df.std())

print(df.head())
print(df.index)

m = len(df.index)
n = len(df.columns)
k = 2
c = np.zeros(m, dtype=int)
X = df.to_numpy()
mu = np.zeros((m, n))

centroids = generateCentroids(X, k, n)


print(m)
print("Initial Centroids:\n", centroids)

centroid_colors = ['red', 'purple']

plt.scatter(X[:, 0], X[:, 1])
for i in range(k):
    plt.scatter(centroids[i, 0], centroids[i, 1], c=centroid_colors[i], marker='^', s=100, label=f'Centroid {i+1}')
plt.title("bill_length_mm vs bill_depth_mm: Initial")
plt.xlabel("bill_length_mm")
plt.ylabel("bill_depth_mm")
plt.show()



    
for i in range(3):
    mu, c = assign_to_centroids(X, c, m, mu, centroids)
    cost = J(X, centroids, m, c)
    centroids = find_new_centroids(X, m, n, k, c)
    print(f"Iteration {i + 1}, Cost: {cost}")

# Final Visualization
colors = ['red', 'purple']
marker = ['o','^']
for i in range(k):
    plt.scatter(X[c == i, 0], X[c == i, 1], c=colors[i],marker=marker[i], label=f"Cluster {i+1}")
for i in range(k):
    plt.scatter(centroids[i, 0], centroids[i, 1], c=colors[i], marker=marker[i], s=100, label=f'Centroid {i+1}')


print("Final Centroids:\n", centroids)
plt.title("bill_length_mm vs bill_depth_mm: Final")
plt.xlabel("bill_length_mm")
plt.ylabel("bill_depth_mm")
plt.legend()
plt.show()

