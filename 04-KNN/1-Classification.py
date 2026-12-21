# KNN 分类测试

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

X = np.array([[2, 1], [3, 1], [1, 4], [2, 6]])
y = np.array([0, 1, 0, 1])

knn = KNeighborsClassifier(n_neighbors=2, weights='distance')
knn.fit(X, y)

print(knn.predict(np.array([[4, 9]])))

