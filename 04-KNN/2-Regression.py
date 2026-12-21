# KNN 回归测试

from sklearn.neighbors import KNeighborsRegressor

X = [[2, 1], [3, 1], [1, 4], [2, 6]]
y = [0.5, 0.33, 4, 3]

knn = KNeighborsRegressor(n_neighbors=2, weights='distance')
knn.fit(X, y)

print(knn.predict([[4, 9]]))

