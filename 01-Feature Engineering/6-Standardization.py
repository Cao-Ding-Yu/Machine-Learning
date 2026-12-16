# 标准化
from sklearn.preprocessing import StandardScaler

X = [[2, 1], [3, 1], [1, 4], [2, 6]]
print(StandardScaler().fit_transform(X))

