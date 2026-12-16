# 归一化
from sklearn.preprocessing import MinMaxScaler

X = [[2, 1], [3, 1], [1, 4], [2, 6]]
print(MinMaxScaler(feature_range=(-1, 1)).fit_transform(X))

