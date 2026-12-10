# 低方差过滤法

import numpy as np
from sklearn.feature_selection import VarianceThreshold

# 特征 A(标准差=1) 与 B(标准差=0.1)
a = np.random.randn(100)
b = np.random.normal(5, 0.1, 100)

# 构建特征集合
X = np.vstack((a,b)).T

# 方差过滤
vt = VarianceThreshold(0.01)
X_finish = vt.fit_transform(X)
print(X_finish)





