# 斯皮尔曼相关系数：衡量两个变量之间的单调关系

import pandas as pd

X = [[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]]
y = [55, 65, 70, 75, 85, 50, 60, 72, 80, 58]
X = pd.DataFrame(X)
y = pd.Series(y)

print(X.corrwith(y, method="spearman"))
