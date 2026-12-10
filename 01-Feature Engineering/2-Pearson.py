# 皮尔逊相关系数法

import pandas as pd
import seaborn as sns
from typing import cast
import matplotlib.pyplot as plt

# 读取原始 csv 文件
advertising = cast(pd.DataFrame, pd.read_csv('../data/advertising.csv'))
advertising = advertising.drop(advertising.columns[0], axis=1)
advertising = advertising.dropna()

# 构建特征与结果集
X = advertising.drop("Sales", axis=1)
y = advertising["Sales"]

# 计算 X 每一列和 Y 的皮尔逊相似度
print(X.corrwith(y, method="pearson"))

# 绘制两两元素之间相关度热力图
corr_matrix = advertising.corr(method="pearson")
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Matrix")
plt.show()

