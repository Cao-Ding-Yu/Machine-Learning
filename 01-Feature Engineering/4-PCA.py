# PCA降维

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 两个主成分方向向量
pc1 = np.random.normal(0, 1, 1000)
pc2 = np.random.normal(0, 0.2, 1000)
# 第三主成分（噪声）
noise = np.random.normal(0, 0.05, 1000)
# 输入数据
X = np.vstack((pc1 + pc2, pc1 - pc2, pc2 + noise)).T

# 降维前数据可视化
fig = plt.figure(figsize=(12, 4))
ax1 = fig.add_subplot(121, projection='3d')
ax1.scatter(X[:, 0], X[:, 1], X[:, 2], c="green")
ax1.set_title('Before PCA(3D)')
ax1.set_xlabel('Feature1')
ax1.set_ylabel('Feature2')
ax1.set_zlabel('Feature3')

# PCA 降维
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 降维数据可视化
ax2 = fig.add_subplot(122)
ax2.scatter(X_pca[:, 0], X_pca[:, 1], c="green")
ax2.set_title('After PCA(2D)')
ax2.set_xlabel('Principal Component1')
ax2.set_ylabel('Principal Component2')
plt.show()
