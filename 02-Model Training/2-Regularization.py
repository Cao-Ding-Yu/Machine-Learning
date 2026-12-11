# 模型正则化

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

plt.rcParams['font.sans-serif']=['KaiTi']
plt.rcParams['axes.unicode_minus']=False

# 1. 生成数据
X = np.linspace(-3, 3, 300).reshape(-1, 1)
y = np.sin(X) + np.random.uniform(low=-0.5, high=0.5, size=300).reshape(-1, 1)

fig, ax = plt.subplots(2, 3, figsize=(25, 12))
ax[0,0].scatter(X, y, c='yellow')
ax[0,1].scatter(X, y, c='yellow')
ax[0,2].scatter(X, y, c='yellow')

# 2. 划分训练集和测试集
trainX, testX, trainY, testY = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 模拟过拟合情况
scaler = StandardScaler()
poly20 = PolynomialFeatures(degree=20)

x_train = scaler.fit_transform(poly20.fit_transform(trainX))  # 训练集 fit_transform
x_test  = scaler.transform(poly20.transform(testX))

# ---------- 不加正则化项 ----------

model = LinearRegression()
model.fit(x_train, trainY)

test_loss = mean_squared_error(testY, model.predict(x_test))

ax[0,0].plot(X.ravel(), model.predict(scaler.transform(poly20.transform(X))).ravel(), 'red')
ax[0,0].text(-3, 1, f"测试误差：{np.asarray(test_loss).item():.4f}")
ax[1,0].bar(np.arange(21), model.coef_.reshape(-1))

# ---------- 加L1正则化项（Lasso回归） ----------

lasso = Lasso(alpha=0.01)
lasso.fit(x_train, trainY)

test_loss = mean_squared_error(testY, lasso.predict(x_test))

ax[0,1].plot(X.ravel(), lasso.predict(scaler.transform(poly20.transform(X))).ravel(), 'red')
ax[0,1].text(-3, 1, f"测试误差：{np.asarray(test_loss).item():.4f}")
ax[1,1].bar(np.arange(21), lasso.coef_.reshape(-1))

# ---------- 加L2正则化项（岭回归） ----------

ridge = Ridge(alpha=1)
ridge.fit(x_train, trainY)

test_loss = mean_squared_error(testY, ridge.predict(x_test))

ax[0,2].plot(X.ravel(), ridge.predict(scaler.transform(poly20.transform(X))).ravel(), 'red')
ax[0,2].text(-3, 1, f"测试误差：{np.asarray(test_loss).item():.4f}")
ax[1,2].bar(np.arange(21), ridge.coef_.reshape(-1))

plt.show()

