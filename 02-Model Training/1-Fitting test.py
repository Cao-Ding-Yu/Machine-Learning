# 拟合测试

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

plt.rcParams['font.sans-serif']=['KaiTi']
plt.rcParams['axes.unicode_minus']=False

# 1. 生成数据
X = np.linspace(-3, 3, 300).reshape(300, 1)
y = np.sin(X) + np.random.uniform(low=-0.5, high=0.5, size=300).reshape(300, 1)

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].scatter(X, y, c='y')
ax[1].scatter(X, y, c='y')
ax[2].scatter(X, y, c='y')

# 2. 划分训练集和测试集
trainX, testX, trainY, testY = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 定义线性回归模型
model = LinearRegression()

# ---------- 欠拟合 ----------
model.fit(trainX, trainY)

test_loss1 = mean_squared_error(testY, model.predict(testX))
train_loss1 = mean_squared_error(trainY, model.predict(trainX))

ax[0].plot(X.ravel(), model.predict(X).ravel(), 'red')
ax[0].text(-3, 1, f"测试误差：{np.asarray(test_loss1).item():.4f}")
ax[0].text(-3, 1.3, f"训练误差：{np.asarray(train_loss1).item():.4f}")

# ---------- 恰好拟合 ----------
poly5 = PolynomialFeatures(degree=5, include_bias=False)
x_train2 = poly5.fit_transform(trainX)
x_test2 = poly5.transform(testX)

model.fit(x_train2, trainY)

test_loss2 = mean_squared_error(testY, model.predict(x_test2))
train_loss2 = mean_squared_error(trainY, model.predict(x_train2))

ax[1].plot(X.ravel(), model.predict(poly5.transform(X)).ravel(), 'red')
ax[1].text(-3, 1, f"测试误差：{np.asarray(test_loss2).item():.4f}")
ax[1].text(-3, 1.3, f"训练误差：{np.asarray(train_loss2).item():.4f}")

# ---------- 过拟合 ----------
poly20 = PolynomialFeatures(degree=20, include_bias=False)
x_train3 = poly20.fit_transform(trainX)
x_test3 = poly20.transform(testX)

model.fit(x_train3, trainY)

test_loss3 = mean_squared_error(testY, model.predict(x_test3))
train_loss3 = mean_squared_error(trainY, model.predict(x_train3))

ax[2].plot(X.ravel(), model.predict(poly20.transform(X)).ravel(), 'red')
ax[2].text(-3, 1, f"测试误差：{np.asarray(test_loss3).item():.4f}")
ax[2].text(-3, 1.3, f"训练误差：{np.asarray(train_loss3).item():.4f}")

plt.show()