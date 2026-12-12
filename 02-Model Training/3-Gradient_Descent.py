# 简单梯度下降求解函数极值

import numpy as np
import matplotlib.pyplot as plt

# 初始值（任意）
x = 1
# 学习率
alpha = 0.1
# alpha = 0.9

x_list = list()
y_list = list()

# 目标函数
def f(x): return (x + 3) ** 2 - 5
# 梯度函数
def gradient(x): return 2 * (x + 3)

for i in range(100):
    y = f(x)
    x_list.append(x)
    y_list.append(y)
    grad = gradient(x)
    x = x - alpha * grad

X = np.arange(-7, 1, 0.1)
plt.plot(X, f(X))
plt.plot(x_list, y_list, "r")
plt.scatter(x_list, y_list, color="r")
plt.show()

