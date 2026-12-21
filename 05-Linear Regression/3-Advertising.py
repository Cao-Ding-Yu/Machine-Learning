
import pandas as pd
from typing import cast
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error

# 数据读取与预处理
dataset = cast(pd.DataFrame, pd.read_csv("../data/advertising.csv"))
dataset = dataset.dropna()
dataset = dataset.drop(columns=dataset.columns[0])

# 数据集划分
X = dataset.drop(columns='Sales')
y = dataset['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 数学拟合
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)
print("LR Coefficients:", model_lr.coef_)
print("LR Intercept:", model_lr.intercept_)

# 梯度迭代
model_sgd = SGDRegressor(
    max_iter=100_000,
    tol=1e-4,
    random_state=42,
    average=True
)
model_sgd.fit(X_train, y_train)
print("SGD Coefficients:", model_sgd.coef_)
print("SGD Intercept:", model_sgd.intercept_)

# 回归评估
y_pred1 = model_lr.predict(X_test)
y_pred2 = model_sgd.predict(X_test)
print("LR  MSE:", mean_squared_error(y_test, y_pred1))
print("SGD MSE:", mean_squared_error(y_test, y_pred2))
print("LR  R²:", model_lr.score(X_test, y_test))
print("SGD R²:", model_sgd.score(X_test, y_test))