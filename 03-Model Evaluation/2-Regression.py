# 回归评价指标

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score

# 数据准备
diabetes = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(diabetes.data, diabetes.target, test_size=0.2)

# 线性回归训练与预测
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n===== 回归评价指标 =====")
print(f"MAE  (平均绝对误差)\t: {mean_absolute_error(y_test, y_pred):.4f}")
print(f"MSE  (均方误差)\t\t: {mean_squared_error(y_test, y_pred):.4f}")
print(f"RMSE (均方根误差)\t\t: {root_mean_squared_error(y_test, y_pred):.4f}")
print(f"R²   (决定系数)\t\t: {r2_score(y_test, y_pred):.4f}")

