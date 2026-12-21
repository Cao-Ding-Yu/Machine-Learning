# 心脏病预测

import joblib
import pandas as pd
from typing import cast
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

# 1. 加载数据集
heart_disease_data = cast(pd.DataFrame, pd.read_csv("../data/heart_disease.csv"))
heart_disease_data = heart_disease_data.dropna()

# 2. 数据集划分
X = heart_disease_data.drop("是否患有心脏病", axis=1)
y = heart_disease_data["是否患有心脏病"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. 特征工程
numerical_features = ["年龄", "静息血压", "胆固醇", "最大心率", "运动后的ST下降", "主血管数量"]
categorical_features = ["胸痛类型", "静息心电图结果", "峰值ST段的斜率", "地中海贫血"]
binary_features = ["性别", "空腹血糖", "运动性心绞痛"]

columnTransformer = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(sparse_output=False), categorical_features),
        ("bin", "passthrough", binary_features)
    ]
)
X_train = columnTransformer.fit_transform(X_train)
X_test = columnTransformer.transform(X_test)

# 4. 模型训练
param_grid = {"n_neighbors": list(range(1, 11)), "weights": ["uniform", "distance"]}
grid_search_cv = GridSearchCV(estimator=KNeighborsClassifier(), param_grid=param_grid, cv=10)
grid_search_cv.fit(X_train, y_train)

# 5. 参数结果
print(pd.DataFrame(grid_search_cv.cv_results_).to_string())
print(grid_search_cv.best_params_)
print(grid_search_cv.best_score_)

# 6. 测试评估
knn = grid_search_cv.best_estimator_
print(knn.score(X_test, y_test))

