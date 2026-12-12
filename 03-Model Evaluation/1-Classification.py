# 分类评价指标

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,recall_score,
    f1_score, classification_report,roc_auc_score, roc_curve
)

plt.rcParams['font.sans-serif'] = ['KaiTi']
plt.rcParams['axes.unicode_minus'] = False

# 1. 生成数据
X, y = make_classification(n_samples=1000, n_features=20, n_classes=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2. 训练与预测
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 3. 混淆矩阵
matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(matrix, annot=True, fmt='d', cmap="Blues", xticklabels=["预测 0", "预测 1"], yticklabels=["真实 0", "真实 1"])
plt.title("混淆矩阵")
plt.show()

# 4. 指标
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, pos_label=1))
print("Recall   :", recall_score(y_test, y_pred, pos_label=1))
print("F1       :", f1_score(y_test, y_pred, pos_label=1))

# 5. 统计报告
print(classification_report(y_test, y_pred, target_names=["类 0", "类 1"]))

# 6. AUC
y_pred_proba = model.predict_proba(X_test)[:, 1]
print("AUC:", roc_auc_score(y_test, y_pred_proba))

# 7. ROC
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="red", linewidth=2)
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
plt.xlabel("假正率 FPR (False Positive Rate)")
plt.ylabel("真正率 TPR (True Positive Rate)")
plt.title("ROC 曲线")
plt.grid(alpha=0.3)
plt.show()

