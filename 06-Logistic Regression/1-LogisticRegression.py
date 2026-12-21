import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

# ============ 1. 自己造数组：3 类、2 特征、每类 8 个样本 ============
rng = np.random.RandomState(42)

# 三个类别的中心点明显分开，保证可分
X0 = rng.randn(8, 2) + np.array([0.0, 0.0])   # 类 0：中心 (0, 0)
X1 = rng.randn(8, 2) + np.array([5.0, 0.0])   # 类 1：中心 (5, 0)
X2 = rng.randn(8, 2) + np.array([2.5, 4.0])   # 类 2：中心 (2.5, 4)

X = np.vstack([X0, X1, X2])                    # shape (24, 2)
y = np.array([0]*8 + [1]*8 + [2]*8)            # shape (24,)

print("X shape:", X.shape, " y shape:", y.shape)

# ============ 2. 划分（分类必须 stratify） ============
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y            # 保持各类比例
)
print("train:", X_train.shape, " test:", X_test.shape)

# ============ 3. 四种模型（全部套 StandardScaler） ============
# 模型1：sag + l2 + multinomial（sag 默认就是 multinomial，不写 multi_class）
model_sag = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        solver='sag',
        max_iter=1000,
        class_weight='balanced',
        random_state=42,
        C=1.0
    )
)

# 模型2：OVR 老写法 —— liblinear 只支持 ovr
model_ovr1 = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        solver='liblinear',      # liblinear 只做 ovr
        class_weight='balanced',
        random_state=42,
        C=1.0
    )
)

# 模型3：OVR 通用写法 —— OneVsRestClassifier 包装
model_ovr2 = make_pipeline(
    StandardScaler(),
    OneVsRestClassifier(
        LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            class_weight='balanced',
            random_state=42,
            C=1.0
        )
    )
)

# 模型4：softmax（lbfgs 对多分类默认就是 multinomial）
model_softmax = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        solver='lbfgs',
        max_iter=1000,
        class_weight='balanced',
        random_state=42,
        C=1.0
    )
)

# ============ 4. 训练 + 评估 ============
models = [
    ("sag-l2-multinomial", model_sag),
    ("liblinear-ovr", model_ovr1),
    ("OneVsRestClassifier", model_ovr2),
    ("softmax-lbfgs", model_softmax),
]

for name, m in models:
    m.fit(X_train, y_train)
    print(f"{name:24s} test acc = {m.score(X_test, y_test):.4f}")

# ============ 5. 对比 predict_proba（理解 multinomial vs OVR） ============
model_softmax.fit(X_train, y_train)
model_ovr2.fit(X_train, y_train)

p_soft = model_softmax.predict_proba(X_test)
p_ovr = model_ovr2.predict_proba(X_test)

print("\n=== softmax 概率（每行和为 1）===")
print(np.round(p_soft[:3], 3))
print("行和:", np.round(p_soft[:3].sum(axis=1), 3))

print("\n=== OVR 概率（每行和不一定为 1）===")
print(np.round(p_ovr[:3], 3))
print("行和:", np.round(p_ovr[:3].sum(axis=1), 3))

# ============ 6. 单样本预测（补全你之前的 model.pr） ============
x_new = np.array([[5.0, 0.0]])    # 靠近类 1 的中心

print("\nsoftmax 预测:", model_softmax.predict(x_new),
      " 概率:", np.round(model_softmax.predict_proba(x_new), 3))
print("OVR     预测:", model_ovr2.predict(x_new),
      " 概率:", np.round(model_ovr2.predict_proba(x_new), 3))