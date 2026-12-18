from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

X = [[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]]
y = [55, 65, 70, 75, 85, 50, 60, 72, 80, 58]

pipe = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        penalty=None,
        loss='squared_error',
        max_iter=100_000,
        eta0=1e-2,
        learning_rate='constant',
        tol=1e-4,
        average=True,
        random_state=42,
        early_stopping=False
    )
)
pipe.fit(X, y)

print(pipe.named_steps['sgdregressor'].coef_)
print(pipe.named_steps['sgdregressor'].intercept_)