
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

x = [[5], [8], [10], [12], [15], [3], [7], [9], [14], [6]]
y = [55, 65, 70, 75, 85, 50, 60, 72, 80, 58]
X = [[11]]

model = LinearRegression()
model.fit(x, y)

x_line = np.arange(0, 15, 0.1).reshape(-1, 1)
y_line = model.predict(x_line)
plt.plot(x_line, y_line, color='red')
plt.scatter(x, y, color='blue')
plt.scatter(X, model.predict(X), color='green')
plt.show()

