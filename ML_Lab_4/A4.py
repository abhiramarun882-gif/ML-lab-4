import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

def generate_grid():
    x = np.arange(0, 10, 0.1)
    y = np.arange(0, 10, 0.1)
    xx, yy = np.meshgrid(x, y)
    return np.c_[xx.ravel(), yy.ravel()]

if __name__ == "__main__":
    np.random.seed(42)

    X_train = np.random.randint(1, 11, size=(20, 2))
    y_train = np.array([0 if x[0] + x[1] < 12 else 1 for x in X_train])

    grid_points = generate_grid()

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    predictions = model.predict(grid_points)

    plt.scatter(grid_points[predictions == 0][:, 0],
                grid_points[predictions == 0][:, 1],
                s=1, color="lightblue")

    plt.scatter(grid_points[predictions == 1][:, 0],
                grid_points[predictions == 1][:, 1],
                s=1, color="lightcoral")

    plt.title("Decision Boundary (k = 3)")
    plt.show()
