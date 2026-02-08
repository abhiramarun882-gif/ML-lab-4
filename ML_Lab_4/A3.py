import numpy as np
import matplotlib.pyplot as plt

def generate_training_data():
    X = np.random.randint(1, 11, size=(20, 2))
    y = np.array([0 if x[0] + x[1] < 12 else 1 for x in X])
    return X, y

if __name__ == "__main__":
    np.random.seed(42)

    X_train, y_train = generate_training_data()

    plt.scatter(X_train[y_train == 0][:, 0],
                X_train[y_train == 0][:, 1],
                color="blue", label="Class 0")

    plt.scatter(X_train[y_train == 1][:, 0],
                X_train[y_train == 1][:, 1],
                color="red", label="Class 1")

    plt.xlabel("X Feature")
    plt.ylabel("Y Feature")
    plt.title("Synthetic Training Data")
    plt.legend()
    plt.show()
