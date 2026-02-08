import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

def load_project_data():
    crime = pd.read_csv("crime.csv")
    crime["Total_Crime"] = crime.iloc[:, 3:].sum(axis=1)
    crime["Class"] = (crime["Total_Crime"] > crime["Total_Crime"].median()).astype(int)
    return crime[["Total_Crime"]].values[:20], crime["Class"].values[:20]

if __name__ == "__main__":
    X, y = load_project_data()

    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X, y)

    plt.scatter(X[y == 0], y[y == 0], color="blue", label="Class 0")
    plt.scatter(X[y == 1], y[y == 1], color="red", label="Class 1")

    plt.xlabel("Total Crime")
    plt.ylabel("Class")
    plt.title("Project Data Classification View")
    plt.legend()
    plt.show()
