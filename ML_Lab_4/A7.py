import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

def load_project_data():
    crime = pd.read_csv("crime.csv")
    crime["Total_Crime"] = crime.iloc[:, 3:].sum(axis=1)
    crime["Class"] = (crime["Total_Crime"] > crime["Total_Crime"].median()).astype(int)
    X = crime[["Total_Crime"]].values
    y = crime["Class"].values
    return X, y

if __name__ == "__main__":
    X, y = load_project_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    param_grid = {"n_neighbors": list(range(1, 21))}

    grid = GridSearchCV(
        KNeighborsClassifier(),
        param_grid,
        cv=5,
        scoring="f1"
    )

    grid.fit(X_train, y_train)

    print("Best k value:", grid.best_params_)
    print("Best F1 Score:", grid.best_score_)
