import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

def load_project_data():
    crime = pd.read_csv("crime.csv")
    crime["Total_Crime"] = crime.iloc[:, 3:].sum(axis=1)
    crime["Class"] = (crime["Total_Crime"] > crime["Total_Crime"].median()).astype(int)
    X = crime[["Total_Crime"]].values
    y = crime["Class"].values
    return X, y

def train_knn(X_train, y_train, k):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model

if __name__ == "__main__":
    X, y = load_project_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = train_knn(X_train, y_train, k=3)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    print("Train Confusion Matrix:\n", confusion_matrix(y_train, y_train_pred))
    print("Test Confusion Matrix:\n", confusion_matrix(y_test, y_test_pred))

    print("Train Precision:", precision_score(y_train, y_train_pred))
    print("Test Precision:", precision_score(y_test, y_test_pred))

    print("Train Recall:", recall_score(y_train, y_train_pred))
    print("Test Recall:", recall_score(y_test, y_test_pred))

    print("Train F1 Score:", f1_score(y_train, y_train_pred))
    print("Test F1 Score:", f1_score(y_test, y_test_pred))
