import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mse, rmse, mape, r2

if __name__ == "__main__":
    # Example actual vs predicted values
    y_actual = np.array([100, 120, 130, 125, 140])
    y_predicted = np.array([102, 118, 128, 130, 138])

    mse, rmse, mape, r2 = regression_metrics(y_actual, y_predicted)

    print("MSE:", mse)
    print("RMSE:", rmse)
    print("MAPE:", mape)
    print("R2 Score:", r2)
