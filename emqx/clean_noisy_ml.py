import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, cross_validate
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("dataset.csv")

X = df.drop(columns=["subscriber_throughput"])
y = df["subscriber_throughput"]


# -----------------------------
# Noise Function
# -----------------------------
def add_noise_percent(data, percent_rows=0.2, percent_change=0.2):

    data = data.copy()

    n_rows = int(len(data) * percent_rows)

    noisy_rows = np.random.choice(data.index, n_rows, replace=False)

    for col in data.columns:

        noise_factor = np.random.uniform(
            1 - percent_change,
            1 + percent_change,
            size=n_rows
        )

        data.loc[noisy_rows, col] = data.loc[noisy_rows, col] * noise_factor

    return data


# -----------------------------
# Models
# -----------------------------
models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42),
    "KNN": KNeighborsRegressor()
}


# -----------------------------
# Cross Validation
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)

results = []


# -----------------------------
# Scenario A
# Train Clean / Test Clean
# -----------------------------
scoring = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error"
}

for name, model in models.items():

    scores = cross_validate(model, X, y, cv=kf, scoring=scoring)

    results.append({
        "Scenario": "A_clean_train_clean_test",
        "Model": name,
        "R2_mean": scores["test_r2"].mean(),
        "R2_std": scores["test_r2"].std(),
        "MAE_mean": -scores["test_mae"].mean(),
        "RMSE_mean": -scores["test_rmse"].mean()
    })


# -----------------------------
# Scenario B
# Train Clean / Test Noisy
# -----------------------------
for name, model in models.items():

    r2_list = []
    mae_list = []
    rmse_list = []

    for train_index, test_index in kf.split(X):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # add noise ONLY to test
        X_test_noisy = add_noise_percent(X_test)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test_noisy)

        r2_list.append(r2_score(y_test, y_pred))
        mae_list.append(mean_absolute_error(y_test, y_pred))
        rmse_list.append(np.sqrt(mean_squared_error(y_test, y_pred)))

    results.append({
        "Scenario": "B_clean_train_noisy_test",
        "Model": name,
        "R2_mean": np.mean(r2_list),
        "R2_std": np.std(r2_list),
        "MAE_mean": np.mean(mae_list),
        "RMSE_mean": np.mean(rmse_list)
    })


# -----------------------------
# Scenario C
# Train Noisy / Test Noisy
# -----------------------------
X_noisy2 = add_noise_percent(X)

for name, model in models.items():

    scores = cross_validate(model, X_noisy2, y, cv=kf, scoring=scoring)

    results.append({
        "Scenario": "C_noisy_train_noisy_test",
        "Model": name,
        "R2_mean": scores["test_r2"].mean(),
        "R2_std": scores["test_r2"].std(),
        "MAE_mean": -scores["test_mae"].mean(),
        "RMSE_mean": -scores["test_rmse"].mean()
    })


# -----------------------------
# Scenario D
# Train Noisy / Test Clean
# -----------------------------
for name, model in models.items():

    r2_list = []
    mae_list = []
    rmse_list = []

    for train_index, test_index in kf.split(X):

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # add noise ONLY to train
        X_train_noisy = add_noise_percent(X_train)

        model.fit(X_train_noisy, y_train)

        y_pred = model.predict(X_test)

        r2_list.append(r2_score(y_test, y_pred))
        mae_list.append(mean_absolute_error(y_test, y_pred))
        rmse_list.append(np.sqrt(mean_squared_error(y_test, y_pred)))

    results.append({
        "Scenario": "D_noisy_train_clean_test",
        "Model": name,
        "R2_mean": np.mean(r2_list),
        "R2_std": np.std(r2_list),
        "MAE_mean": np.mean(mae_list),
        "RMSE_mean": np.mean(rmse_list)
    })


# -----------------------------
# Save Results
# -----------------------------
results_df = pd.DataFrame(results)

results_df.to_csv("cv_noise_scenarios_results.csv", index=False)

print(results_df)

