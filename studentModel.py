from pathlib import Path
from typing import Union

import Distinguish
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)


DATA_SOURCE = Distinguish.disHardData("data/mingxi_0618_0715_with_anomaly.csv")
TARGET_COLUMN = "MESFOC_nmile"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "rf_ship_fuel_student.joblib"
BASE_PARAMS = dict(
    random_state=42,
    n_jobs=-1,
    bootstrap=True,
)
BEST_PARAMS = dict(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=3,
    max_features="sqrt",
)


def _safe_ratio(num: pd.Series, den: pd.Series, eps: float = 1e-6) -> pd.Series:
    return num / (den.replace(0, np.nan) + eps)


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["PCTime"] = pd.to_datetime(df["PCTime"], errors="coerce")
    df["pc_hour"] = df["PCTime"].dt.hour
    df["pc_minute"] = df["PCTime"].dt.minute
    df["pc_second"] = df["PCTime"].dt.second

    wind_dir_rad = np.deg2rad(df["WindDir"])
    df["wind_u"] = df["WindSpd"] * np.cos(wind_dir_rad)
    df["wind_v"] = df["WindSpd"] * np.sin(wind_dir_rad)

    df["heel_abs"] = df["ShipHeel"].abs()
    df["trim_abs"] = df["ShipTrim"].abs()
    df["draught_diff_bow_stern"] = df["ShipDraughtBow"] - df["ShipDraughtAstern"]
    df["draught_mid_avg"] = df[
        ["ShipDraughtMidLft", "ShipDraughtMidRgt"]
    ].mean(axis=1)

    df["torque_per_rpm"] = _safe_ratio(df["METorque"], df["MERpm"])
    df["power_per_rpm"] = _safe_ratio(df["MEShaftPow"], df["MERpm"])
    df["speed_per_power"] = _safe_ratio(df["ShipSpdToWater"], df["MEShaftPow"])
    df["slip_abs"] = df["ShipSlip"].abs()
    df["wind_to_speed_ratio"] = _safe_ratio(df["WindSpd"], df["ShipSpdToWater"])

    drop_cols = [col for col in ["PCTime", "DBSCAN_Label", "Is_Anomaly"] if col in df.columns]
    df.drop(columns=drop_cols, inplace=True)
    return df


def load_dataset(data_source: Union[str, Path, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    if isinstance(data_source, (str, Path)):
        df = pd.read_csv(data_source)
    elif isinstance(data_source, pd.DataFrame):
        df = data_source.copy()
    else:
        raise ValueError("data_source 需要是文件路径或 DataFrame")

    df = _feature_engineering(df)
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"数据中缺少目标列: {TARGET_COLUMN}")

    y = df[TARGET_COLUMN].astype(float)
    X = df.drop(columns=[TARGET_COLUMN])
    X = X.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    return X, y


def train_student_model(X: pd.DataFrame, y: pd.Series, do_search: bool = False) -> RandomForestRegressor:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    best_params = BEST_PARAMS.copy()

    if do_search:
        param_dist = {
            "n_estimators": [200, 300, 500, 800],
            "max_depth": [8, 12, 16, None],
            "min_samples_split": [2, 4, 6, 8],
            "min_samples_leaf": [1, 2, 3, 4],
            "max_features": ["sqrt", "log2", 0.6, 0.8],
            "bootstrap": [True, False],
        }
        search_model = RandomForestRegressor(**BASE_PARAMS)
        search = RandomizedSearchCV(
            estimator=search_model,
            param_distributions=param_dist,
            n_iter=20,
            scoring="r2",
            cv=5,
            n_jobs=-1,
            random_state=42,
            verbose=1,
        )
        search.fit(X_train, y_train)
        best_params = search.best_params_
        print("学生模型最佳参数:", best_params)
        print(f"学生模型调参最佳 R^2: {search.best_score_:.4f}")

    final_params = {**BASE_PARAMS, **best_params}
    model = RandomForestRegressor(**final_params)
    model.fit(X_train, y_train)

    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"5 折平均 R^2: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"测试集 R^2: {r2:.4f}")
    print(f"测试集 RMSE: {rmse:.4f}")
    print(f"测试集 MAE: {mae:.4f}")
    return model


def save_model(model: RandomForestRegressor, model_path: Path) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"学生模型已保存到 {model_path.resolve()}")


def main():
    X, y = load_dataset(DATA_SOURCE)
    model = train_student_model(X, y)
    save_model(model, MODEL_PATH)


if __name__ == "__main__":
    main()

