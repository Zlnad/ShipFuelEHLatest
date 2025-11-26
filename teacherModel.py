import os
from pathlib import Path
from typing import Union

import Distinguish
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from xgboost import XGBRegressor


DATA_SOURCE = Distinguish.disEasyData("data/mingxi_0618_0715_with_anomaly.csv")
TARGET_COLUMN = "MESFOC_nmile"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "xgb_ship_fuel_regressor.json"
BEST_PARAMS = {
    "n_estimators": 1200,
    "learning_rate": 0.05,
    "max_depth": 10,
    "min_child_weight": 5,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "gamma": 0.0,
}


def _safe_ratio(num: pd.Series, den: pd.Series, eps: float = 1e-6) -> pd.Series:
    return num / (den.replace(0, np.nan) + eps)


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """时间特征展开 + 风向分解 + 衍生物理特征."""
    df = df.copy()
    df["PCTime"] = pd.to_datetime(df["PCTime"], errors="coerce")
    df["pc_hour"] = df["PCTime"].dt.hour
    df["pc_minute"] = df["PCTime"].dt.minute
    df["pc_second"] = df["PCTime"].dt.second

    # 风速分解为向前/向侧成分
    wind_dir_rad = np.deg2rad(df["WindDir"])
    df["wind_u"] = df["WindSpd"] * np.cos(wind_dir_rad)
    df["wind_v"] = df["WindSpd"] * np.sin(wind_dir_rad)

    # 船体姿态与吃水
    df["heel_abs"] = df["ShipHeel"].abs()
    df["trim_abs"] = df["ShipTrim"].abs()
    df["draught_diff_bow_stern"] = df["ShipDraughtBow"] - df["ShipDraughtAstern"]
    df["draught_mid_avg"] = df[
        ["ShipDraughtMidLft", "ShipDraughtMidRgt"]
    ].mean(axis=1)

    # 动力与速度耦合
    df["torque_per_rpm"] = _safe_ratio(df["METorque"], df["MERpm"])
    df["power_per_rpm"] = _safe_ratio(df["MEShaftPow"], df["MERpm"])
    df["speed_per_power"] = _safe_ratio(df["ShipSpdToWater"], df["MEShaftPow"])
    df["slip_abs"] = df["ShipSlip"].abs()
    df["wind_to_speed_ratio"] = _safe_ratio(df["WindSpd"], df["ShipSpdToWater"])

    drop_cols = [col for col in ["PCTime", "DBSCAN_Label", "Is_Anomaly"] if col in df.columns]
    df.drop(columns=drop_cols, inplace=True)
    return df


def load_dataset(data_source: Union[str, os.PathLike, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    if isinstance(data_source, (str, os.PathLike)):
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
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.ffill().bfill()
    return X, y


def train_xgboost(X: pd.DataFrame, y: pd.Series, do_search: bool = False) -> XGBRegressor:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    base_params = dict(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        reg_alpha=0.1,
        reg_lambda=1.0,
    )
    best_params = BEST_PARAMS.copy()
    if do_search:
        search_model = XGBRegressor(**base_params)
        param_dist = {
            "n_estimators": [600, 800, 1000, 1200],
            "learning_rate": [0.02, 0.035, 0.05],
            "max_depth": [6, 8, 10],
            "min_child_weight": [1, 3, 5],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "gamma": [0, 0.1, 0.2],
        }
        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        search = RandomizedSearchCV(
            estimator=search_model,
            param_distributions=param_dist,
            n_iter=20,
            scoring="r2",
            cv=kfold,
            verbose=1,
            random_state=42,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best_params = search.best_params_
        print("最佳参数:", best_params)
        print(f"交叉验证最佳 R^2: {search.best_score_:.4f}")

    final_params = {**base_params, **best_params}
    model = XGBRegressor(**final_params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"R^2: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    feature_importance = (
        pd.Series(model.feature_importances_, index=X.columns)
        .sort_values(ascending=False)
        .head(15)
    )
    print("Top 15 特征重要性:")
    print(feature_importance)
    return model


def save_model(model: XGBRegressor, model_path: Path) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    print(f"模型已保存到 {model_path.resolve()}")


def main():
    X, y = load_dataset(DATA_SOURCE)
    model = train_xgboost(X, y)
    save_model(model, MODEL_PATH)


if __name__ == "__main__":
    main()