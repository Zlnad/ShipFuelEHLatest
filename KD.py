from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

import studentModel
import teacherModel


DATA_SOURCE = "data/mingxi_0618_0715_with_anomaly.csv"
MODEL_DIR = Path("models")
DISTILLED_STUDENT_PATH = MODEL_DIR / "rf_ship_fuel_student_distilled.joblib"
ALPHA = 0.9  # ground truth 权重


def load_teacher() -> XGBRegressor:
    model = XGBRegressor()
    model.load_model(teacherModel.MODEL_PATH)
    return model


def prepare_distillation_data() -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    X_student, y_true = studentModel.load_dataset(DATA_SOURCE)
    X_teacher, _ = teacherModel.load_dataset(DATA_SOURCE)

    teacher_model = load_teacher()
    teacher_soft = teacher_model.predict(X_teacher)

    X_aug = X_student.copy()
    X_aug["teacher_pred"] = teacher_soft

    y_distill = ALPHA * y_true.values + (1 - ALPHA) * teacher_soft
    return X_aug, y_true, y_distill


def train_distilled_student(
    X: pd.DataFrame, y_true: pd.Series, y_distill: np.ndarray
) -> RandomForestRegressor:
    X_train, X_test, y_true_train, y_true_test, y_distill_train, y_distill_test = train_test_split(
        X, y_true, y_distill, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=14,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_distill_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_true_test, y_pred)
    mse = mean_squared_error(y_true_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true_test, y_pred)
    print(f"alpha: {ALPHA}")
    print(f"蒸馏学生 R^2: {r2:.4f}")
    print(f"蒸馏学生 RMSE: {rmse:.4f}")
    print(f"蒸馏学生 MAE: {mae:.4f}")
    return model


def save_student(model: RandomForestRegressor) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, DISTILLED_STUDENT_PATH)
    print(f"蒸馏学生模型已保存到 {DISTILLED_STUDENT_PATH.resolve()}")


def main():
    X, y_true, y_distill = prepare_distillation_data()
    model = train_distilled_student(X, y_true, y_distill)
    save_student(model)


if __name__ == "__main__":
    main()

