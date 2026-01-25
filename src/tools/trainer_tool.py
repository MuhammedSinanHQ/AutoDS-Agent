# src/tools/trainer_tool.py
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score


MODEL_FACTORIES = {
    "linear_regression": lambda: LinearRegression(),
    "logistic_regression": lambda: LogisticRegression(max_iter=500),
    "random_forest": lambda: RandomForestClassifier(n_estimators=50, n_jobs=1),
    "random_forest_regressor": lambda: RandomForestRegressor(n_estimators=50, n_jobs=1),
}


class TrainerTool:
    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def run(self, data_path: str, plan: dict) -> dict:
        df = pd.read_csv(data_path)
        target = plan["target"]

        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in dataset")

        X = df.drop(columns=[target])
        # keep numeric features only for now (simple)
        X = X.select_dtypes(include=[np.number])
        y = df[target]

        if X.shape[1] == 0:
            raise ValueError("No numeric features found after automatic selection")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        results = {}
        for model_name in plan.get("models", []):
            factory = MODEL_FACTORIES.get(model_name)
            if factory is None:
                continue

            model = factory()
            model.fit(X_train, y_train)

            preds = model.predict(X_test)
            if plan["problem_type"] == "regression":
                rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
                metric_value = rmse
                metric_name = "rmse"
            else:
                # classification: force discrete predictions if probabilities returned
                try:
                    preds_disc = np.array(preds)
                except Exception:
                    preds_disc = preds
                acc = float(accuracy_score(y_test, preds_disc))
                metric_value = acc
                metric_name = "accuracy"

            model_path = os.path.join(self.output_dir, f"{model_name}.joblib")
            joblib.dump(model, model_path)

            results[model_name] = {
                "model_path": model_path,
                metric_name: metric_value,
            }

        return {"results": results}
