# src/core/planner.py
from typing import Dict, List


class Planner:
    """
    Simple planner: detect target, infer problem type, select candidate models.
    """

    def __init__(self, config: dict):
        self.config = config

    def detect_target(self, observation: dict, hint: str = None) -> str:
        cols = observation["columns"]
        if hint and hint in cols:
            return hint
        for candidate in ("target", "label", "y"):
            if candidate in cols:
                return candidate
        # fallback: last column is target
        return cols[-1]

    def infer_problem_type(self, observation: dict, target: str) -> str:
        dtypes = observation.get("dtypes", {})
        dtype = dtypes.get(target, "object")
        # numeric dtype -> maybe regression; check sample uniqueness
        if "int" in dtype or "float" in dtype:
            sample_rows = observation.get("sample_rows", [])
            vals = [r.get(target) for r in sample_rows if target in r]
            try:
                unique_count = len(set(vals))
            except Exception:
                unique_count = 0
            # heuristic threshold
            return "regression" if unique_count > 20 else "classification"
        return "classification"

    def select_models(self, problem_type: str) -> List[str]:
        allowed = self.config.get("planning", {}).get("allowed_models", [])
        if problem_type == "regression":
            preferred = ["linear_regression", "random_forest_regressor"]
        else:
            preferred = ["logistic_regression", "random_forest"]
        # filter by allowed set from config
        return [m for m in preferred if m in allowed]

    def make_plan(self, observation: dict, target_hint: str = None) -> Dict:
        target = self.detect_target(observation, target_hint)
        problem = self.infer_problem_type(observation, target)
        models = self.select_models(problem)
        plan = {
            "target": target,
            "problem_type": problem,
            "models": models,
            "cv_folds": 5,
            "metric": "rmse" if problem == "regression" else "accuracy",
        }
        return plan
