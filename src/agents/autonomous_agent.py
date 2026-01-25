# src/agents/autonomous_agent.py
from src.tools.eda_tool import EDATool
from src.utils.validators import validate_dataset
from src.core.planner import Planner
from src.tools.trainer_tool import TrainerTool


class AutonomousAgent:
    """
    Central control loop for AutoDS Agent.
    Observe → Plan → Execute → Reflect
    """

    def __init__(self, config: dict):
        self.config = config
        self.memory = []
        self.state = {}

    # OBSERVE
    def observe(self, input_path: str) -> dict:
        print("[Agent] Observing dataset...")
        eda_tool = EDATool()
        observation = eda_tool.run(input_path)
        validate_dataset(observation)
        self.memory.append({"stage": "observation", "data": observation})
        return observation

    # PLAN
    def plan(self, observation: dict) -> dict:
        print("[Agent] Planning...")
        planner = Planner(self.config)
        plan = planner.make_plan(observation)
        self.memory.append({"stage": "plan", "data": plan})
        return plan

    # EXECUTE
    def execute(self, plan: dict):
        print("[Agent] Executing plan (training)...")
        trainer = TrainerTool(output_dir="outputs")
        # expect to have the dataset path in the state or pass on run() call; we'll require it via self.state
        data_path = self.state.get("last_data_path")
        if not data_path:
            raise RuntimeError("No data_path found in agent state for training")

        result = trainer.run(data_path, plan)
        self.memory.append({"stage": "execute", "data": result})
        return result

    # REFLECT
    def reflect(self, result: dict):
        print("[Agent] Reflecting on results...")
        self.memory.append({"stage": "reflect", "data": result})
        # Minimal reflection: print best model and metric
        results = result.get("results", {})
        if not results:
            print("[Agent] No models trained.")
            return

        # choose best according to metric
        best_model = None
        best_score = None
        best_metric_name = None
        for m, info in results.items():
            for k, v in info.items():
                if k == "model_path":
                    continue
                # first metric encountered becomes comparison metric
                if best_model is None:
                    best_model = m
                    best_score = v
                    best_metric_name = k
                else:
                    # for accuracy higher is better, for rmse lower is better
                    if best_metric_name == "accuracy":
                        if v > best_score:
                            best_model, best_score = m, v
                    else:
                        if v < best_score:
                            best_model, best_score = m, v

        print(f"[Agent] Best model: {best_model} ({best_metric_name}={best_score})")

    # MAIN LOOP
    def run(self, input_path: str):
        # stash data path for trainer
        self.state["last_data_path"] = input_path

        observation = self.observe(input_path)
        plan = self.plan(observation)
        result = self.execute(plan)
        self.reflect(result)
        return result
