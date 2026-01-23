from src.tools.eda_tool import EDATool
from src.utils.validators import validate_dataset


class AutonomousAgent:
    """
    Central control loop for AutoDS Agent.
    Observe → Plan → Execute → Reflect
    """

    def __init__(self, config: dict):
        self.config = config
        self.memory = []
        self.state = {}

    # -------------------------
    # OBSERVE
    # -------------------------
    def observe(self, input_path: str) -> dict:
        print("[Agent] Observing dataset...")

        eda_tool = EDATool()
        observation = eda_tool.run(input_path)

        validate_dataset(observation)

        self.memory.append({
            "stage": "observation",
            "data": observation
        })

        return observation

    # -------------------------
    # PLAN (placeholder for Step 3)
    # -------------------------
    def plan(self, observation: dict) -> dict:
        print("[Agent] Planning (placeholder)...")

        plan = {
            "status": "planning_not_implemented_yet",
            "observation_summary": {
                "rows": observation["n_rows"],
                "cols": observation["n_cols"]
            }
        }

        self.memory.append({
            "stage": "plan",
            "data": plan
        })

        return plan

    # -------------------------
    # EXECUTE (placeholder)
    # -------------------------
    def execute(self, plan: dict):
        print("[Agent] Executing (placeholder)...")

        result = {
            "status": "execution_not_implemented_yet",
            "plan_received": plan
        }

        self.memory.append({
            "stage": "execute",
            "data": result
        })

        return result

    # -------------------------
    # REFLECT (placeholder)
    # -------------------------
    def reflect(self, result: dict):
        print("[Agent] Reflecting (placeholder)...")

        self.memory.append({
            "stage": "reflect",
            "data": {
                "result_status": result.get("status", "unknown")
            }
        })

    # -------------------------
    # MAIN LOOP
    # -------------------------
    def run(self, input_path: str):
        observation = self.observe(input_path)
        plan = self.plan(observation)
        result = self.execute(plan)
        self.reflect(result)

        return result
