class AutonomousAgent:
    """
    Central control loop for AutoDS Agent.
    This class owns the Observe → Plan → Execute → Reflect cycle.
    """

    def __init__(self, config: dict):
        self.config = config
        self.memory = []
        self.state = {}

    def observe(self, input_path: str):
        raise NotImplementedError("observe() not implemented")

    def plan(self, observation):
        raise NotImplementedError("plan() not implemented")

    def execute(self, plan):
        raise NotImplementedError("execute() not implemented")

    def reflect(self, result):
        raise NotImplementedError("reflect() not implemented")

    def run(self, input_path: str):
        """
        Single end-to-end autonomous run
        """
        observation = self.observe(input_path)
        plan = self.plan(observation)
        result = self.execute(plan)
        self.reflect(result)

        return result
