import yaml
from src.agents.autonomous_agent import AutonomousAgent

def load_config():
    with open("config/agent_config.yaml", "r") as f:
        return yaml.safe_load(f)

if __name__ == "__main__":
    config = load_config()
    agent = AutonomousAgent(config=config)

    try:
        agent.run("data/raw/sample.csv")
    except Exception as e:
        print(f"[Agent Error] {e}")
