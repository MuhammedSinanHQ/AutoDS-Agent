# scripts/generate_demo.py
import pandas as pd
import numpy as np
import os

os.makedirs("data/raw", exist_ok=True)
np.random.seed(0)
n = 300
age = np.random.randint(20, 60, size=n)
experience = np.clip((age - 20) + np.random.randint(-3, 4, size=n), 0, 40)
salary = 20000 + experience * 2000 + (age - 30) * 100 + np.random.normal(0, 5000, size=n)
df = pd.DataFrame({"age": age, "experience": experience, "salary": salary})
df.to_csv("data/raw/demo_regression.csv", index=False)
print("Created data/raw/demo_regression.csv")
