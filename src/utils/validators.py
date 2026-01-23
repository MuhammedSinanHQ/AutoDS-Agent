def validate_dataset(observation: dict):
    if observation["n_rows"] < 50:
        raise ValueError("Dataset too small for reliable modeling")

    if len(observation["numeric_columns"]) == 0:
        raise ValueError("No numeric columns found")

    if observation["n_cols"] < 2:
        raise ValueError("Dataset must have at least one feature and one target")
