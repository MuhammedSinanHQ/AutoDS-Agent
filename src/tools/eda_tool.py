import pandas as pd

class EDATool:
    """
    Tool responsible for basic data inspection and validation.
    """

    def run(self, data_path: str) -> dict:
        df = pd.read_csv(data_path)

        observation = {
            "n_rows": df.shape[0],
            "n_cols": df.shape[1],
            "columns": list(df.columns),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "missing_values": df.isnull().sum().to_dict(),
            "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
            "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
            "sample_rows": df.head(5).to_dict(orient="records")
        }

        return observation
