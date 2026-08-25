import pandas as pd


def load_data(file_path):
    data = pd.read_csv(file_path)

    required_columns = {
        "Customer_ID",
        "Age",
        "Gender",
        "Annual_Income",
        "Spending_Score",
        "Purchase_Frequency"
    }

    if not required_columns.issubset(data.columns):
        raise ValueError("Dataset is missing required columns.")

    data = data.dropna().drop_duplicates()

    return data