from pathlib import Path

import joblib

from preprocess import load_data


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "customer_segmentation_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "customers.csv"


def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Please train the model first."
        )

    saved_data = joblib.load(MODEL_PATH)

    return (
        saved_data["scaler"],
        saved_data["model"],
        saved_data["features"]
    )


def predict_clusters():
    data = load_data(DATASET_PATH)

    scaler, model, features = load_trained_model()

    X = data[features]
    X_scaled = scaler.transform(X)

    data["Cluster"] = model.predict(X_scaled)

    return data


if __name__ == "__main__":
    try:
        result = predict_clusters()
        print(result.to_string(index=False))
    except FileNotFoundError as error:
        print(error)