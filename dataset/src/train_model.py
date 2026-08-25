from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from preprocess import load_data


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "customers.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "customer_segmentation_model.pkl"


def train_model():
    data = load_data(DATASET_PATH)

    features = [
        "Age",
        "Annual_Income",
        "Spending_Score",
        "Purchase_Frequency"
    ]

    X = data[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    inertia = []

    for k in range(1, 11):
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )
        kmeans.fit(X_scaled)
        inertia.append(kmeans.inertia_)

    OUTPUT_DIR = BASE_DIR / "outputs"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), inertia, marker="o")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS / Inertia")
    plt.title("Elbow Method for Optimal K")
    plt.grid(True)

    elbow_path = OUTPUT_DIR / "elbow_plot.png"
    plt.savefig(elbow_path)
    plt.close()

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    data["Cluster"] = kmeans.fit_predict(X_scaled)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "scaler": scaler,
            "model": kmeans,
            "features": features
        },
        MODEL_PATH
    )

    output_path = OUTPUT_DIR / "clustered_customers.csv"
    data.to_csv(output_path, index=False)

    print("Customer segmentation completed.")
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Clustered data saved to: {output_path}")
    print(f"Elbow plot saved to: {elbow_path}")


if __name__ == "__main__":
    train_model()