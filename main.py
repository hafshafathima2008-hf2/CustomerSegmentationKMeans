from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from predict import predict_clusters


def main():
    print("=" * 55)
    print("       CUSTOMER SEGMENTATION SYSTEM")
    print("=" * 55)

    try:
        data = predict_clusters()

        print("\nCustomer Segmentation Results:\n")
        print(data.to_string(index=False))

        print("\nCluster Summary:")
        print(data.groupby("Cluster").size())

    except FileNotFoundError as error:
        print(f"\nError: {error}")
        print("Please train the model first using:")
        print("python src/train_model.py")


if __name__ == "__main__":
    main()