from src.data import save_data
from src.modeling import train_and_evaluate


def main():
    data = save_data()
    result = train_and_evaluate(data)
    print("Selected model:", result["selected_model"])
    print("Full metrics: artifacts/metrics.json")


if __name__ == "__main__":
    main()
