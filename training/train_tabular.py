
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_utils import train_tabular_models

if __name__ == "__main__":
    metrics = train_tabular_models()

    print("Training completed successfully!")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

