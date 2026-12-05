#!/usr/bin/env python3
"""Train a tiny CPU/memory perceptron and save its learned parameters.

The percentages are simulated inputs normalized to the range 0.0..1.0.
This is a teaching example, not a production autoscaling policy.

Run:
    python train.py
    python train.py --output model_weights.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


LEARNING_RATE = 0.1
# One epoch means one pass through every row in training_data.csv.
EPOCHS = 3
# Keep the dataset outside this Python file so examples can be changed without
# changing the learning algorithm.
DEFAULT_DATA_FILE = Path(__file__).resolve().parents[1] / "training-data" / "training_data.csv"


def predict(cpu: float, memory: float, weights: list[float], bias: float) -> int:
    """Calculate a score, then apply the step activation function."""
    # Each input is multiplied by its learned weight. The bias shifts the
    # decision boundary, so the model does not have to make its decision at 0.
    score = cpu * weights[0] + memory * weights[1] + bias

    # Step activation: score >= 0 becomes class 1; a lower score becomes 0.
    # In this demo, 1 means "Scale up" and 0 means "Hold steady".
    return 1 if score >= 0.0 else 0


def load_training_data(path: Path) -> list[tuple[float, float, int]]:
    """Read labeled CPU/memory examples from the separate CSV data file."""
    rows: list[tuple[float, float, int]] = []

    with path.open(newline="", encoding="utf-8") as data_file:
        reader = csv.DictReader(data_file)
        required_columns = {"cpu", "memory", "scale_up"}
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError("Training CSV must have cpu,memory,scale_up columns.")

        for line_number, row in enumerate(reader, start=2):
            try:
                cpu = float(row["cpu"])
                memory = float(row["memory"])
                label = int(row["scale_up"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid training data on CSV line {line_number}.") from error

            if not 0.0 <= cpu <= 1.0 or not 0.0 <= memory <= 1.0:
                raise ValueError(f"CPU and memory inputs must be between 0 and 1 (line {line_number}).")
            if label not in (0, 1):
                raise ValueError(f"scale_up must be 0 or 1 (line {line_number}).")

            rows.append((cpu, memory, label))

    if not rows:
        raise ValueError("Training CSV does not contain any examples.")
    return rows


def train(training_data: list[tuple[float, float, int]]) -> tuple[list[float], float, int]:
    """Train for exactly three passes, correcting mistakes as they occur."""
    # Start with no preference for either input. These values change during
    # training and are saved after the three epochs finish.
    weights = [0.0, 0.0]
    bias = 0.0

    for epoch in range(1, EPOCHS + 1):
        for cpu, memory, expected in training_data:
            predicted = predict(cpu, memory, weights, bias)
            # A correct prediction has error 0. A missed positive is +1; a
            # false positive is -1. Only mistakes change the model parameters.
            error = expected - predicted

            if error:
                # Perceptron update rule: move each weight toward the labeled
                # answer by learning_rate * error * input. The bias update is
                # the same rule with a constant input of 1.
                weights[0] += LEARNING_RATE * error * cpu
                weights[1] += LEARNING_RATE * error * memory
                bias += LEARNING_RATE * error

    return weights, bias, EPOCHS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="CSV training data file (default: project training-data/training_data.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("model_weights.json"),
        help="where to save the trained weights (default: model_weights.json beside this script)",
    )
    args = parser.parse_args()

    training_data = load_training_data(args.data)
    weights, bias, epochs = train(training_data)
    result = {
        "model": "cpu-memory-perceptron-v1",
        "features": ["cpu_fraction", "memory_fraction"],
        "weights": weights,
        "bias": bias,
        "learning_rate": LEARNING_RATE,
        "epochs": epochs,
        "threshold": 0.0,
        "labels": {"0": "Hold steady", "1": "Scale up"},
    }

    # Persist the learned parameters separately from the training examples.
    # The prediction API will load this JSON instead of retraining per request.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print("Training examples (CPU, memory -> expected result):")
    for cpu, memory, expected in training_data:
        label = "Scale up" if expected else "Hold steady"
        print(f"  ({cpu:.1f}, {memory:.1f}) -> {label}")

    print(f"\nTraining completed after exactly {epochs} epoch(s).")
    print(f"CPU weight:    {weights[0]:.4f}")
    print(f"Memory weight: {weights[1]:.4f}")
    print(f"Bias:          {bias:.4f}")
    print(f"Saved model parameters to: {args.output}")

    print("\nCheck predictions on the training examples:")
    for cpu, memory, expected in training_data:
        predicted = predict(cpu, memory, weights, bias)
        expected_label = "Scale up" if expected else "Hold steady"
        predicted_label = "Scale up" if predicted else "Hold steady"
        marker = "OK" if predicted == expected else "MISMATCH"
        print(
            f"  CPU={cpu:.1f}, memory={memory:.1f}: "
            f"expected={expected_label}, predicted={predicted_label} [{marker}]"
        )


if __name__ == "__main__":
    main()
