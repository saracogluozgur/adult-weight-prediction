"""Compare two feature sets on one fixed split and export the BMI-free model."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from model import BMI, HEIGHT, TARGET, build_model


def demo_data():
    rng = np.random.default_rng(42)
    height = rng.normal(67, 4, 600)
    age = rng.integers(18, 85, len(height))
    bmi = rng.normal(25 + 0.04 * (age - 40), 5, len(height)).clip(15, 45)
    weight = bmi * height**2 / 703
    return pd.DataFrame({
        HEIGHT: height, "age": age, "region": rng.choice(["East", "West"], len(age)),
        BMI: np.digitize(bmi, [18.5, 25, 30]) + 1, TARGET: weight,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data", type=Path, help="Excel workbook, first sheet")
    parser.add_argument("--save", type=Path, help="Export fitted pipeline to a new file")
    args = parser.parse_args()
    df = demo_data() if args.demo else pd.read_excel(args.data)
    missing = {HEIGHT, TARGET} - set(df)
    if missing:
        parser.error(f"Missing columns: {sorted(missing)}")
    y = pd.to_numeric(df.pop(TARGET), errors="coerce")
    valid = (y > 0) & (y < 900)
    X, y = df.loc[valid], y.loc[valid]
    if len(X) < 5:
        parser.error("Need at least five rows with valid weights.")
    train, test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Synthetic demo" if args.demo else args.data.name, f"({len(X)} rows)")
    baseline = mean_squared_error(y_test, np.full(len(test), y_train.mean()))
    print(f"Train rows {len(train)}, test rows {len(test)}")
    print(f"Training mean: test MSE {baseline:.2f}, test RMSE {baseline**0.5:.2f} lb")
    for use_bmi in ([False, True] if BMI in X else [False]):
        model = build_model(use_bmi)
        model.fit(train, y_train)
        train_error = mean_squared_error(y_train, model.predict(train))
        test_error = mean_squared_error(y_test, model.predict(test))
        label = "With BMI" if use_bmi else "Without BMI"
        print(f"{label}: train MSE {train_error:.2f}, test MSE {test_error:.2f}, "
              f"test RMSE {test_error**0.5:.2f} lb")
    if args.save:
        final = build_model().fit(X, y)
        with args.save.open("xb") as output:
            joblib.dump(final, output)
        print(f"Saved BMI-free pipeline to {args.save}")


if __name__ == "__main__":
    main()
