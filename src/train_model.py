"""Train a machine-failure prediction model on synthetic sensor data.

Run:  python src/train_model.py

The synthetic data is generated with a known rule (high temperature,
vibration, pressure and runtime make failure more likely) plus noise,
so the model has a real pattern to learn. Metrics printed are the
actual measured scores of that run.
"""

import numpy as np


def make_data(rows: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    temperature = rng.normal(65, 12, rows)
    vibration = rng.normal(3.5, 1.8, rows).clip(0.2)
    pressure = rng.normal(6.5, 1.8, rows).clip(1)
    runtime = rng.uniform(0, 9000, rows)

    risk = (
        0.035 * (temperature - 65)
        + 0.45 * (vibration - 3.5)
        + 0.25 * (pressure - 6.5)
        + 0.00025 * (runtime - 4500)
        + rng.normal(0, 0.7, rows)
    )
    failure = (risk > 0.8).astype(int)
    features = np.column_stack([temperature, vibration, pressure, runtime])
    return features, failure


def main() -> None:
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
        from sklearn.model_selection import train_test_split
    except ImportError:
        print("scikit-learn is not installed. Run: pip install -r requirements.txt")
        return

    x, y = make_data()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]

    print(f"Accuracy : {accuracy_score(y_test, predicted):.3f}")
    print(f"Precision: {precision_score(y_test, predicted):.3f}")
    print(f"Recall   : {recall_score(y_test, predicted):.3f}")
    print(f"F1-score : {f1_score(y_test, predicted):.3f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, probability):.3f}")

    names = ["temperature", "vibration", "pressure", "runtime"]
    print("\nFeature importance:")
    for name, importance in sorted(
        zip(names, model.feature_importances_), key=lambda pair: -pair[1]
    ):
        print(f"  {name:<12} {importance:.3f}")


if __name__ == "__main__":
    main()
