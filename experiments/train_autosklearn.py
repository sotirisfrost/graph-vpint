import argparse
import pickle
from pathlib import Path

import numpy as np

from autosklearn.regression import AutoSklearnRegressor
from autosklearn.metrics import mean_absolute_error
from sklearn.model_selection import PredefinedSplit


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("configuration")
    parser.add_argument("--time", type=int, default=3600)
    parser.add_argument("--run-time", type=int, default=300)
    parser.add_argument("--memory", type=int, default=5120)
    parser.add_argument("--jobs", type=int, default=2)

    args = parser.parse_args()

    data_dir = (
        Path("data/processed/automl")
        / args.configuration
    )

    data = np.load(data_dir / "regression_data.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_all = data["X_all"]

    X = np.concatenate([X_train, X_val])
    y = np.concatenate([y_train, y_val])

    split = PredefinedSplit(
        test_fold=np.concatenate([
            np.full(len(y_train), -1),
            np.zeros(len(y_val), dtype=int)
        ])
    )

    model = AutoSklearnRegressor(
        time_left_for_this_task=args.time,
        per_run_time_limit=args.run_time,
        memory_limit=args.memory,
        n_jobs=args.jobs,
        metric=mean_absolute_error,
        resampling_strategy=split,
        dataset_compression=False,
        seed=42
    )

    model.fit(X, y)
    model.refit(X_train, y_train)

    # Validation predictions
    np.save(
        data_dir / "validation_predictions.npy",
        model.predict(X_val)
    )

    # Predictions for all edges
    np.save(
        data_dir / "edge_predictions.npy",
        model.predict(X_all)
    )

    # Save trained ensemble
    with open(data_dir / "model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Save model information
    model.leaderboard().to_csv(
        data_dir / "leaderboard.csv"
    )

    with open(data_dir / "statistics.txt", "w") as f:
        f.write(model.sprint_statistics())

    with open(data_dir / "models.txt", "w") as f:
        f.write(str(model.show_models()))

    print(model.sprint_statistics())
    print(model.leaderboard())

    (data_dir / "completed.txt").write_text("Completed")


if __name__ == "__main__":
    main()