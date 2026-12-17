"""MLflow tracking for new Elliptic Sentinel training runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATABASE_FILE = PROJECT_ROOT / "mlflow.db"
EXPERIMENT_NAME = "elliptic_sentinel_graphsage"


def log_training_run(
    result: dict[str, Any],
    config: dict[str, Any],
    run_group: str,
) -> str | None:
    """Log a completed training run and its existing artifacts."""

    if os.getenv("MLFLOW_TRACKING_ENABLED", "1").lower() in {
        "0", "false", "no", "off"
    }:
        print("MLflow tracking disabled; run was not logged.")
        return None

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri is None:
        if not DATABASE_FILE.is_file():
            raise FileNotFoundError(
                f"Existing MLflow database not found: {DATABASE_FILE}"
            )
        tracking_uri = f"sqlite:///{DATABASE_FILE.as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError(
            f"Existing MLflow experiment not found: {EXPERIMENT_NAME}. "
            "No new experiment will be created automatically."
        )

    checkpoint_path = Path(result["checkpoint"])
    history_path = Path(result["history"])

    for path in (checkpoint_path, history_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Training artifact not found: {path}"
            )

    with history_path.open("r", encoding="utf-8") as file:
        history = json.load(file)

    seed = int(result["seed"])
    learning_rate = float(result["learning_rate"])
    best_epoch = int(result["best_epoch"])
    best_ap = float(result["best_validation_average_precision"])

    gnn_config = config["gnn"]

    run_name = (
        f"training_{run_group}_seed_{seed}_lr_{learning_rate:g}"
    )

    parameters = {
        "model_family": "directed_graphsage",
        "run_group": run_group,
        "seed": seed,
        "learning_rate": learning_rate,
        "hidden_channels": int(gnn_config["hidden_channels"]),
        "dropout": float(gnn_config["dropout"]),
        "use_degree_features": bool(
            gnn_config["use_degree_features"]
        ),
        "weight_decay": float(gnn_config["weight_decay"]),
        "max_epochs": int(gnn_config["max_epochs"]),
        "early_stopping_patience": int(
            gnn_config["early_stopping_patience"]
        ),
        "optimizer": str(gnn_config["optimizer"]),
        "loss": str(gnn_config["loss"]),
        "selection_metric": "validation_average_precision",
        "validation_only_selection": True,
    }

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name=run_name,
    ) as active_run:
        mlflow.log_params(parameters)

        mlflow.set_tags(
            {
                "run_type": "training",
                "model_family": "directed_graphsage",
                "run_group": run_group,
                "test_metrics_logged": "false",
                "test_set_used_for_training_or_selection": "false",
                "retraining_performed": "true",
            }
        )

        for row in history:
            step = int(row["epoch"])

            mlflow.log_metric(
                "train_loss",
                float(row["train_loss"]),
                step=step,
            )
            mlflow.log_metric(
                "validation_average_precision",
                float(row["validation_average_precision"]),
                step=step,
            )

        mlflow.log_metric(
            "best_validation_average_precision",
            best_ap,
            step=best_epoch,
        )

        mlflow.log_artifact(
            str(checkpoint_path),
            artifact_path="checkpoint",
        )
        mlflow.log_artifact(
            str(history_path),
            artifact_path="history",
        )

        run_id = active_run.info.run_id

    print(f"MLflow run logged: {run_name} ({run_id})")
    return run_id
