"""Import existing GraphSAGE training runs into local MLflow without retraining."""

import json
import math
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_NAME = "elliptic_sentinel_graphsage"

PILOT_SUMMARY = (
    PROJECT_ROOT / "artifacts/gnn/learning_rate_pilot_summary.json"
)
FINAL_SUMMARY = (
    PROJECT_ROOT
    / "artifacts/gnn/final_five_seed/five_seed_training_summary.json"
)

PILOT_DIR = PROJECT_ROOT / "artifacts/gnn/learning_rate_pilot"
FINAL_DIR = PROJECT_ROOT / "artifacts/gnn/final_five_seed"
PARAMS_FILE = PROJECT_ROOT / "params.yaml"


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_configuration() -> dict:
    if not PARAMS_FILE.is_file():
        raise FileNotFoundError(f"Configuration not found: {PARAMS_FILE}")

    with PARAMS_FILE.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("params.yaml must contain a YAML mapping.")

    for section in ("gnn", "training", "split"):
        if section not in config:
            raise ValueError(f"Missing configuration section: {section}")

    return config


def validate_history(history: list, expected_best_ap: float,
                     expected_best_epoch: int) -> None:
    if not isinstance(history, list) or not history:
        raise ValueError("Training history must be a non-empty list.")

    required_fields = {
        "epoch",
        "train_loss",
        "validation_average_precision",
    }

    epochs = []

    for row in history:
        if not isinstance(row, dict) or not required_fields.issubset(row):
            raise ValueError(f"Invalid history row: {row}")

        epoch = row["epoch"]
        loss = row["train_loss"]
        ap = row["validation_average_precision"]

        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError(f"Invalid epoch value: {epoch}")

        for field, value in (
            ("train_loss", loss),
            ("validation_average_precision", ap),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid {field} value: {value}")

        if loss < 0:
            raise ValueError(f"Training loss cannot be negative: {loss}")

        if not 0 <= ap <= 1:
            raise ValueError(
                f"Validation average precision must be between 0 and 1: {ap}"
            )

        epochs.append(epoch)

    if epochs != sorted(set(epochs)):
        raise ValueError("History epochs must be strictly increasing.")

    best_row = max(
        history,
        key=lambda row: row["validation_average_precision"],
    )

    observed_best_ap = best_row["validation_average_precision"]
    observed_best_epoch = best_row["epoch"]

    if not math.isclose(
        observed_best_ap,
        expected_best_ap,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise ValueError(
            "History maximum validation AP does not match summary: "
            f"{observed_best_ap} != {expected_best_ap}"
        )

    if observed_best_epoch != expected_best_epoch:
        raise ValueError(
            "History best epoch does not match summary: "
            f"{observed_best_epoch} != {expected_best_epoch}"
        )


def build_parameters(config: dict, result: dict, run_group: str) -> dict:
    gnn = config["gnn"]
    training = config["training"]
    split = config["split"]

    return {
        "run_group": run_group,
        "model": gnn["model"],
        "num_layers": gnn["num_layers"],
        "hidden_channels": gnn["hidden_channels"],
        "dropout": gnn["dropout"],
        "aggregation": gnn["aggregation"],
        "use_degree_features": gnn["use_degree_features"],
        "optimizer": gnn["optimizer"],
        "loss": gnn["loss"],
        "weight_decay": gnn["weight_decay"],
        "max_epochs": gnn["max_epochs"],
        "early_stopping_patience": gnn["early_stopping_patience"],
        "device": gnn["device"],
        "training_device": training["device"],
        "seed": result["seed"],
        "learning_rate": result["learning_rate"],
        "best_epoch": result["best_epoch"],
        "selection_metric": "validation_average_precision",
        "train_start_step": split["train"]["start_time_step"],
        "train_end_step": split["train"]["end_time_step"],
        "validation_start_step": split["validation"]["start_time_step"],
        "validation_end_step": split["validation"]["end_time_step"],
        "test_set_used_for_training_or_selection": "false",
    }


def validate_result(result: dict, run_group: str,
                    artifact_dir: Path) -> dict:
    required_fields = {
        "seed",
        "learning_rate",
        "best_epoch",
        "best_validation_average_precision",
        "checkpoint",
        "history",
    }

    if not isinstance(result, dict) or not required_fields.issubset(result):
        raise ValueError(f"Invalid result entry in {run_group}: {result}")

    seed = result["seed"]
    learning_rate = result["learning_rate"]
    best_epoch = result["best_epoch"]
    best_ap = result["best_validation_average_precision"]

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Invalid seed: {seed}")

    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(f"Invalid learning rate: {learning_rate}")

    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int):
        raise ValueError(f"Invalid best epoch: {best_epoch}")

    if (
        isinstance(best_ap, bool)
        or not isinstance(best_ap, (int, float))
        or not math.isfinite(best_ap)
        or not 0 <= best_ap <= 1
    ):
        raise ValueError(f"Invalid best validation AP: {best_ap}")

    checkpoint = artifact_dir / Path(result["checkpoint"]).name
    history_path = artifact_dir / Path(result["history"]).name

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if not history_path.is_file():
        raise FileNotFoundError(f"History not found: {history_path}")

    history = load_json(history_path)
    validate_history(history, best_ap, best_epoch)

    return {
        "result": result,
        "checkpoint": checkpoint,
        "history_path": history_path,
        "history": history,
        "run_group": run_group,
    }


def validate_all_inputs(pilot_summary: dict, final_summary: dict,
                        config: dict) -> list:
    if pilot_summary.get("status") != "completed":
        raise ValueError("Learning-rate pilot is not marked completed.")

    if pilot_summary.get("test_set_used") is not False:
        raise ValueError("Pilot summary does not confirm test-set isolation.")

    if final_summary.get("status") != "completed":
        raise ValueError("Final training summary is not marked completed.")

    if final_summary.get("test_graph_view_constructed") is not False:
        raise ValueError("Final training summary reports test graph construction.")

    if (
        final_summary.get("test_set_used_for_training_or_selection")
        is not False
    ):
        raise ValueError("Final training summary does not confirm test isolation.")

    pilot_results = pilot_summary.get("results")
    final_results = final_summary.get("results")

    if not isinstance(pilot_results, list) or len(pilot_results) != 3:
        raise ValueError("Expected exactly three learning-rate pilot runs.")

    if not isinstance(final_results, list) or len(final_results) != 5:
        raise ValueError("Expected exactly five final seed runs.")

    validated_runs = []

    for result in pilot_results:
        validated_runs.append(
            validate_result(result, "learning_rate_pilot", PILOT_DIR)
        )

    for result in final_results:
        validated_runs.append(
            validate_result(result, "final_five_seed", FINAL_DIR)
        )

    import_keys = set()

    for item in validated_runs:
        result = item["result"]
        import_key = (
            f"{item['run_group']}_seed_{result['seed']}"
            f"_lr_{result['learning_rate']}"
        )

        if import_key in import_keys:
            raise ValueError(f"Duplicate historical run: {import_key}")

        import_keys.add(import_key)

    print("Pre-import validation passed.")
    print(f"Validated pilot runs: {len(pilot_results)}")
    print(f"Validated final runs: {len(final_results)}")
    print(f"Validated total runs: {len(validated_runs)}")

    return validated_runs


def import_run(client: MlflowClient, experiment_id: str,
               config: dict, item: dict, summary_path: Path) -> str:
    result = item["result"]
    run_group = item["run_group"]

    seed = result["seed"]
    learning_rate = result["learning_rate"]
    best_epoch = result["best_epoch"]
    best_ap = result["best_validation_average_precision"]

    import_key = f"{run_group}_seed_{seed}_lr_{learning_rate}"

    existing = client.search_runs(
        [experiment_id],
        filter_string=f"tags.import_key = '{import_key}'",
        max_results=1,
    )

    if existing:
        print(f"SKIPPED (already imported): {import_key}")
        return "skipped"

    parameters = build_parameters(config, result, run_group)

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name=import_key,
    ):
        mlflow.log_params(parameters)

        mlflow.set_tags(
            {
                "run_type": "historical_import",
                "import_key": import_key,
                "model_family": "directed_graphsage",
                "run_group": run_group,
                "source_summary": summary_path.name,
                "test_metrics_logged": "false",
                "retraining_performed": "false",
                "historical_import": "true",
            }
        )

        for row in item["history"]:
            mlflow.log_metric(
                "train_loss",
                row["train_loss"],
                step=row["epoch"],
            )
            mlflow.log_metric(
                "validation_average_precision",
                row["validation_average_precision"],
                step=row["epoch"],
            )

        mlflow.log_metric(
            "best_validation_average_precision",
            best_ap,
            step=best_epoch,
        )

        mlflow.log_artifact(
            str(item["checkpoint"]),
            artifact_path="checkpoint",
        )
        mlflow.log_artifact(
            str(item["history_path"]),
            artifact_path="history",
        )
        mlflow.log_artifact(
            str(summary_path),
            artifact_path="source_summary",
        )

    print(
        f"IMPORTED: {import_key} | "
        f"best_epoch={best_epoch} | validation_AP={best_ap:.6f}"
    )
    return "imported"


def main() -> None:
    pilot_summary = load_json(PILOT_SUMMARY)
    final_summary = load_json(FINAL_SUMMARY)
    config = load_configuration()

    # Validate every input before creating an experiment or importing runs.
    validated_runs = validate_all_inputs(
        pilot_summary,
        final_summary,
        config,
    )

    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError("MLflow experiment could not be created or retrieved.")

    imported = 0
    skipped = 0

    print(f"\nMLflow experiment: {EXPERIMENT_NAME}")
    print(f"Tracking URI: {mlflow.get_tracking_uri()}")

    for item in validated_runs:
        summary_path = (
            PILOT_SUMMARY
            if item["run_group"] == "learning_rate_pilot"
            else FINAL_SUMMARY
        )

        status = import_run(
            client=client,
            experiment_id=experiment.experiment_id,
            config=config,
            item=item,
            summary_path=summary_path,
        )

        imported += status == "imported"
        skipped += status == "skipped"

    print("\nHistorical import finished.")
    print(f"New runs imported: {imported}")
    print(f"Existing runs skipped: {skipped}")
    print(f"Total historical runs: {imported + skipped}")


if __name__ == "__main__":
    import sys

    if "--validate-only" in sys.argv:
        pilot_summary = load_json(PILOT_SUMMARY)
        final_summary = load_json(FINAL_SUMMARY)
        config = load_configuration()

        validate_all_inputs(pilot_summary, final_summary, config)
        print("\nValidation-only check completed. No MLflow runs were created.")
    else:
        main()
        