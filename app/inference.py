"""Dataset-based transaction prediction for Elliptic Sentinel."""

import json
from pathlib import Path

import torch

from elliptic_fraud.models.gnn import DirectedGraphSAGE
from elliptic_fraud.training.graph_views import build_asof_graph_view


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "elliptic"
CHECKPOINT = (
    ROOT / "artifacts" / "gnn" / "final_five_seed"
    / "gnn_seed_42_lr_0.01.pt"
)
EVALUATION_FILE = (
    ROOT / "artifacts" / "gnn" / "five_seed_evaluation_summary.json"
)

DEVICE = torch.device("cpu")


def load_prediction_resources():
    """Load the saved graph, scaled features and trained checkpoint."""

    graph_path = DATA_DIR / "transaction_graph.pt"
    features_path = DATA_DIR / "scaled_features.pt"

    for path in (graph_path, features_path, CHECKPOINT, EVALUATION_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    graph = torch.load(
        graph_path, map_location=DEVICE, weights_only=True
    )
    scaled_features = torch.load(
        features_path, map_location=DEVICE, weights_only=True
    )

    if scaled_features.shape != graph["x"].shape:
        raise ValueError("Scaled features do not match graph dimensions.")

    if not torch.isfinite(scaled_features).all().item():
        raise ValueError("Scaled features contain invalid values.")

    graph = dict(graph)
    graph["x"] = scaled_features.to(dtype=torch.float32)

    checkpoint = torch.load(
        CHECKPOINT, map_location=DEVICE, weights_only=True
    )

    config = checkpoint["model_config"]

    model = DirectedGraphSAGE(
        in_channels=config["in_channels"],
        hidden_channels=config["hidden_channels"],
        dropout=config["dropout"],
        use_degree_features=config["use_degree_features"],
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with EVALUATION_FILE.open(encoding="utf-8") as file:
        evaluation = json.load(file)

    threshold = float(
        evaluation["validation_calibration"]
        ["frozen_thresholds"]["42"]["f1_threshold"]
    )

    return graph, model, threshold


def predict_transaction(graph, model, threshold, transaction_id):
    """Predict one transaction using its chronological graph view."""

    tx_ids = graph["tx_id"]

    matches = torch.where(tx_ids == int(transaction_id))[0]

    if matches.numel() == 0:
        raise ValueError("Transaction ID was not found in the dataset.")

    if matches.numel() > 1:
        raise ValueError("Transaction ID is not unique in the dataset.")

    node_index = int(matches.item())
    split_id = int(graph["split"][node_index].item())

    split_names = {
        0: "train",
        1: "validation",
        2: "test",
    }

    if split_id not in split_names:
        raise ValueError("Transaction has an unsupported split.")

    split_name = split_names[split_id]
    graph_view = build_asof_graph_view(graph, split_name)

    with torch.inference_mode():
        logits = model(
            graph_view["x"],
            graph_view["edge_index"],
        )
        probability = float(torch.sigmoid(logits[node_index]).item())

    predicted_label = int(probability >= threshold)

    actual_label = int(graph["y"][node_index].item())

    time_step = int(graph["time_step"][node_index].item())

    return {
        "transaction_id": int(transaction_id),
        "node_index": node_index,
        "split": split_name,
        "time_step": time_step,
        "probability": probability,
        "predicted_label": predicted_label,
        "predicted_class": (
            "Illicit" if predicted_label == 1 else "Licit"
        ),
        "actual_label": actual_label,
        "actual_class": (
            "Unknown" if actual_label == -1
            else "Illicit" if actual_label == 1
            else "Licit"
        ),
        "threshold": threshold,
    }
