from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch_geometric.nn import GATConv, SAGEConv


@dataclass
class NetworkMetrics:
    """Evaluation metrics for the Network Agent."""

    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float


class GraphSAGEEncoder(nn.Module):
    """Two-layer GraphSAGE encoder."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.conv1 = SAGEConv(
            in_channels,
            hidden_channels,
        )

        self.conv2 = SAGEConv(
            hidden_channels,
            embedding_dim,
        )

        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:

        x = self.conv1(
            x,
            edge_index,
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = self.conv2(
            x,
            edge_index,
        )

        return x


class GATEncoder(nn.Module):
    """Two-layer Graph Attention Network encoder."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        heads: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.conv1 = GATConv(
            in_channels,
            hidden_channels,
            heads=heads,
            dropout=dropout,
        )

        self.conv2 = GATConv(
            hidden_channels * heads,
            embedding_dim,
            heads=1,
            concat=False,
            dropout=dropout,
        )

        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:

        x = self.conv1(
            x,
            edge_index,
        )

        x = F.elu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        x = self.conv2(
            x,
            edge_index,
        )

        return x


class EdgeClassifier(nn.Module):
    """
    Transaction-level edge classifier.

    Uses sender/receiver embeddings and current
    transaction features.
    """

    def __init__(
        self,
        embedding_dim: int,
        edge_feature_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        input_dim = (
            embedding_dim * 4
            + edge_feature_dim
        )

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                1,
            ),
        )

    def forward(
        self,
        source_embedding: torch.Tensor,
        destination_embedding: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:

        difference = torch.abs(
            source_embedding - destination_embedding
        )

        interaction = (
            source_embedding
            * destination_embedding
        )

        combined = torch.cat(
            [
                source_embedding,
                destination_embedding,
                difference,
                interaction,
                edge_features,
            ],
            dim=1,
        )

        return self.network(
            combined
        ).squeeze(-1)


class NetworkModel(nn.Module):
    """
    Complete Network Agent model.

    Graph encoder:
        GraphSAGE or GAT

    Edge classifier:
        sender embedding
        receiver embedding
        embedding difference
        embedding interaction
        current transaction features
    """

    def __init__(
        self,
        encoder: nn.Module,
        embedding_dim: int = 32,
        edge_feature_dim: int = 11,
        classifier_hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.encoder = encoder

        self.edge_classifier = EdgeClassifier(
            embedding_dim=embedding_dim,
            edge_feature_dim=edge_feature_dim,
            hidden_dim=classifier_hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        source_nodes: torch.Tensor,
        destination_nodes: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:

        embeddings = self.encoder(
            x,
            edge_index,
        )

        source_embedding = embeddings[
            source_nodes
        ]

        destination_embedding = embeddings[
            destination_nodes
        ]

        return self.edge_classifier(
            source_embedding,
            destination_embedding,
            edge_features,
        )


class NetworkAgent:
    """
    Graph-based fraud detection agent.

    The graph must represent historical information only.
    Current candidate transactions are scored separately.
    """

    def __init__(
        self,
        model: NetworkModel,
        device: str | torch.device | None = None,
    ) -> None:

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.model = model.to(
            self.device
        )

        self.threshold = 0.5

    @staticmethod
    def _validate_inputs(
        node_features: np.ndarray,
        edge_index: np.ndarray,
        source_nodes: np.ndarray,
        destination_nodes: np.ndarray,
        edge_features: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:

        if node_features.ndim != 2:
            raise ValueError(
                "node_features must be 2-dimensional."
            )

        if edge_index.ndim != 2:
            raise ValueError(
                "edge_index must be 2-dimensional."
            )

        if edge_index.shape[0] != 2:
            raise ValueError(
                "edge_index must have shape "
                "(2, num_edges)."
            )

        if source_nodes.ndim != 1:
            raise ValueError(
                "source_nodes must be 1-dimensional."
            )

        if destination_nodes.ndim != 1:
            raise ValueError(
                "destination_nodes must be 1-dimensional."
            )

        if edge_features.ndim != 2:
            raise ValueError(
                "edge_features must be 2-dimensional."
            )

        n_edges = len(source_nodes)

        if len(destination_nodes) != n_edges:
            raise ValueError(
                "source_nodes and destination_nodes "
                "must have the same length."
            )

        if len(edge_features) != n_edges:
            raise ValueError(
                "edge_features must contain one row "
                "per target edge."
            )

        if labels is not None:

            if labels.ndim != 1:
                raise ValueError(
                    "labels must be 1-dimensional."
                )

            if len(labels) != n_edges:
                raise ValueError(
                    "labels must contain one value "
                    "per target edge."
                )

            if not set(
                np.unique(labels)
            ).issubset({0, 1}):

                raise ValueError(
                    "labels must be binary."
                )

        node_features_np = (
            node_features.detach().cpu().numpy()
            if isinstance(node_features, torch.Tensor)
            else np.asarray(node_features)
        )
        if not np.isfinite(
            node_features_np
        ).all():

            raise ValueError(
                "node_features contain "
                "non-finite values."
            )

        edge_features_np = (
            edge_features.detach().cpu().numpy()
            if isinstance(edge_features, torch.Tensor)
            else np.asarray(edge_features)
        )
        if not np.isfinite(
            edge_features_np
        ).all():

            raise ValueError(
                "edge_features contain "
                "non-finite values."
            )

    def _to_tensors(
        self,
        node_features: np.ndarray,
        edge_index: np.ndarray,
        source_nodes: np.ndarray,
        destination_nodes: np.ndarray,
        edge_features: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:

        self._validate_inputs(
            node_features,
            edge_index,
            source_nodes,
            destination_nodes,
            edge_features,
            labels,
        )

        x = torch.as_tensor(
            node_features,
            dtype=torch.float32,
            device=self.device,
        )

        graph_edges = torch.as_tensor(
            edge_index,
            dtype=torch.long,
            device=self.device,
        )

        source = torch.as_tensor(
            source_nodes,
            dtype=torch.long,
            device=self.device,
        )

        destination = torch.as_tensor(
            destination_nodes,
            dtype=torch.long,
            device=self.device,
        )

        edge_x = torch.as_tensor(
            edge_features,
            dtype=torch.float32,
            device=self.device,
        )

        y = None

        if labels is not None:
            y = torch.as_tensor(
                labels,
                dtype=torch.float32,
                device=self.device,
            )

        return (
            x,
            graph_edges,
            source,
            destination,
            edge_x,
            y,
        )

    def predict_proba(
        self,
        node_features: np.ndarray,
        edge_index: np.ndarray,
        source_nodes: np.ndarray,
        destination_nodes: np.ndarray,
        edge_features: np.ndarray,
    ) -> np.ndarray:

        (
            x,
            graph_edges,
            source,
            destination,
            edge_x,
            _,
        ) = self._to_tensors(
            node_features,
            edge_index,
            source_nodes,
            destination_nodes,
            edge_features,
        )

        self.model.eval()

        with torch.no_grad():

            logits = self.model(
                x,
                graph_edges,
                source,
                destination,
                edge_x,
            )

            probabilities = torch.sigmoid(
                logits
            )

        return (
            probabilities
            .detach()
            .cpu()
            .numpy()
        )

    def evaluate(
        self,
        node_features: np.ndarray,
        edge_index: np.ndarray,
        source_nodes: np.ndarray,
        destination_nodes: np.ndarray,
        edge_features: np.ndarray,
        labels: np.ndarray,
        threshold: float | None = None,
    ) -> NetworkMetrics:

        probabilities = self.predict_proba(
            node_features,
            edge_index,
            source_nodes,
            destination_nodes,
            edge_features,
        )

        if threshold is None:
            threshold = self.threshold

        predictions = (
            probabilities >= threshold
        ).astype(np.int8)

        return NetworkMetrics(
            pr_auc=float(
                average_precision_score(
                    labels,
                    probabilities,
                )
            ),
            roc_auc=float(
                roc_auc_score(
                    labels,
                    probabilities,
                )
            ),
            precision=float(
                precision_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
            recall=float(
                recall_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
            f1=float(
                f1_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
        )

    def fit(
        self,
        train_data: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
        validation_data: tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ],
        epochs: int = 20,
        learning_rate: float = 1e-3,
        patience: int = 4,
    ) -> list[dict[str, float]]:

        (
            train_node_features,
            train_edge_index,
            train_source,
            train_destination,
            train_edge_features,
            train_labels,
        ) = train_data

        (
            val_node_features,
            val_edge_index,
            val_source,
            val_destination,
            val_edge_features,
            val_labels,
        ) = validation_data

        (
            x,
            graph_edges,
            source,
            destination,
            edge_x,
            y,
        ) = self._to_tensors(
            train_node_features,
            train_edge_index,
            train_source,
            train_destination,
            train_edge_features,
            train_labels,
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        positive_count = float(
            train_labels.sum()
        )

        negative_count = float(
            len(train_labels)
            - positive_count
        )

        if positive_count <= 0:
            raise ValueError(
                "Training data must contain "
                "at least one positive sample."
            )

        pos_weight = torch.tensor(
            negative_count / positive_count,
            dtype=torch.float32,
            device=self.device,
        )

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

        history: list[
            dict[str, float]
        ] = []

        best_pr_auc = -np.inf
        best_state = None
        patience_counter = 0

        for epoch in range(
            1,
            epochs + 1,
        ):

            self.model.train()

            optimizer.zero_grad()

            logits = self.model(
                x,
                graph_edges,
                source,
                destination,
                edge_x,
            )

            loss = criterion(
                logits,
                y,
            )

            loss.backward()

            optimizer.step()

            val_probabilities = (
                self.predict_proba(
                    val_node_features,
                    val_edge_index,
                    val_source,
                    val_destination,
                    val_edge_features,
                )
            )

            val_pr_auc = float(
                average_precision_score(
                    val_labels,
                    val_probabilities,
                )
            )

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": float(
                        loss.item()
                    ),
                    "val_pr_auc": val_pr_auc,
                }
            )

            if val_pr_auc > best_pr_auc:

                best_pr_auc = val_pr_auc

                best_state = {
                    key: value.detach()
                    .cpu()
                    .clone()
                    for key, value
                    in self.model.state_dict().items()
                }

                patience_counter = 0

            else:

                patience_counter += 1

                if patience_counter >= patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(
                best_state
            )

        return history

    def tune_threshold(
        self,
        node_features: np.ndarray,
        edge_index: np.ndarray,
        source_nodes: np.ndarray,
        destination_nodes: np.ndarray,
        edge_features: np.ndarray,
        labels: np.ndarray,
        minimum: float = 0.05,
        maximum: float = 0.95,
        steps: int = 91,
    ) -> float:

        probabilities = self.predict_proba(
            node_features,
            edge_index,
            source_nodes,
            destination_nodes,
            edge_features,
        )

        thresholds = np.linspace(
            minimum,
            maximum,
            steps,
        )

        best_threshold = 0.5
        best_f1 = -np.inf

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(np.int8)

            score = f1_score(
                labels,
                predictions,
                zero_division=0,
            )

            if score > best_f1:

                best_f1 = score
                best_threshold = float(
                    threshold
                )

        self.threshold = best_threshold

        return best_threshold

    def save(
        self,
        path: str | Path,
    ) -> None:

        destination = Path(path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "model_state_dict":
                    self.model.state_dict(),
                "threshold":
                    self.threshold,
            },
            destination,
        )

    def load(
        self,
        path: str | Path,
    ) -> None:

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.threshold = float(
            checkpoint.get(
                "threshold",
                0.5,
            )
        )

    @classmethod
    def load_model(
        cls,
        path: str | Path,
        node_feature_dim: int = 6,
        edge_feature_dim: int = 11,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        classifier_hidden_dim: int = 64,
        dropout: float = 0.20,
        device: str | torch.device | None = None,
    ) -> "NetworkAgent":
        """Load a saved NetworkAgent directly from a checkpoint file."""

        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        target_device = torch.device(device)

        encoder = GraphSAGEEncoder(
            in_channels=node_feature_dim,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )

        model = NetworkModel(
            encoder=encoder,
            embedding_dim=embedding_dim,
            edge_feature_dim=edge_feature_dim,
            classifier_hidden_dim=classifier_hidden_dim,
            dropout=dropout,
        )

        agent = cls(
            model=model,
            device=target_device,
        )

        agent.load(path)

        return agent
