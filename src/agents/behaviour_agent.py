from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class BehaviourMetrics:
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float


class LSTMClassifier(nn.Module):
    """LSTM-based transaction behaviour classifier."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)

        # Only the final timestep represents the complete historical
        # sequence immediately before the target transaction.
        last_output = output[:, -1, :]

        last_output = self.dropout(last_output)

        return self.classifier(last_output).squeeze(-1)


class GRUClassifier(nn.Module):
    """GRU-based transaction behaviour classifier."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(x)

        last_output = output[:, -1, :]

        last_output = self.dropout(last_output)

        return self.classifier(last_output).squeeze(-1)


class BehaviourAgent:
    """
    Wrapper for training and evaluating the Behaviour Agent.

    The model predicts whether the current transaction is fraudulent
    using only the preceding behavioural sequence.
    """

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        self.model.to(self.device)

    @staticmethod
    def _make_loader(
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool,
    ) -> DataLoader:
        X_tensor = torch.from_numpy(
            np.asarray(X, dtype=np.float32)
        )

        y_tensor = torch.from_numpy(
            np.asarray(y, dtype=np.float32)
        )

        dataset = TensorDataset(
            X_tensor,
            y_tensor,
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            pin_memory=torch.cuda.is_available(),
            num_workers=0,
        )

    @staticmethod
    def _calculate_pos_weight(y: np.ndarray) -> float:
        y = np.asarray(y)

        positives = int((y == 1).sum())
        negatives = int((y == 0).sum())

        if positives == 0:
            raise ValueError("Training data contains no positive samples.")

        return negatives / positives

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
        epochs: int = 15,
        batch_size: int = 512,
        learning_rate: float = 1e-3,
        patience: int = 3,
    ) -> dict:
        """Train using temporal training data and validate causally."""

        pos_weight = self._calculate_pos_weight(y_train)

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [pos_weight],
                dtype=torch.float32,
                device=self.device,
            )
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-4,
        )

        train_loader = self._make_loader(
            X_train,
            y_train,
            batch_size=batch_size,
            shuffle=True,
        )

        best_pr_auc = -np.inf
        best_state = None
        epochs_without_improvement = 0

        history = []

        for epoch in range(1, epochs + 1):
            self.model.train()

            running_loss = 0.0
            sample_count = 0

            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(
                    self.device,
                    non_blocking=True,
                )

                y_batch = y_batch.to(
                    self.device,
                    non_blocking=True,
                )

                optimizer.zero_grad(set_to_none=True)

                logits = self.model(X_batch)

                loss = criterion(
                    logits,
                    y_batch,
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

                batch_size_actual = len(y_batch)

                running_loss += (
                    loss.item() * batch_size_actual
                )

                sample_count += batch_size_actual

            train_loss = running_loss / sample_count

            validation_metrics, _ = self.evaluate(
                X_validation,
                y_validation,
                batch_size=batch_size,
            )

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_pr_auc": validation_metrics.pr_auc,
                    "validation_roc_auc": validation_metrics.roc_auc,
                }
            )

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"loss={train_loss:.5f} | "
                f"val_PR-AUC={validation_metrics.pr_auc:.5f} | "
                f"val_ROC-AUC={validation_metrics.roc_auc:.5f}"
            )

            if validation_metrics.pr_auc > best_pr_auc:
                best_pr_auc = validation_metrics.pr_auc

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }

                epochs_without_improvement = 0

            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print("Early stopping triggered.")
                break

        if best_state is None:
            raise RuntimeError("Training did not produce a valid model state.")

        self.model.load_state_dict(best_state)

        return {
            "history": history,
            "best_validation_pr_auc": best_pr_auc,
        }

    @torch.no_grad()
    def predict_proba(
        self,
        X: np.ndarray,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Return fraud probabilities for each target transaction."""

        loader = self._make_loader(
            X,
            np.zeros(len(X), dtype=np.int64),
            batch_size=batch_size,
            shuffle=False,
        )

        self.model.eval()

        probabilities = []

        for X_batch, _ in loader:
            X_batch = X_batch.to(
                self.device,
                non_blocking=True,
            )

            logits = self.model(X_batch)

            probs = torch.sigmoid(logits)

            probabilities.append(
                probs.cpu().numpy()
            )

        if not probabilities:
            return np.empty(
                (0,),
                dtype=np.float64,
            )

        return np.concatenate(probabilities)

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 1024,
        threshold: float = 0.5,
    ) -> tuple[BehaviourMetrics, np.ndarray]:
        """Evaluate the model and return metrics plus probabilities."""

        probabilities = self.predict_proba(
            X,
            batch_size=batch_size,
        )

        y = np.asarray(y).astype(int)

        predictions = (
            probabilities >= threshold
        ).astype(int)

        metrics = BehaviourMetrics(
            pr_auc=float(
                average_precision_score(
                    y,
                    probabilities,
                )
            ),
            roc_auc=float(
                roc_auc_score(
                    y,
                    probabilities,
                )
            ),
            precision=float(
                precision_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            recall=float(
                recall_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
            f1=float(
                f1_score(
                    y,
                    predictions,
                    zero_division=0,
                )
            ),
        )

        return metrics, probabilities

    def save(
        self,
        path: str | Path,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        """Save model weights and architecture configuration."""

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "input_size": input_size,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "dropout": dropout,
                "model_class": self.model.__class__.__name__,
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
    ) -> "BehaviourAgent":
        """Load a saved BehaviourAgent checkpoint."""

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        target_device = torch.device(device)

        checkpoint = torch.load(
            path,
            map_location=target_device,
            weights_only=False,
        )

        input_size = int(checkpoint["input_size"])
        hidden_size = int(checkpoint.get("hidden_size", 64))
        num_layers = int(checkpoint.get("num_layers", 2))
        dropout = float(checkpoint.get("dropout", 0.2))
        model_class_name = checkpoint.get("model_class", "GRUClassifier")

        if model_class_name == "LSTMClassifier":
            model = LSTMClassifier(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            )
        else:
            model = GRUClassifier(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
            )

        model.load_state_dict(checkpoint["state_dict"])

        agent = cls(
            model=model,
            device=target_device,
        )

        return agent