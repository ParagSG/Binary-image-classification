"""Train the baseline CNN on the processed Cats vs Dogs dataset and log the
run (params, metrics, confusion matrix, loss curve) to MLflow (M1.3).

Usage:
    python -m src.models.train --data-dir data/processed --epochs 10 --batch-size 32

Expects data-dir/{train,val,test}/{cat,dog}/*.jpg  (see src/data/preprocess.py)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless plotting for CI / servers
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.data.preprocess import get_eval_transforms, get_train_transforms
from src.models.model import CLASS_NAMES, SimpleCNN


def build_loaders(data_dir: Path, batch_size: int):
    train_ds = ImageFolder(data_dir / "train", transform=get_train_transforms())
    val_ds = ImageFolder(data_dir / "val", transform=get_eval_transforms())
    test_ds = ImageFolder(data_dir / "test", transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_confusion(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return confusion_matrix(all_labels, all_preds)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_loss_curve(train_losses, val_losses, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(train_losses, label="train_loss")
    ax.plot(val_losses, label="val_loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model-out", default="models/model.pt")
    parser.add_argument("--experiment-name", default="catsdogs-baseline-cnn")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    train_loader, val_loader, test_loader = build_loaders(data_dir, args.batch_size)

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run():
        mlflow.log_params(
            {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "architecture": "SimpleCNN",
                "img_size": 224,
                "device": device,
            }
        )

        train_losses, val_losses = [], []
        for epoch in range(args.epochs):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
                step=epoch,
            )
            print(
                f"Epoch {epoch + 1}/{args.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

        # Final test-set evaluation + confusion matrix artifact
        test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_acc})

        cm = evaluate_confusion(model, test_loader, device)
        cm_path = artifacts_dir / "confusion_matrix.png"
        plot_confusion_matrix(cm, cm_path)
        mlflow.log_artifact(str(cm_path))

        loss_curve_path = artifacts_dir / "loss_curve.png"
        plot_loss_curve(train_losses, val_losses, loss_curve_path)
        mlflow.log_artifact(str(loss_curve_path))

        # Save the plain state_dict first - this is what the FastAPI service
        # actually loads, so it must not be skipped if MLflow model logging
        # below has trouble (e.g. newer mlflow versions requiring an
        # input_example for certain serialization formats).
        torch.save(model.state_dict(), model_out)
        mlflow.log_artifact(str(model_out))

        # Also log the model via MLflow's model registry format, best-effort -
        # a failure here shouldn't discard the training run or the state_dict
        # we already saved above.
        try:
            example_input, _ = next(iter(test_loader))
            mlflow.pytorch.log_model(
                model, artifact_path="model", input_example=example_input[:1].numpy()
            )
        except Exception as exc:
            print(f"Warning: mlflow.pytorch.log_model failed, continuing anyway: {exc}")

        metrics_summary = {
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "final_train_accuracy": train_losses[-1] if train_losses else None,
            "final_val_accuracy": val_losses[-1] if val_losses else None,
        }
        with open("metrics.json", "w") as f:
            json.dump(metrics_summary, f, indent=2)

        print(f"Model saved to {model_out}")
        print(f"Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
