import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from src.dataset import BinaryAIDetectorDataset, FrameCropDataset


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(arch: str = "resnet18", num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch}. Use 'resnet18' or 'efficientnet_b0'.")
    return model


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    arch = arch.lower()
    for param in model.parameters():
        param.requires_grad = trainable

    if not trainable:
        if arch == "resnet18":
            for param in model.fc.parameters():
                param.requires_grad = True
        elif arch == "efficientnet_b0":
            for param in model.classifier.parameters():
                param.requires_grad = True


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI-vs-Real detector baseline.")
    parser.add_argument("--data-dir", type=str, default="data", help="Root dir with train/ and val/")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "efficientnet_b0"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--freeze-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--save-path", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Test 1 forward/backward batch on outputs/faces")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device} | arch: {args.arch}")

    model = build_model(args.arch, num_classes=2, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()

    if args.dry_run:
        ds = FrameCropDataset("outputs/faces", label=0, image_size=args.image_size)
        loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True)
        images, labels = next(iter(loader))
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        print(f"Dry-run OK | batch={tuple(images.shape)} | logits={tuple(logits.shape)} | loss={loss.item():.4f}")
        return

    train_dir = Path(args.data_dir) / "train"
    val_dir = Path(args.data_dir) / "val"

    train_ds = BinaryAIDetectorDataset(train_dir, image_size=args.image_size)
    val_ds = BinaryAIDetectorDataset(val_dir, image_size=args.image_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        if epoch == 1 and args.freeze_epochs > 0:
            set_backbone_trainable(model, args.arch, trainable=False)
            optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 5)
        elif epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, args.arch, trainable=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "arch": args.arch,
                    "image_size": args.image_size,
                    "model_state_dict": model.state_dict(),
                    "best_val_acc": best_val_acc,
                },
                save_path,
            )
            print(f"  -> Saved new best checkpoint to {save_path} (val_acc={best_val_acc:.3f})")


if __name__ == "__main__":
    main()