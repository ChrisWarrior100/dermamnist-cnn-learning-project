"""Step 3: baseline + small CNN on DermaMNIST.

Run from the project folder using the Python inside the .venv folder
(Scripts/python.exe), with this file as the argument.

Honest-evaluation rules this script follows:
  * the best epoch is chosen using the VALIDATION set only
  * the TEST set is used once, at the very end
  * a fixed random seed makes runs repeatable
"""
import os
import random

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from medmnist import INFO, DermaMNIST
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

# ---------------- settings you can change and experiment with ----------------
SEED = 42
EPOCHS = 30
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
USE_CLASS_WEIGHTS = False  # True = rare classes count more in the loss
# -----------------------------------------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
N_CLASSES = 7
CLASS_NAMES = [INFO["dermamnist"]["label"][str(i)] for i in range(N_CLASSES)]

_log_lines = []


def log(message=""):
    print(message)
    _log_lines.append(str(message))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(split):
    """Return (images as float tensor N x 3 x 28 x 28 in 0-1, labels, raw uint8 images)."""
    ds = DermaMNIST(split=split, download=True, root=DATA_DIR)
    raw = np.array(ds.imgs)  # N x 28 x 28 x 3, uint8
    x = torch.from_numpy(raw).float().div(255).permute(0, 3, 1, 2).contiguous()
    y = torch.from_numpy(np.array(ds.labels).flatten()).long()
    return x, y, raw


class SmallCNN(nn.Module):
    """Three conv blocks (each shrinks the image by half), then one linear layer."""

    def __init__(self, n_classes=N_CLASSES):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        # image size: 28 -> 14 -> 7 -> 3
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 3 * 3, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


@torch.no_grad()
def predict_probs(model, x, device):
    model.eval()
    out = []
    for i in range(0, len(x), 512):
        logits = model(x[i : i + 512].to(device))
        out.append(torch.softmax(logits, dim=1).cpu())
    p = torch.cat(out).numpy().astype(np.float64)
    return p / p.sum(axis=1, keepdims=True)


def macro_auc(y_true, probs):
    return roc_auc_score(y_true, probs, multi_class="ovr", average="macro")


def short(name, n=20):
    return name if len(name) <= n else name[: n - 1] + "."


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"Settings: epochs={EPOCHS}, lr={LEARNING_RATE}, batch={BATCH_SIZE}, "
        f"class_weights={USE_CLASS_WEIGHTS}, seed={SEED}")

    x_train, y_train, _ = load_split("train")
    x_val, y_val, _ = load_split("val")
    x_test, y_test, raw_test = load_split("test")

    # normalise using the TRAINING set's statistics only
    mean = x_train.mean(dim=(0, 2, 3), keepdim=True)
    std = x_train.std(dim=(0, 2, 3), keepdim=True)
    x_train, x_val, x_test = [(t - mean) / std for t in (x_train, x_val, x_test)]

    # ---------- baseline: always predict the most common training class ----------
    majority = int(torch.bincount(y_train, minlength=N_CLASSES).argmax())
    y_test_np = y_test.numpy()
    base_pred = np.full_like(y_test_np, majority)
    log("\n=== BASELINE: always predict '" + CLASS_NAMES[majority] + "' ===")
    log(f"Test accuracy: {(base_pred == y_test_np).mean():.3f}")
    log(classification_report(y_test_np, base_pred, labels=list(range(N_CLASSES)),
                              target_names=CLASS_NAMES, digits=3, zero_division=0))

    # ------------------------------- training -------------------------------
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    weights = None
    if USE_CLASS_WEIGHTS:
        counts = torch.bincount(y_train, minlength=N_CLASSES).float()
        weights = (counts.sum() / (N_CLASSES * counts)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=0)

    log("\n=== TRAINING (best epoch picked by validation macro AUC) ===")
    best_auc, best_epoch, best_state = -1.0, 0, None
    y_val_np = y_val.numpy()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        p_val = predict_probs(model, x_val, device)
        val_acc = (p_val.argmax(1) == y_val_np).mean()
        val_auc = macro_auc(y_val_np, p_val)
        marker = ""
        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            marker = "  <- best so far"
        log(f"Epoch {epoch:2d} | train loss {total_loss / len(x_train):.4f} | "
            f"val acc {val_acc:.3f} | val AUC {val_auc:.3f}{marker}")

    torch.save(best_state, os.path.join(HERE, "best_model.pt"))
    model.load_state_dict(best_state)
    log(f"\nBest epoch: {best_epoch} (val AUC {best_auc:.3f})")

    # --------------------- final evaluation: test set, once ---------------------
    p_test = predict_probs(model, x_test, device)
    pred = p_test.argmax(1)
    log("\n=== CNN on the TEST set (used once) ===")
    log(f"Test accuracy: {(pred == y_test_np).mean():.3f}")
    log(f"Test macro AUC: {macro_auc(y_test_np, p_test):.3f}")
    log(classification_report(y_test_np, pred, labels=list(range(N_CLASSES)),
                              target_names=CLASS_NAMES, digits=3, zero_division=0))
    cm = confusion_matrix(y_test_np, pred, labels=list(range(N_CLASSES)))
    log("Confusion matrix (rows = true class, columns = predicted class):")
    log(str(cm))

    # confusion matrix picture
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # pictures of mistakes
    wrong = np.where(pred != y_test_np)[0]
    rng = np.random.default_rng(SEED)
    show = rng.choice(wrong, size=min(10, len(wrong)), replace=False)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.5))
    for ax in axes.flatten():
        ax.axis("off")
    for ax, idx in zip(axes.flatten(), show):
        ax.imshow(raw_test[idx])
        ax.set_title(f"true: {short(CLASS_NAMES[y_test_np[idx]])}\n"
                     f"pred: {short(CLASS_NAMES[pred[idx]])}", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "wrong_examples.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_log_lines))
    log("\nSaved: results.txt, confusion_matrix.png, wrong_examples.png, best_model.pt")


if __name__ == "__main__":
    main()
