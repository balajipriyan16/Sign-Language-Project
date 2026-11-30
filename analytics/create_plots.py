import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# Paths
root = pathlib.Path(__file__).resolve().parents[1]
analytics = root / "analytics"

history_path = analytics / "training_history.json"
val_pred_path = analytics / "val_predictions.npy"
val_true_path = analytics / "val_true.npy"
classes_path = analytics / "class_names.json"

# Load data
with open(history_path, "r", encoding="utf-8") as f:
    history = json.load(f)

y_pred = np.load(val_pred_path)
y_true = np.load(val_true_path)

if classes_path.exists():
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
else:
    n_classes = int(max(y_true.max(), y_pred.max()) + 1)
    class_names = [str(i) for i in range(n_classes)]

epochs = range(1, len(history.get("loss", [])) + 1)

# 1. Training vs Validation Accuracy Graph
plt.figure(figsize=(9, 5.5), dpi=300)
plt.plot(epochs, history.get("accuracy", []), marker="o", linewidth=2, label="Training Accuracy", color="#2563eb")
plt.plot(epochs, history.get("val_accuracy", []), marker="s", linewidth=2, label="Validation Accuracy", color="#16a34a")
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("Accuracy", fontsize=11)
plt.title("Training vs Validation Accuracy", fontsize=13, fontweight="bold")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(analytics / "training_vs_validation_accuracy.png", dpi=300)
plt.close()

# 2. Training vs Validation Loss Graph
plt.figure(figsize=(9, 5.5), dpi=300)
plt.plot(epochs, history.get("loss", []), marker="o", linewidth=2, label="Training Loss", color="#dc2626")
plt.plot(epochs, history.get("val_loss", []), marker="s", linewidth=2, label="Validation Loss", color="#ea580c")
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("Loss", fontsize=11)
plt.title("Training vs Validation Loss", fontsize=13, fontweight="bold")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(analytics / "training_vs_validation_loss.png", dpi=300)
plt.close()

# 3. Confusion Matrix Heatmap (pure matplotlib)
labels_idx = list(range(len(class_names)))
cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

fig, ax = plt.subplots(figsize=(16, 14), dpi=300)
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax.set(
    xticks=np.arange(len(class_names)),
    yticks=np.arange(len(class_names)),
    xticklabels=class_names,
    yticklabels=class_names,
    title="Confusion Matrix Heatmap (Validation Set)",
    ylabel="True Label",
    xlabel="Predicted Label",
)
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
plt.setp(ax.get_yticklabels(), fontsize=9)

thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        val = cm[i, j]
        if val > 0:
            ax.text(
                j,
                i,
                format(val, "d"),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if val > thresh else "black",
            )

plt.tight_layout()
plt.savefig(analytics / "confusion_matrix_heatmap.png", dpi=300)
plt.close()

# 4. Precision, Recall and F1-Score Bar Chart
prec, rec, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, labels=labels_idx, average=None, zero_division=0
)
indices = np.arange(len(class_names))
width = 0.27

plt.figure(figsize=(16, 6.5), dpi=300)
plt.bar(indices - width, prec, width, label="Precision", color="#2563eb")
plt.bar(indices, rec, width, label="Recall", color="#16a34a")
plt.bar(indices + width, f1, width, label="F1-Score", color="#f59e0b")
plt.xticks(indices, class_names, rotation=45, ha="right", fontsize=9)
plt.ylim(0, 1.08)
plt.xlabel("Sign Class", fontsize=11)
plt.ylabel("Score", fontsize=11)
plt.title("Precision, Recall, and F1-Score per Class", fontsize=13, fontweight="bold")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(analytics / "precision_recall_f1_bar_chart.png", dpi=300)
plt.close()

print("All 4 analytics plots saved successfully to", analytics)
