"""Regenerate train.ipynb. model.py is embedded via %%writefile so the notebook
is self-contained on Colab and always matches the repo's model.py.

Usage: python scripts/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Deepfake Image Classifier: training

Fine-tunes EfficientNet-B0 (ImageNet weights) to tell **real** photos from **AI-generated** ones, using the CIFAKE dataset.

**On Colab:** Runtime → Change runtime type → **T4 GPU**, then Runtime → Run all. Training takes roughly 30–45 minutes.
At the end, download `models/classifier.pt` and put it in the repo's `models/` folder so the Streamlit app can use it."""),
    code("!pip -q install kagglehub scikit-learn matplotlib"),
    md("## 1. Model code\nThis is the same as `model.py` in the repo. It's written to disk here so the notebook runs on its own."),
    code("%%writefile model.py\n" + (ROOT / "model.py").read_text()),
    md("## 2. Settings"),
    code("""import os, time, copy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

from model import build_model, train_transform, eval_transform, CLASS_NAMES

SEED = 42
EPOCHS = 4
BATCH_SIZE = 64
LR = 1e-4
VAL_FRACTION = 0.1
# Set e.g. to 20000 for a quick test run; None uses the full 100k training set.
TRAIN_SUBSET = None

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)"""),
    md("""## 3. Download CIFAKE
[CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) has 60k real (CIFAR-10) and 60k Stable Diffusion images, already split into `train/` (100k) and `test/` (20k), each with `REAL/` and `FAKE/` folders.

If the download asks for credentials, create a token at kaggle.com → Settings → API → *Create New Token*, then add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets (🔑 icon on the left)."""),
    code("""import kagglehub

data_root = Path(kagglehub.dataset_download("birdy654/cifake-real-and-ai-generated-synthetic-images"))
# Find the folder that contains train/ and test/
data_root = next(p.parent for p in data_root.rglob("train") if (p.parent / "test").exists())
print("Data at:", data_root)
for split in ["train", "test"]:
    for cls in ["REAL", "FAKE"]:
        print(f"{split}/{cls}:", len(list((data_root / split / cls).iterdir())))"""),
    md("## 4. Datasets and loaders\nWe hold out 10% of the training images for validation and keep the official test split untouched for the final evaluation."),
    code("""full_train = datasets.ImageFolder(data_root / "train", transform=train_transform())
full_train_eval = datasets.ImageFolder(data_root / "train", transform=eval_transform())
test_ds = datasets.ImageFolder(data_root / "test", transform=eval_transform())
assert full_train.classes == CLASS_NAMES, full_train.classes  # FAKE=0, REAL=1

n_total = len(full_train) if TRAIN_SUBSET is None else TRAIN_SUBSET
indices = torch.randperm(len(full_train), generator=torch.Generator().manual_seed(SEED))[:n_total].tolist()
n_val = int(n_total * VAL_FRACTION)
val_idx, train_idx = indices[:n_val], indices[n_val:]

train_ds = torch.utils.data.Subset(full_train, train_idx)
val_ds = torch.utils.data.Subset(full_train_eval, val_idx)  # no augmentation for validation

loader_kw = dict(batch_size=BATCH_SIZE, num_workers=2, pin_memory=(device == "cuda"))
train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)
print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")"""),
    md("## 5. Train"),
    code("""model = build_model(pretrained=True).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = torch.amp.GradScaler(enabled=(device == "cuda"))


def run_epoch(loader, train: bool):
    model.train(train)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=(device == "cuda")):
                logits = model(x).squeeze(1)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * x.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5).float() == y).sum().item()
            seen += x.size(0)
    return total_loss / seen, correct / seen


history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_acc, best_state = 0.0, None
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    va_loss, va_acc = run_epoch(val_loader, train=False)
    scheduler.step()
    for k, v in zip(history, [tr_loss, tr_acc, va_loss, va_acc]):
        history[k].append(v)
    print(f"epoch {epoch}/{EPOCHS}  train loss {tr_loss:.4f} acc {tr_acc:.4f}  "
          f"val loss {va_loss:.4f} acc {va_acc:.4f}  ({time.time() - t0:.0f}s)")
    if va_acc > best_acc:
        best_acc, best_state = va_acc, copy.deepcopy(model.state_dict())

model.load_state_dict(best_state)
torch.save(best_state, "models/classifier.pt")
print(f"Saved best model (val acc {best_acc:.4f}) to models/classifier.pt")"""),
    md("## 6. Evaluate on the test set"),
    code("""import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

model.eval()
y_true, y_pred = [], []
with torch.no_grad():
    for x, y in test_loader:
        probs = torch.sigmoid(model(x.to(device)).squeeze(1))
        y_pred += (probs >= 0.5).long().cpu().tolist()
        y_true += y.tolist()

report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
print(report)
Path("reports/classification_report.txt").write_text(report)
Path("reports/history.json").write_text(json.dumps(history, indent=2))

cm = confusion_matrix(y_true, y_pred)
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues", values_format="d")
plt.title("Confusion matrix (test set)")
plt.savefig("reports/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
epochs = range(1, len(history["train_loss"]) + 1)
ax1.plot(epochs, history["train_loss"], label="train"); ax1.plot(epochs, history["val_loss"], label="val")
ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
ax2.plot(epochs, history["train_acc"], label="train"); ax2.plot(epochs, history["val_acc"], label="val")
ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
plt.savefig("reports/training_curves.png", dpi=150, bbox_inches="tight")
plt.show()"""),
    md("## 7. Download the results\nThis downloads the weights and reports. Put `classifier.pt` in the repo's `models/` folder and the report files in `reports/`."),
    code("""try:
    from google.colab import files
    for f in ["models/classifier.pt", "reports/classification_report.txt",
              "reports/confusion_matrix.png", "reports/training_curves.png", "reports/history.json"]:
        files.download(f)
except ImportError:
    print("Not on Colab: files are already in models/ and reports/")"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "accelerator": "GPU",
    "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, ROOT / "train.ipynb")
print("wrote", ROOT / "train.ipynb")
