"""Step 2: look at DermaMNIST before training anything.

Run from the project folder using the Python inside the .venv folder
(Scripts/python.exe), with this file as the argument.
"""
import os
import textwrap
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # save to a file instead of opening a window
import matplotlib.pyplot as plt
from medmnist import DermaMNIST, INFO

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")  # keep the dataset inside the project
os.makedirs(DATA_DIR, exist_ok=True)

class_names = INFO["dermamnist"]["label"]  # maps "0".."6" to class names

splits = {}
for split in ["train", "val", "test"]:
    ds = DermaMNIST(split=split, download=True, root=DATA_DIR)
    splits[split] = ds
    labels = ds.labels.flatten()
    counts = Counter(labels.tolist())
    print(f"\n{split}: {len(ds)} images")
    for k in sorted(counts):
        share = counts[k] / len(labels)
        print(f"  class {k} | {class_names[str(k)]}: {counts[k]} ({share:.1%})")

# one example image per class, from the training split
train = splits["train"]
train_labels = train.labels.flatten()
fig, axes = plt.subplots(1, 7, figsize=(21, 4))
for c in range(7):
    idx = int((train_labels == c).argmax())  # first image with this label
    axes[c].imshow(train.imgs[idx])
    axes[c].set_title(textwrap.fill(class_names[str(c)], 22), fontsize=8)
    axes[c].axis("off")
plt.tight_layout()
out_path = os.path.join(HERE, "class_examples.png")
plt.savefig(out_path, dpi=150)
print(f"\nSaved example images to {out_path}")
