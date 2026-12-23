"""Step 3: method 2, MobileNetV2 pre-trained on ImageNet and fine-tuned."""
import csv
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

from common import MODELS, NAMES, RESULTS, SEED, load_split, read_square

SIZE = 160
EPOCHS = 6
BATCH = 32
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Mean and std of ImageNet, because the pre-trained weights expect them.
to_input = v2.Compose([v2.ToDtype(torch.float32, scale=True),
                       v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
augment = v2.Compose([v2.RandomResizedCrop(SIZE, scale=(0.5, 1.0), antialias=True),
                      v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                      v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3)])


class Leaves(Dataset):
    """Reads an image from disk; training images are randomly changed."""

    def __init__(self, paths, labels, train=False):
        self.paths, self.labels, self.train = paths, labels, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = read_square(self.paths[i], 192 if self.train else SIZE)
        img = torch.from_numpy(img.copy()).permute(2, 0, 1)
        if self.train:
            img = augment(img)
        return to_input(img), self.labels[i]


def build_model(pretrained=True):
    """MobileNetV2 whose last layer has 10 outputs instead of 1000."""
    model = models.mobilenet_v2(weights="IMAGENET1K_V2" if pretrained else None)
    model.classifier[1] = nn.Linear(model.last_channel, len(NAMES))
    return model


def load_trained():
    """Return the fine-tuned model, ready for prediction."""
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODELS / "mobilenetv2.pt", map_location="cpu",
                                     weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model, paths):
    """Class probabilities, one row per image."""
    model.eval()
    loader = DataLoader(Leaves(paths, [0] * len(paths)), batch_size=64)
    return np.concatenate([model(x.to(DEVICE)).softmax(1).cpu().numpy() for x, _ in loader])


if __name__ == "__main__":
    torch.manual_seed(SEED)
    train_paths, y_train = load_split("train")
    val_paths, y_val = load_split("val")
    loader = DataLoader(Leaves(train_paths, y_train, train=True), batch_size=BATCH,
                        shuffle=True, drop_last=True)

    model = build_model().to(DEVICE)
    # The new layer learns at LR; the pre-trained layers move 10 times slower.
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": LR / 10},
        {"params": model.classifier.parameters(), "lr": LR}], weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS * len(loader))
    loss_fn = nn.CrossEntropyLoss()

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    best, history = 0, []
    for epoch in range(1, EPOCHS + 1):
        start, total = time.time(), 0
        model.train()
        for x, y in loader:
            loss = loss_fn(model(x.to(DEVICE)), y.to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        acc = float((predict(model, val_paths).argmax(1) == np.array(y_val)).mean())
        history.append([epoch, round(total / len(loader), 4), round(acc, 4)])
        print(f"epoch {epoch}: loss {history[-1][1]} val acc {acc:.4f} "
              f"({time.time() - start:.0f}s)", flush=True)
        if acc > best:  # keep the epoch with the best validation accuracy
            best = acc
            torch.save(model.state_dict(), MODELS / "mobilenetv2.pt")
        with open(RESULTS / "cnn_training.csv", "w", newline="") as f:
            csv.writer(f).writerows([["epoch", "train_loss", "val_accuracy"], *history])
