"""Settings and helper functions shared by all scripts."""
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PLANTVILLAGE = DATA / "PlantVillage-Dataset"
PLANTDOC = DATA / "PlantDoc-Dataset"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 42

# Folder name in PlantVillage -> short name used in tables and figures.
CLASSES = {
    "Tomato___Bacterial_spot": "Bacterial spot",
    "Tomato___Early_blight": "Early blight",
    "Tomato___Late_blight": "Late blight",
    "Tomato___Leaf_Mold": "Leaf mold",
    "Tomato___Septoria_leaf_spot": "Septoria spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider mites",
    "Tomato___Target_Spot": "Target spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow curl virus",
    "Tomato___Tomato_mosaic_virus": "Mosaic virus",
    "Tomato___healthy": "Healthy",
}
NAMES = list(CLASSES.values())


def read_rows(csv_path):
    """Read a CSV file as a list of dictionaries."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_split(name):
    """Return (paths, labels) of one part of PlantVillage: train, val or test."""
    rows = [r for r in read_rows(DATA / "split.csv") if r["split"] == name]
    return [PLANTVILLAGE / r["path"] for r in rows], [int(r["label"]) for r in rows]


def load_field(only_20=True):
    """Return (paths, labels) of the PlantDoc photos with a natural background."""
    rows = read_rows(DATA / "field_photos.csv")
    if only_20:
        rows = [r for r in rows if r["in_test_20"] == "1"]
    return [PLANTDOC / r["path"] for r in rows], [int(r["label"]) for r in rows]


def read_square(path, size):
    """Read an image, resize its short side to `size`, then crop the centre."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    scale = size / min(h, w)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    top, left = (new_h - size) // 2, (new_w - size) // 2
    img = img[top:top + size, left:left + size]
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
