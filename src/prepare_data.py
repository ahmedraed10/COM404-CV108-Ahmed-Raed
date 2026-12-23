"""Step 1: download both datasets, split PlantVillage, choose the 20 field photos."""
import csv
import json
import random
import subprocess

from sklearn.model_selection import StratifiedGroupKFold

from common import CLASSES, DATA, NAMES, PLANTDOC, PLANTVILLAGE, SEED

# PlantDoc folder -> our class. PlantDoc's test part has no spider mites, and
# PlantDoc has no target spot class, so 8 of the 10 classes are covered.
PLANTDOC_CLASSES = {
    "Tomato leaf bacterial spot": "Bacterial spot",
    "Tomato Early blight leaf": "Early blight",
    "Tomato leaf late blight": "Late blight",
    "Tomato mold leaf": "Leaf mold",
    "Tomato Septoria leaf spot": "Septoria spot",
    "Tomato leaf yellow virus": "Yellow curl virus",
    "Tomato leaf mosaic virus": "Mosaic virus",
    "Tomato leaf": "Healthy",
}


def download(url, folder, patterns):
    """Clone only the folders we need from a GitHub repository."""
    if folder.exists():
        return
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none",
                    "--no-checkout", url, str(folder)], check=True)
    subprocess.run(["git", "-C", str(folder), "sparse-checkout", "set",
                    "--no-cone", *patterns], check=True)
    subprocess.run(["git", "-C", str(folder), "checkout"], check=True)


def split_plantvillage():
    """70/15/15 split, stratified by class, keeping photos of one leaf together."""
    leaf_map = json.loads((PLANTVILLAGE / "leaf_grouping/leaf-map.json").read_text())
    paths, labels, groups = [], [], []
    for label, folder in enumerate(CLASSES):
        for p in sorted((PLANTVILLAGE / "raw/color" / folder).iterdir()):
            # "uuid___RS_HL 0105.JPG" -> "rs_hl 0105", the key used in the leaf map
            key = p.stem.split("___")[-1].lower().strip()
            leaf = [g for g in leaf_map.get(key, []) if g.startswith(folder + ":::")]
            paths.append(p.relative_to(PLANTVILLAGE).as_posix())
            labels.append(label)
            # When the leaf number is unknown the photo forms its own group.
            groups.append(leaf[0] if leaf else p.name)

    # 20 equal folds of 5%: 3 for test, 3 for validation, 14 for training.
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    split = ["train"] * len(paths)
    for k, (_, idx) in enumerate(folds.split(paths, labels, groups)):
        for i in idx:
            split[i] = "test" if k < 3 else "val" if k < 6 else "train"

    with open(DATA / "split.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "group", "split"])
        writer.writerows(zip(paths, labels, groups, split))
    for s in ("train", "val", "test"):
        print(s, split.count(s))


def choose_field_photos():
    """Pick 20 random PlantDoc photos: 2 per class, then 1 more in 4 classes."""
    # Slides, collages, plain studio backgrounds and wrong plants were listed by
    # hand in field_excluded.csv BEFORE any model was tested on the photos.
    with open(DATA / "field_excluded.csv", newline="", encoding="utf-8") as f:
        excluded = {r["path"] for r in csv.DictReader(f)}
    rng = random.Random(SEED)
    extra = set(rng.sample(list(PLANTDOC_CLASSES), 4))
    rows = []
    for folder, name in PLANTDOC_CLASSES.items():
        files = sorted(p.relative_to(PLANTDOC).as_posix()
                       for p in (PLANTDOC / "test" / folder).iterdir())
        files = [p for p in files if p not in excluded]
        chosen = set(rng.sample(files, 3 if folder in extra else 2))
        rows += [[p, NAMES.index(name), int(p in chosen)] for p in files]
    with open(DATA / "field_photos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "in_test_20"])
        writer.writerows(rows)
    print("field photos:", len(rows), "chosen:", sum(r[2] for r in rows))


if __name__ == "__main__":
    download("https://github.com/spMohanty/PlantVillage-Dataset", PLANTVILLAGE,
             ["/raw/color/Tomato*/", "/leaf_grouping/"])
    download("https://github.com/pratikkayal/PlantDoc-Dataset", PLANTDOC,
             ["/test/Tomato*/", "/LICENSE.txt"])
    split_plantvillage()
    choose_field_photos()
