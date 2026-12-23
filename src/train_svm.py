"""Step 2: method 1, colour histograms + LBP + SVM."""
import cv2
import joblib
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import MODELS, load_split, read_square


def features(path):
    """Describe one image with 124 numbers: 96 for colour and 28 for texture."""
    rgb = read_square(path, 256)

    # Colour: a 32-bin histogram of each HSV channel.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    parts = []
    for channel, top in ((0, 180), (1, 256), (2, 256)):  # OpenCV hue is 0..179
        hist = cv2.calcHist([hsv], [channel], None, [32], [0, top]).ravel()
        parts.append(hist / hist.sum())

    # Texture: histograms of uniform LBP codes at two radii.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for points, radius in ((8, 1), (16, 2)):
        codes = local_binary_pattern(gray, points, radius, method="uniform")
        hist = np.bincount(codes.astype(int).ravel(), minlength=points + 2)
        parts.append(hist / hist.sum())
    return np.concatenate(parts)


def extract(paths):
    """Feature matrix with one row per image, using all CPU cores."""
    return np.array(joblib.Parallel(n_jobs=-1)(joblib.delayed(features)(p) for p in paths))


if __name__ == "__main__":
    train_paths, y_train = load_split("train")
    val_paths, y_val = load_split("val")
    x_train, x_val = extract(train_paths), extract(val_paths)

    # Choose C on the validation set; the test set is not touched here.
    best_acc, best_model = 0, None
    for c in (1, 10, 100):
        model = make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf", gamma="scale"))
        model.fit(x_train, y_train)
        acc = model.score(x_val, y_val)
        print(f"C={c}: validation accuracy {acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best_model = acc, model
    MODELS.mkdir(exist_ok=True)
    joblib.dump(best_model, MODELS / "svm.joblib", compress=3)
