"""Step 4: test both methods and save every number and figure in results/."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from common import MODELS, NAMES, RESULTS, load_field, load_split, read_square
from train_cnn import load_trained, predict
from train_svm import extract


def draw_confusion(y_true, predictions, file_name):
    """One confusion matrix per method, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, layout="constrained")
    for ax, (method, y_pred) in zip(axes, predictions.items()):
        counts = confusion_matrix(y_true, y_pred, labels=range(len(NAMES)))
        shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i, j in zip(*counts.nonzero()):
            ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=11,
                    color="white" if shares[i, j] > 0.5 else "black")
        accuracy = np.mean(np.array(y_true) == y_pred)
        ax.set_title(f"{method}: accuracy {accuracy:.1%}", fontsize=14)
        ax.set_xticks(range(len(NAMES)), NAMES, rotation=45, ha="right", fontsize=11)
        ax.set_yticks(range(len(NAMES)), NAMES, fontsize=11)
        ax.set_xlabel("Predicted class", fontsize=12)
    axes[0].set_ylabel("True class", fontsize=12)
    fig.savefig(RESULTS / file_name, dpi=160)
    plt.close(fig)


def draw_field(paths, y_true, predictions):
    """The 20 field photos with the true class and both predictions."""
    fig, axes = plt.subplots(4, 5, figsize=(13, 12.5), layout="constrained")
    for i, ax in enumerate(axes.flat):
        ax.imshow(read_square(paths[i], 224))
        ax.axis("off")
        lines = [f"True: {NAMES[y_true[i]]}"]
        for short, y_pred in zip(("SVM", "CNN"), predictions.values()):
            mark = "correct" if y_pred[i] == y_true[i] else "wrong"
            lines.append(f"{short}: {NAMES[y_pred[i]]} ({mark})")
        ax.set_title("\n".join(lines), fontsize=10, loc="left")
    fig.savefig(RESULTS / "field_predictions.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    svm, cnn = joblib.load(MODELS / "svm.joblib"), load_trained()
    sets = {"plantvillage_test": load_split("test"),
            "field_20": load_field(),
            "field_all": load_field(only_20=False)}
    summary = {}
    for name, (paths, y_true) in sets.items():
        predictions = {"HSV + LBP + SVM": svm.predict(extract(paths)),
                       "MobileNetV2": predict(cnn, paths).argmax(1)}
        summary[name] = {"images": len(y_true)}
        for method, y_pred in predictions.items():
            present = sorted(set(y_true))  # classes that exist in this test set
            report = classification_report(y_true, y_pred, labels=present,
                                           target_names=[NAMES[k] for k in present],
                                           output_dict=True, zero_division=0)
            summary[name][method] = {
                "correct": int(np.sum(np.array(y_true) == y_pred)),
                "accuracy": round(float(np.mean(np.array(y_true) == y_pred)), 4),
                "macro_f1": round(report["macro avg"]["f1-score"], 4),
                "recall": {NAMES[k]: round(report[NAMES[k]]["recall"], 3) for k in present}}
        draw_confusion(y_true, predictions, f"confusion_{name}.png")
        if name == "field_20":
            draw_field(paths, y_true, predictions)
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
