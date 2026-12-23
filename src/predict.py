"""Demo: python src/predict.py photo.jpg"""
import sys

import joblib

from common import MODELS, NAMES
from train_cnn import load_trained, predict
from train_svm import extract

if len(sys.argv) != 2:
    sys.exit("Usage: python src/predict.py photo.jpg")
path = sys.argv[1]
svm = joblib.load(MODELS / "svm.joblib")
print("SVM:        ", NAMES[svm.predict(extract([path]))[0]])
probabilities = predict(load_trained(), [path])[0]
print("MobileNetV2:")
for k in probabilities.argsort()[::-1][:3]:
    print(f"   {NAMES[k]:18s} {probabilities[k]:.1%}")
