# CV-108: Tomato leaf disease classification

COM404 Computer Vision, Al-Farabi University. Student: Ahmed Raed Sabeeh Hussein Al-Obaidi.

## Problem

Farmers photograph leaves to find disease early. This project classifies a tomato leaf photo into 10 classes (9 diseases or pests, and healthy) with two methods, then checks whether they still work on photos with a natural background.

## Data

| Dataset | Use | Source |
|---|---|---|
| PlantVillage, 10 tomato classes, 18,160 images | Training, validation, test (70/15/15, stratified) | https://github.com/spMohanty/PlantVillage-Dataset |
| PlantDoc, 20 tomato photos | Domain shift test only | https://github.com/pratikkayal/PlantDoc-Dataset (CC BY 4.0) |

The 20 field photos come from PlantDoc. They were picked at random (seed 42) from 51 suitable photos. The photos left out, with the reason for each, are in `data/field_excluded.csv`.

## How to run

Needs Python 3.10 or newer and Git.

```bash
pip install -r requirements.txt
python src/prepare_data.py   # downloads the images (about 350 MB, 700 MB on disk) and makes the split
python src/evaluate.py       # tests the saved models, about 1 minute
python src/predict.py photo.jpg
```

The trained models are in `models/`. To train them again (about 4 minutes for the SVM and 46 minutes for the CNN on 2 CPU cores):

```bash
python src/train_svm.py
python src/train_cnn.py
```

## Results

| Test set | HSV + LBP + SVM | MobileNetV2 |
|---|---|---|
| PlantVillage test (2,728 images) | 95.8% | **97.4%** |
| 20 field photos | 10.0% (2/20) | **40.0%** (8/20) |
| All 51 suitable field photos | 19.6% (10/51) | **37.3%** (19/51) |

Confusion matrix on the PlantVillage test set:

![Confusion matrix](results/confusion_plantvillage_test.png)

Both methods fall sharply on field photos. Predictions on the 20 photos:

![Field photos](results/field_predictions.png)

All numbers are in `results/metrics.json`. The two-page report is `report/COM404-CV108-Report.pdf`.

## Files

| File | Content |
|---|---|
| `src/common.py` | Settings, class names, image reading |
| `src/prepare_data.py` | Download, split, choice of field photos |
| `src/train_svm.py` | Method 1: features and SVM |
| `src/train_cnn.py` | Method 2: MobileNetV2 fine-tuning |
| `src/evaluate.py` | Accuracy, confusion matrices, figures |
| `src/predict.py` | Prediction for one photo |

## Sources and use of AI

- Hughes and Salathé, 2015, the PlantVillage dataset. Mohanty, Hughes and Salathé, 2016, doi:10.3389/fpls.2016.01419.
- Singh et al., 2020, PlantDoc, doi:10.1145/3371158.3371196.
- Sandler et al., 2018, MobileNetV2. ImageNet weights from torchvision.
- Libraries: OpenCV, scikit-image, scikit-learn, PyTorch, torchvision, Matplotlib.
- **AI use:** Claude (Anthropic) was used to write the code, run the experiments and draft the README and report.
