# Models

| file | what | size | used by |
|---|---|---|---|
| `bubble_clf.joblib` | scikit-learn `HistGradientBoostingClassifier` (3 classes: empty / filled / sloppy) on 26 hand-designed bubble features (`src/mcq_detection.FEATURES`) | ~1-3 MB | `src/mcq_detection.LearnedModel` |
| `bubble_thresholds.json` | decision thresholds `t_fill`, `t_sloppy`, `t_second`, tuned on the validation split | <1 KB | `src/mcq_detection.default_model` |

Registration uses no learned weights (SIFT + template matching against `data/templates/`).

## Download
Model files are provided via Google Drive: **<LINK - to be added before submission>**
Place them in this folder (`models/bubble_clf.joblib`, `models/bubble_thresholds.json`).
If they are missing, the pipeline falls back to the rule baseline (`RuleModel`) and still runs.

## Loading
```python
from src.mcq_detection import default_model
model, t_fill, t_sloppy, t_second = default_model("models")
```
`LearnedModel.load(path)` wraps `joblib.load`; the file stores the classifier and the feature list.

## Reproducing
```bash
python scripts/build_bubble_dataset.py --root data/AI-for-Vision-Dataset --splits train,val
python scripts/build_bubble_dataset.py --root data/synthetic --splits train,val
python scripts/build_bubble_dataset.py --root data/stress_test --labels data/AI-for-Vision-Dataset/labels/labels.csv --splits train --only-use extra_train
python scripts/train_bubble_classifier.py \
  --train outputs/bubbles/AI-for-Vision-Dataset_train.csv.gz outputs/bubbles/synthetic_train.csv.gz outputs/bubbles/stress_test_train.csv.gz \
  --val outputs/bubbles/AI-for-Vision-Dataset_val.csv.gz
```
Training uses only the train splits; thresholds are tuned on val; the test split is never used.
