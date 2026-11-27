# S3231 Answer-Sheet Reader (COMP41790 project) — 26112334

Reads a photo or scan of a completed UCD **S3231** multiple-choice answer sheet and outputs the student
number and the 120 answers as JSON. Works on flatbed scans, phone photos and difficult photos (tilt,
rotation, shadow, low resolution), on both the spec's sheet (student-number digits 0–8) and the real exam
sheet (digits 0–9). CPU only, no GPU needed.

```
image ─► registration ─► bubble features ─► bubble classifier ─► per-question decision ─► JSON
         SIFT + RANSAC homography          gradient-boosted trees   one filled → letter
         sheet type from timing marks      (empty/filled/sloppy)    ≥2 filled / tick / cross /
         timing-mark correction (curved)                            circle / faint → null
         block + row refinement, row-slip check                     nothing → null
```

| | |
|---|---|
| Core | student number + answers to questions 1–120 |
| Extension 2 | annotated image (`--annotate`), with an optional answer key |
| Extension 1 | handwriting: not implemented — fields are always `null` |

---

## 1. Installation

Tested with **Python 3.12** on macOS (Apple Silicon); also runs on Linux/Windows (CPU).

```bash
cd 26112334_project
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Model weights
Download both files from Google Drive and put them in `models/`:

**<GOOGLE DRIVE LINK — public, "anyone with the link">**

| file | location | size |
|---|---|---|
| `bubble_clf.joblib` | `models/bubble_clf.joblib` | ~2 MB |
| `bubble_thresholds.json` | `models/bubble_thresholds.json` | <1 KB |

They are also included in the submission ZIP. See [`models/README.md`](models/README.md) for what they are and
how they are loaded. If they are missing, `predict.py` prints a warning and falls back to the (weaker) rule
baseline. The form templates in `data/templates/` are part of the code and are always included.

## 2. Usage

```bash
python predict.py --input path/to/form.jpg --output path/to/prediction.json
```

Output (always all keys; anything not reliably readable is `null`):
```json
{
  "student_number": "58134680",
  "answers": {"1": "A", "2": null, "3": "C", "...": "...", "120": null},
  "name": null, "module_code": null, "seat_number": null, "date": null
}
```
* `answers` has keys `"1"`–`"120"`; values `"A"`–`"E"`, or `null` for blank, invalid (several bubbles,
  tick/cross/circle/faint mark) or unverifiable rows.
* `student_number` is `null` unless every column has exactly one marked digit.
* Unreadable images or sheets that cannot be registered give an all-`null` prediction (never a crash, never a guess).

Optional flags (they never change the JSON):
```bash
python predict.py --input form.jpg --output pred.json --annotate annotated.jpg                    # Extension 2
python predict.py --input form.jpg --output pred.json --annotate annotated.jpg --answer-key key.json
python predict.py --input form.jpg --output pred.json --verbose      # diagnostics + timing to stderr
```
The annotated image: green = correct, red = incorrect (key answer outlined), orange = invalid, grey = blank,
purple = row not verifiable; without a key the recognised answer is blue. The answer key may be
`{"1": "A", ...}` or a prediction-style JSON with an `"answers"` field.

## 3. Evaluation

```bash
python evaluate.py --split val                    # development split (tuning)
python evaluate.py --split test                   # final numbers, run once
python evaluate.py --split val --workers 1 --limit 30 --out outputs/eval_timing   # per-image timing
```
Writes `outputs/eval_<dataset>_<split>/` (`summary.json`, per-image and per-question CSVs, all prediction
JSONs). `evaluate.ipynb` loads these results (or re-runs the pipeline) and shows metrics, confusion matrix,
blank/invalid vs incorrect, error analysis and annotated success/failure examples.

Metrics (per image): **student-number accuracy**, **per-question accuracy** (letter or `null` must match),
**exact-form accuracy** (all 120 answers correct). Blank and invalid responses are reported separately from
incorrect predictions.

Current results (class dataset, **validation** split, 447 images / 150 forms):

| metric | value |
|---|---|
| per-question accuracy | 97.6 % |
| student-number accuracy | 95.8 % |
| exact-form accuracy | 45.0 % |
| wrong letter among letters output | 0.25 % |
| images processed (registered) | 97.3 % |
| time per image (Apple M-series CPU, single process) | ~1.3 s |

Final results on the held-out **test** split (428 images / 150 forms, evaluated once):

| metric | all | real 0–9 sheet (p04, 31 images) |
|---|---|---|
| per-question accuracy | 97.4 % | 98.6 % |
| student-number accuracy | 88.6 % | 96.8 % |
| exact-form accuracy | 50.5 % | 74.2 % |
| wrong letter among letters output | 0.09 % | |
| images processed (registered) | 97.2 % | 100 % |

## 4. Reproducing everything

Data are not part of the ZIP (see [`data/README.md`](data/README.md)). Place the class dataset in
`data/AI-for-Vision-Dataset/` (with `images/` and `labels/`) and the real 0–9 sheets in `data/stress_test/`.

```bash
# 1. templates (already included; rebuild from the spec PDF)
python scripts/build_template.py --pdf path/to/v1.pdf --out data/templates
# 2. stress-test file names + list
python scripts/normalize_stress_names.py --root data/stress_test
# 3. synthetic data (600 forms, 1800 images; seed 0)
python scripts/make_synthetic.py --out data/synthetic --students 60 --forms-per-student 10
# 4. registration checks
python scripts/eval_registration.py --synthetic data/synthetic --split val --limit 150
python scripts/qa_registration_labels.py --root data/AI-for-Vision-Dataset --splits train,val
# 5. bubble features (registration of every train/val image, cached)
python scripts/build_bubble_dataset.py --root data/AI-for-Vision-Dataset --splits train,val
python scripts/build_bubble_dataset.py --root data/synthetic --splits train,val
python scripts/build_bubble_dataset.py --root data/stress_test --labels data/AI-for-Vision-Dataset/labels/labels.csv --splits train --only-use extra_train
# 6. train on train, tune thresholds on val, compare with the rule baseline -> models/
python scripts/train_bubble_classifier.py \
  --train outputs/bubbles/AI-for-Vision-Dataset_train.csv.gz outputs/bubbles/synthetic_train.csv.gz outputs/bubbles/stress_test_train.csv.gz \
  --val outputs/bubbles/AI-for-Vision-Dataset_val.csv.gz
# 7. evaluate
python evaluate.py --split val
python evaluate.py --split test
```
Splits are by student (class dataset: 440 / 150 / 150 forms; synthetic: by synthetic writer). Training uses only
train splits, thresholds are tuned on val, the test split is used once. Seeds are fixed (generator `--seed 0`,
classifier `random_state=0`). The evaluation notebook is regenerated with `python scripts/make_notebook.py`.

## 5. Repository structure

```
26112334_project/
├── README.md              this file
├── requirements.txt       pinned package versions (scripts/write_requirements.py)
├── predict.py             required entry point (image -> JSON)
├── evaluate.py            evaluation on a labelled split
├── evaluate.ipynb         evaluation notebook
├── src/
│   ├── preprocessing.py   image loading (EXIF, MPO, large images), illumination normalisation
│   ├── registration.py    alignment to the template, sheet type, curvature/row-slip correction
│   ├── mcq_detection.py   bubble features, rule baseline + learned classifier, answer decisions
│   ├── text_recognition.py  Extension 1 placeholder (returns null fields)
│   ├── visualization.py   Extension 2 annotated image
│   └── pipeline.py        end-to-end pipeline + JSON schema guarantee
├── scripts/               templates, synthetic data, datasets, training, QA, packaging
├── models/README.md       model files + download link
└── data/
    ├── README.md          datasets, 0-8 vs 0-9 sheet, splits
    └── templates/         clean 0-8 and 0-9 templates + bubble layout maps (needed at run time)
```

## 6. Computational requirements
CPU only (no GPU, so the 3 GB GPU limit is trivially met). Per image ≈ 1.3 s on an Apple M-series laptop
(registration ≈ 0.8 s, bubble reading ≈ 0.4 s); peak memory ≈ 1.4 GB (full-resolution photos and the
~300 dpi template frame). Model file ≈ 2 MB.

## 7. External code, data and tools
* **OpenCV** (SIFT features, homography/RANSAC, template matching, remapping), **scikit-learn**
  (`HistGradientBoostingClassifier`), NumPy, pandas, Pillow, PyMuPDF (rendering the template from the spec PDF).
* No pretrained models are used. All model parameters are trained on the data described in `data/README.md`.
* Dataset: S3231 answer sheets filled and photographed by the COMP41790 class (v1.0), plus synthetic sheets
  generated by `scripts/make_synthetic.py`.
* AI assistance: see the AI usage declaration submitted with the report.
